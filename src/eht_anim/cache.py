"""Filesystem cache for resampled Cartesian volumes.

The resample step is by far the slowest part of the pipeline (chunked
``RegularGridInterpolator`` over an n^3 Cartesian grid for every dump).
Once a (dump, grid_spec, field) combination has been computed, the
result is fully deterministic — caching the (n,n,n) ``float32`` output
to disk turns a ~5 s/dump operation into a ~50 ms ``np.load``, which
matters as soon as you iterate on transfer functions, camera, or
animation timing without changing the underlying data.

Cache invalidation is structural: the key is a hash of
(dump file mtime + size, plus the named compute parameters), so any
re-saved dump or any changed parameter automatically forces recompute.
A bumped ``CACHE_VERSION`` invalidates the entire cache (use this if
the on-disk semantics of a cached array change).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np


# Bump when the *meaning* of a cached array changes (e.g. the resample
# function starts returning a different convention). Existing cache
# entries are left on disk but become unreachable; users can prune the
# cache directory at their leisure.
CACHE_VERSION = "v1"


def _stable_key(dump_path: Path, params: Mapping[str, Any]) -> str:
    stat = os.stat(dump_path)
    payload: dict[str, Any] = {
        "version": CACHE_VERSION,
        "mtime_ns": int(stat.st_mtime_ns),
        "size": int(stat.st_size),
        # Sort param keys so two semantically-identical dicts hash equally
        # regardless of construction order.
        "params": {k: params[k] for k in sorted(params.keys())},
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:16]


def cache_path_for(
    cache_dir: Path, dump_path: Path, params: Mapping[str, Any]
) -> Path:
    """Return the canonical cache path for the given dump + params.

    The basename embeds the dump stem (for human debuggability) plus a
    short content hash (for collision-free coexistence of multiple
    parameter sets per dump)."""
    return cache_dir / f"{dump_path.stem}_{_stable_key(dump_path, params)}.npy"


def load_or_compute(
    cache_dir: Path | None,
    dump_path: Path,
    params: Mapping[str, Any],
    compute: Callable[[], np.ndarray],
) -> tuple[np.ndarray, bool]:
    """Return ``(volume, was_cached)``.

    If ``cache_dir`` is ``None`` the function falls through to ``compute``
    every call (no I/O). Otherwise we look up the cache file on disk; on
    miss (or load failure), we recompute, write atomically (tmp + rename)
    so a SIGINT mid-write can't leave a half-written .npy that would
    confuse a future run, and return the freshly-computed volume.
    """
    if cache_dir is None:
        return compute(), False

    path = cache_path_for(cache_dir, dump_path, params)
    if path.exists():
        try:
            return np.load(path), True
        except (ValueError, OSError, EOFError):
            # Corrupt or partially-written cache file. Best-effort delete
            # and fall through to recompute.
            try:
                path.unlink()
            except OSError:
                pass

    vol = compute()
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Use a tmp path that already ends in ``.npy`` because ``np.save`` will
    # otherwise auto-append the extension and the subsequent ``os.replace``
    # would look for the wrong filename. atomic write = save then rename.
    tmp = path.with_name(path.stem + ".tmp.npy")
    try:
        np.save(tmp, vol, allow_pickle=False)
        os.replace(tmp, path)
    except OSError:
        # If we can't write (read-only fs, no space, etc.) just skip the
        # cache silently — the caller still gets the freshly-computed
        # volume. We don't want a flaky disk to break the pipeline.
        try:
            tmp.unlink()
        except OSError:
            pass
    return vol, False
