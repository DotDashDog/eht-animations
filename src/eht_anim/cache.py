"""Filesystem cache for resampled Cartesian volumes.

The resample step is by far the slowest part of the pipeline (chunked
``RegularGridInterpolator`` over an n^3 Cartesian grid for every dump).
Once a (dump, grid_spec, field) combination has been computed, the
result is fully deterministic — caching the (n,n,n) ``float32`` output
to disk turns a ~5 s/dump operation into a ~50 ms ``np.load``, which
matters as soon as you iterate on transfer functions, camera, or
animation timing without changing the underlying data.

Cache invalidation is structural: the key is a hash of
(dump file name + mtime + size, plus the named compute parameters), so any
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
#
# v2: added the absolute path to the hash so identically-named dumps from
# different models (every v3 archive dump is exactly the same byte size)
# could not serve each other's cached output. Superseded: callers now put
# the model in ``params`` and in the subdirectory, and the path is gone
# from the key again so moving or renaming ``data/`` keeps the cache valid.
#
# v3: the resampler now honours the radius-dependent FMKS θ grid (it used
# to take the θ axis from the innermost shell only), so every cached
# volume computed under v2 is geometrically wrong and must be recomputed.
CACHE_VERSION = "v3"


def _stable_key(dump_path: Path, params: Mapping[str, Any]) -> str:
    stat = os.stat(dump_path)
    payload: dict[str, Any] = {
        "version": CACHE_VERSION,
        # mtime+size fingerprint "did this file change?". They do not
        # identify the *model* (every v3 GRMHD dump in the public archive
        # is exactly 151,038,200 bytes), so callers must put the model in
        # ``params``; see ``eht_anim.pipeline.resample_channel``.
        "name": dump_path.name,
        "mtime_ns": int(stat.st_mtime_ns),
        "size": int(stat.st_size),
        # Sort param keys so two semantically-identical dicts hash equally
        # regardless of construction order.
        "params": {k: params[k] for k in sorted(params.keys())},
    }
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:16]


def cache_path_for(
    cache_dir: Path,
    dump_path: Path,
    params: Mapping[str, Any],
    *,
    subdir: str | None = None,
) -> Path:
    """Return the canonical cache path for the given dump + params.

    The basename embeds the dump stem (for human debuggability) plus a
    short content hash (for collision-free coexistence of multiple
    parameter sets per dump). Pass ``subdir`` to group cache entries
    into a per-model subdirectory (e.g. ``"MAD_+0.94"``) — useful for
    visual inspection and for selectively clearing one model's entries
    without nuking the whole cache.
    """
    base = cache_dir / subdir if subdir else cache_dir
    return base / f"{dump_path.stem}_{_stable_key(dump_path, params)}.npy"


def load_or_compute(
    cache_dir: Path | None,
    dump_path: Path,
    params: Mapping[str, Any],
    compute: Callable[[], np.ndarray],
    *,
    subdir: str | None = None,
) -> tuple[np.ndarray, bool]:
    """Return ``(volume, was_cached)``.

    If ``cache_dir`` is ``None`` the function falls through to ``compute``
    every call (no I/O). Otherwise we look up the cache file on disk; on
    miss (or load failure), we recompute, write atomically (tmp + rename)
    so a SIGINT mid-write can't leave a half-written .npy that would
    confuse a future run, and return the freshly-computed volume.

    ``subdir`` (when set) places the cache file under
    ``cache_dir / subdir`` instead of directly under ``cache_dir``.
    """
    if cache_dir is None:
        return compute(), False

    path = cache_path_for(cache_dir, dump_path, params, subdir=subdir)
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
    # Create the actual parent directory of the cache file. With a
    # ``subdir`` set, this is a level deeper than ``cache_dir`` itself.
    path.parent.mkdir(parents=True, exist_ok=True)
    # Use a tmp path that already ends in ``.npy`` because ``np.save`` will
    # otherwise auto-append the extension and the subsequent ``os.replace``
    # would look for the wrong filename. atomic write = save then rename.
    tmp = path.with_name(path.stem + ".tmp.npy")
    try:
        np.save(tmp, vol, allow_pickle=False)
        os.replace(tmp, path)
    except OSError as e:
        # Don't raise: a flaky disk shouldn't break the rest of the run
        # since the caller already has the freshly-computed volume in
        # hand. But surface the failure so it isn't invisible — silently
        # skipping every write previously hid a real bug (subdir not
        # created), turning the cache into a no-op without warning.
        import sys
        print(f"[cache] warning: write to {path} failed: {e}", file=sys.stderr)
        try:
            tmp.unlink()
        except OSError:
            pass
    return vol, False
