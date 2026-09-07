from __future__ import annotations

import concurrent.futures
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import urlencode

import numpy as np
import requests
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

from .config import FETCH_FILES_ENDPOINT, ModelSpec, ensure_dir



@dataclass(frozen=True)
class RemoteFile:
    name: str
    url: str
    size_str: str | None = None


def parse_dump_index(name: str) -> int:
    """Extract the integer dump index from a `torus.out0.NNNNN.h5` filename.

    Used to map filenames onto the linear (idx -> time) relation of the
    archive without needing to open every file.
    """
    # name like "torus.out0.05000.h5" -> "05000"
    parts = name.split(".")
    for token in reversed(parts):
        if token.isdigit():
            return int(token)
    raise ValueError(f"Cannot parse dump index from {name!r}")


@dataclass(frozen=True)
class IdxTimeAnchor:
    """Linear idx <-> time relation: t = t0 + cadence_per_idx * (idx - idx0)."""

    idx0: int
    t0: float
    cadence_per_idx: float

    def time_for(self, idx: int) -> float:
        return self.t0 + self.cadence_per_idx * (idx - self.idx0)

    def idx_for(self, t: float) -> int:
        return int(round(self.idx0 + (t - self.t0) / self.cadence_per_idx))


def infer_idx_time_anchor(
    local_pairs: list[tuple["Path", float]],
    *,
    fallback_cadence: float = 5.0,
) -> IdxTimeAnchor | None:
    """Infer the idx <-> time relation from local (path, time) pairs.

    Uses the first and last entries to estimate the per-index cadence.
    Returns None if `local_pairs` is empty.
    """
    if not local_pairs:
        return None
    p1, t1 = local_pairs[0]
    i1 = parse_dump_index(p1.name)
    if len(local_pairs) == 1:
        return IdxTimeAnchor(idx0=i1, t0=float(t1), cadence_per_idx=fallback_cadence)
    p2, t2 = local_pairs[-1]
    i2 = parse_dump_index(p2.name)
    cadence = (t2 - t1) / (i2 - i1) if i2 != i1 else fallback_cadence
    return IdxTimeAnchor(idx0=i1, t0=float(t1), cadence_per_idx=float(cadence))


def list_remote_files(model: ModelSpec) -> list[RemoteFile]:
    params = {"flux": model.flux, "spin": model.spin}  # urlencode handles the "+"
    url = f"{FETCH_FILES_ENDPOINT}?{urlencode(params)}"
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    payload = r.json()
    out: list[RemoteFile] = []
    for item in payload:
        path = item["path"]  # like "/v3_grmhd/MAD/a+0.94/288x128x128/torus.out0.05000.h5"
        out.append(
            RemoteFile(
                name=item["name"],
                url=f"https://thz.astro.illinois.edu{path}",
                size_str=item.get("size"),
            )
        )
    return out


def _download_one(remote: RemoteFile, dest: Path, *, chunk_mb: int = 8, resume: bool = True) -> Path:
    dest_tmp = dest.with_suffix(dest.suffix + ".part")
    ensure_dir(dest.parent)
    if not resume:
        dest_tmp.unlink(missing_ok=True)

    existing = dest_tmp.stat().st_size if dest_tmp.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    r = requests.get(remote.url, stream=True, headers=headers, timeout=300)
    if existing > 0 and r.status_code != 206:
        # The server ignored the Range header (200) or the partial file is
        # unusable, e.g. already complete (416): discard it and start over.
        r.close()
        dest_tmp.unlink(missing_ok=True)
        existing = 0
        r = requests.get(remote.url, stream=True, timeout=300)

    with r:
        r.raise_for_status()
        with open(dest_tmp, "ab" if existing > 0 else "wb") as f:
            for chunk in r.iter_content(chunk_size=chunk_mb * 1024 * 1024):
                if chunk:
                    f.write(chunk)

    os.replace(dest_tmp, dest)
    return dest


def download_files(
    remotes: Iterable[RemoteFile],
    dest_dir: Path,
    *,
    max_workers: int = 4,
    overwrite: bool = False,
) -> list[Path]:
    ensure_dir(dest_dir)
    remotes_list = list(remotes)

    # Skip already-downloaded
    todo: list[tuple[RemoteFile, Path]] = []
    for rf in remotes_list:
        dest = dest_dir / rf.name
        if dest.exists() and not overwrite:
            continue
        todo.append((rf, dest))

    if not todo:
        return []

    results: list[Path] = []
    columns = (
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeRemainingColumn(),
    )
    with Progress(*columns) as progress, concurrent.futures.ThreadPoolExecutor(
        max_workers=max_workers
    ) as ex:
        task = progress.add_task("Downloading", total=len(todo))
        futures = [ex.submit(_download_one, rf, dest, resume=not overwrite) for rf, dest in todo]
        for fut in concurrent.futures.as_completed(futures):
            results.append(fut.result())
            progress.advance(task)
    return results


def write_manifest(dest_dir: Path, model: ModelSpec, files: list[RemoteFile]) -> Path:
    ensure_dir(dest_dir)
    manifest_path = dest_dir / "manifest.json"
    payload = {
        "model": {"flux": model.flux, "spin": model.spin},
        "count": len(files),
        "files": [{"name": f.name, "url": f.url, "size": f.size_str} for f in files],
    }
    manifest_path.write_text(json.dumps(payload, indent=2))
    return manifest_path


@dataclass(frozen=True)
class WindowDownloadPlan:
    """A concrete plan for fetching dumps to cover a time window.

    `picked_indices` is the sorted list of dump indices we'd ideally have
    locally to satisfy the request; `to_download` is the subset that is
    not yet present on disk. `effective_cadence_M` is the achieved Δt per
    picked dump (>= the archive's native cadence).
    """

    picked_indices: list[int]
    to_download: list[RemoteFile]
    effective_cadence_M: float
    requested_cadence_M: float
    native_cadence_M: float
    window_start_M: float
    window_end_M: float


def target_times(
    start_M: float, duration_M: float, dumps: int, native_cadence_M: float
) -> np.ndarray:
    """Uniformly spaced simulation times for the source dumps of a window.

    ``dumps`` sets the requested cadence ``duration_M / (dumps - 1)``. That
    is rounded to a multiple of the archive's native cadence (and never
    below it), because uniform spacing matters more for smooth playback
    than the exact count: picking the nearest existing dump to targets at
    a non-multiple cadence would alternate between two spacings. The
    number of targets therefore follows from the snapped cadence and can
    differ from ``dumps`` by one. Targets never exceed the window.
    """
    start_M = float(start_M)
    if dumps <= 1 or duration_M <= 0:
        return np.asarray([start_M])
    step = float(duration_M) / (dumps - 1)
    if native_cadence_M > 0:
        step = max(native_cadence_M, round(step / native_cadence_M) * native_cadence_M)
    # Dump timestamps carry ~1e-3 relative noise (e.g. t = 25005.0049 for the
    # nominal 25005 M), which leaks into the inferred native cadence. A 1%
    # slack keeps that noise from dropping the last target; it cannot add a
    # spurious one, since a target that close to the window end resolves to
    # the same nearest dump.
    count = int(np.floor(float(duration_M) / step + 0.01)) + 1
    return start_M + step * np.arange(count)


def pick_nearest_times(times: np.ndarray, targets: np.ndarray) -> list[int]:
    """Index into ``times`` of the entry nearest each target, deduplicated
    and sorted. Both the download planner and the run stage select dumps
    this way, so they agree on the same set regardless of what else
    happens to be on disk."""
    times = np.asarray(times, dtype=np.float64)
    if times.size == 0:
        return []
    return sorted({int(np.argmin(np.abs(times - float(t)))) for t in targets})


def plan_window_downloads(
    remotes: list[RemoteFile],
    *,
    local_dir: Path,
    anchor: IdxTimeAnchor,
    start_M: float,
    duration_M: float,
    dumps: int,
) -> WindowDownloadPlan:
    """Plan which dumps to download to cover ``[start_M, start_M+duration_M]``
    with about ``dumps`` evenly spaced source dumps (see
    :func:`target_times` for how the cadence is snapped to the archive's).
    Each target time maps to the nearest archive dump via ``anchor``.
    Already-present files are removed from the download list.
    """
    if dumps < 1:
        raise ValueError("dumps must be >= 1")

    end_M = start_M + duration_M
    by_idx = {parse_dump_index(rf.name): rf for rf in remotes}
    if not by_idx:
        return WindowDownloadPlan(
            picked_indices=[],
            to_download=[],
            effective_cadence_M=0.0,
            requested_cadence_M=0.0,
            native_cadence_M=anchor.cadence_per_idx,
            window_start_M=start_M,
            window_end_M=end_M,
        )

    idx_sorted = sorted(by_idx)
    idx_times = np.asarray([anchor.time_for(i) for i in idx_sorted])
    targets = target_times(start_M, duration_M, dumps, anchor.cadence_per_idx)
    picked = [idx_sorted[k] for k in pick_nearest_times(idx_times, targets)]

    requested_cadence = duration_M / (dumps - 1) if dumps > 1 else duration_M
    if len(picked) > 1:
        effective_cadence = float(np.median(np.diff([anchor.time_for(i) for i in picked])))
    else:
        effective_cadence = float(anchor.cadence_per_idx)

    to_download = [by_idx[i] for i in picked if not (local_dir / by_idx[i].name).exists()]

    return WindowDownloadPlan(
        picked_indices=picked,
        to_download=to_download,
        effective_cadence_M=effective_cadence,
        requested_cadence_M=float(requested_cadence),
        native_cadence_M=float(anchor.cadence_per_idx),
        window_start_M=float(start_M),
        window_end_M=float(end_M),
    )


def pick_evenly_spaced(files: list[RemoteFile], count: int) -> list[RemoteFile]:
    if count <= 0:
        return []
    if count == 1:
        return [files[0]] if files else []
    if count >= len(files):
        return files
    step = (len(files) - 1) / (count - 1)
    idxs = [int(round(i * step)) for i in range(count)]
    # de-dup while preserving order
    seen = set()
    out: list[RemoteFile] = []
    for i in idxs:
        if i not in seen:
            seen.add(i)
            out.append(files[i])
    return out

