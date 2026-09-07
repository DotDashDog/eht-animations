from __future__ import annotations

import concurrent.futures
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import urlencode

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


def _download_one(remote: RemoteFile, dest: Path, *, chunk_mb: int = 8) -> Path:
    dest_tmp = dest.with_suffix(dest.suffix + ".part")
    ensure_dir(dest.parent)

    existing = dest_tmp.stat().st_size if dest_tmp.exists() else 0
    headers = {}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    with requests.get(remote.url, stream=True, headers=headers, timeout=300) as r:
        # Some servers ignore Range. If so, restart.
        if existing > 0 and r.status_code == 200:
            existing = 0
            if dest_tmp.exists():
                dest_tmp.unlink()
        r.raise_for_status()

        mode = "ab" if existing > 0 else "wb"
        with open(dest_tmp, mode) as f:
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
        futures = [ex.submit(_download_one, rf, dest) for rf, dest in todo]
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
    at a cadence implied by ``dumps``.

    The cadence is clipped to the archive's native cadence (we cannot
    fetch dumps that don't exist). Already-present files are removed from
    the download list.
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

    archive_idx_min = min(by_idx)
    archive_idx_max = max(by_idx)

    idx_lo = max(archive_idx_min, anchor.idx_for(start_M))
    idx_hi = min(archive_idx_max, anchor.idx_for(end_M))
    if idx_hi < idx_lo:
        idx_hi = idx_lo

    requested_cadence = duration_M / max(1, dumps - 1) if dumps > 1 else duration_M
    if dumps == 1:
        idx_step = 1
    else:
        idx_step = max(1, int(round((idx_hi - idx_lo) / (dumps - 1))))
    effective_cadence = idx_step * anchor.cadence_per_idx

    picked = list(range(idx_lo, idx_hi + 1, idx_step))
    if picked and picked[-1] != idx_hi:
        picked.append(idx_hi)
    # Filter to indices that actually exist on the server, dedup, sort.
    picked = sorted({i for i in picked if i in by_idx})

    to_download: list[RemoteFile] = []
    for i in picked:
        rf = by_idx[i]
        if not (local_dir / rf.name).exists():
            to_download.append(rf)

    return WindowDownloadPlan(
        picked_indices=picked,
        to_download=to_download,
        effective_cadence_M=float(effective_cadence),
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

