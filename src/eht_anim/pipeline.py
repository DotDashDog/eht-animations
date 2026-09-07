"""The full run: fetch dumps, resample, interpolate in time, render, encode.

Stages, each driven by :class:`~eht_anim.run_config.RunConfig`:

1. :func:`ensure_dumps` fetches whatever the requested time window needs
   from the Illinois server (sequence-driven; already-present files are
   skipped).
2. :class:`VolumeStore` resamples every source dump to the Cartesian box
   (on a thread pool, through the on-disk cache) and later hands the
   frame loop the two dumps bracketing each frame.
3. Each output frame is a time interpolation between those two dumps,
   either :func:`~eht_anim.warp.linear_blend` or the semi-Lagrangian
   :func:`~eht_anim.warp.warp_blend_many`, then mapped to render space.
4. :class:`~eht_anim.render.FrameRenderer` draws the frame off-screen on
   one shared GL context while the next frame is being interpolated on a
   worker thread.
5. ``ffmpeg`` encodes the frames.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from .cache import load_or_compute
from .config import ModelSpec
from .download import (
    download_files,
    infer_idx_time_anchor,
    list_remote_files,
    parse_dump_index,
    pick_nearest_times,
    plan_window_downloads,
    target_times,
    write_manifest,
)
from .io import Dump, get_cartesian_3velocity, list_dumps_with_times, open_dump
from .render import Channel, FrameRenderer, RenderSpec, silence_native_stderr
from .resample import (
    CartGridSpec,
    resample_spherical_to_cartesian,
    resample_vector_spherical_to_cartesian,
)
from .run_config import ChannelConfig, ModelConfig, RunConfig
from .transfer import TransferPreset
from .warp import (
    WarpHelper,
    kerr_horizon_radius,
    linear_blend,
    parse_spin_string,
    warp_blend_many,
)


PROGRESS_COLUMNS = (
    TextColumn("[progress.description]{task.description}"),
    BarColumn(),
    MofNCompleteColumn(),
    TextColumn("[progress.percentage]{task.percentage:>5.1f}%"),
    TimeElapsedColumn(),
    TextColumn("•"),
    TimeRemainingColumn(),
)


# ---------------------------------------------------------------------------
# Resampling (cached)
# ---------------------------------------------------------------------------


def model_cache_key(model: ModelConfig) -> str:
    """Filesystem-safe model identifier used both as a cache subdirectory
    name and as a hash-key entry. Keeping the raw spin string (with its
    sign) means the layout matches the data dirs the user already
    knows: e.g. ``MAD_+0.94`` next to ``data/MAD_a+0.94/``."""
    return f"{model.flux}_{model.spin}"


class LazyDump:
    """A dump path that is only opened (pyharm ``FluidState``, ~0.6 s)
    if some volume actually has to be computed rather than loaded from
    the cache. Shared between the channels of one dump so a cache miss
    on several of them opens the file once."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._dump: Dump | None = None

    def get(self) -> Dump:
        if self._dump is None:
            self._dump = open_dump(self.path)
        return self._dump


def _as_dump(d: Dump | LazyDump) -> Dump:
    return d.get() if isinstance(d, LazyDump) else d


def resample_channel(
    d: Dump | LazyDump,
    ch: ChannelConfig,
    grid: CartGridSpec,
    *,
    cache_dir: Path | None,
    model: ModelConfig,
) -> tuple[np.ndarray, bool]:
    """Resample a scalar channel to the Cartesian grid in **linear space**.

    The per-channel ``log10``/``invert`` knobs are intentionally *not*
    applied here. They are render-space transforms (defined by where each
    channel sits in its colormap) and are applied once per frame after
    the time blend, via :func:`to_render_space`. Blending linear-space ρ
    makes the linear blend a simple mass-weighted average rather than a
    geometric mean, and avoids a log/exp round-trip per frame.

    Returns ``(volume, was_cached)``. The model (flux + spin) is folded
    into both the cache subdirectory and the hash key so MAD/SANE volumes
    can never serve each other's data: every v3 archive dump has exactly
    the same byte size, so mtime/size alone cannot discriminate.
    """
    model_key = model_cache_key(model)
    params = {
        "kind": "scalar",
        "field": ch.field,
        "n": int(grid.n),
        "r_max": float(grid.r_max),
        "fill_value": float(ch.fill_value),
        "model": model_key,
    }

    def compute() -> np.ndarray:
        return resample_spherical_to_cartesian(
            _as_dump(d), ch.field, grid, log10=False, fill_value=ch.fill_value
        )

    return load_or_compute(cache_dir, d.path, params, compute, subdir=model_key)


def resample_velocity(
    d: Dump | LazyDump,
    grid: CartGridSpec,
    v_max_c: float,
    *,
    cache_dir: Path | None,
    model: ModelConfig,
) -> tuple[np.ndarray, bool]:
    """Resample the Cartesian 3-velocity field to the same grid as the
    scalar channels. Cached the same way."""
    model_key = model_cache_key(model)
    params = {
        "kind": "velocity_3vec",
        "n": int(grid.n),
        "r_max": float(grid.r_max),
        "v_max_c": float(v_max_c),
        "model": model_key,
    }

    def compute() -> np.ndarray:
        dump = _as_dump(d)
        ucart = get_cartesian_3velocity(dump, v_max_c=v_max_c)
        return resample_vector_spherical_to_cartesian(dump, ucart, grid)

    return load_or_compute(cache_dir, d.path, params, compute, subdir=model_key)


def to_render_space(vol_lin: np.ndarray, ch: ChannelConfig) -> np.ndarray:
    """Apply per-channel render-space transforms (log10 then invert) to a
    blended linear-space volume."""
    if ch.log10:
        out = np.log10(np.maximum(vol_lin, 1e-30, dtype=np.float32))
    else:
        out = vol_lin
    if ch.invert:
        out = -out
    return out


@dataclass(frozen=True)
class DumpVolumes:
    disk: np.ndarray
    jet: np.ndarray | None
    vel: np.ndarray | None
    # Spline coefficients of ``disk`` / ``jet`` for cubic warp sampling
    # (see :meth:`WarpHelper.prefilter`); None when sampling trilinearly.
    disk_pre: np.ndarray | None = None
    jet_pre: np.ndarray | None = None

    @property
    def scalar_pairs(self) -> list[tuple[np.ndarray, np.ndarray | None]]:
        """``(raw, prefiltered)`` per scalar channel, disk first."""
        pairs: list[tuple[np.ndarray, np.ndarray | None]] = [(self.disk, self.disk_pre)]
        if self.jet is not None:
            pairs.append((self.jet, self.jet_pre))
        return pairs


class VolumeStore:
    """Resampled volumes of the source dumps, served to the frame loop.

    :meth:`prewarm` resamples every dump (threaded, through the on-disk
    cache). With a cache directory, results are then dropped and
    :meth:`get` reloads a dump from disk on demand (~50 ms), keeping only
    the ``keep`` most recently used dumps in RAM. That bounds peak memory
    at two dumps' worth of volumes instead of the whole sequence. A
    cache miss at that point (say a failed write earlier) simply
    recomputes. Without a cache directory there is nowhere else to keep
    the volumes, so :meth:`prewarm` holds all of them in memory.

    ``prefilter`` (typically :meth:`WarpHelper.prefilter` at order 3) is
    applied to each scalar volume once, the first time :meth:`get` hands
    the dump to the frame loop, and the result travels with the dump in
    the LRU so every frame of a segment reuses it. It is deliberately not
    part of :meth:`prewarm`: with a cache directory the prewarm results
    are discarded, and the coefficients are not worth caching on disk.
    """

    def __init__(
        self,
        paths: Sequence[Path],
        *,
        disk: ChannelConfig,
        jet: ChannelConfig | None,
        grid: CartGridSpec,
        cache_dir: Path | None,
        model: ModelConfig,
        v_max_c: float,
        with_velocity: bool,
        keep: int = 2,
        prefilter: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self._paths = list(paths)
        self._disk = disk
        self._jet = jet
        self._grid = grid
        self._cache_dir = cache_dir
        self._model = model
        self._v_max_c = v_max_c
        self._with_velocity = with_velocity
        self._keep = max(1, int(keep))
        self._prefilter = prefilter
        self._lru: OrderedDict[int, DumpVolumes] = OrderedDict()

    def volumes_per_dump(self) -> int:
        """Number of ``(n, n, n)`` float32 volumes held per resident dump."""
        scalars = 1 + (1 if self._jet is not None else 0)
        if self._prefilter is not None:
            scalars *= 2
        return scalars + (3 if self._with_velocity else 0)

    def _with_prefiltered(self, vols: DumpVolumes) -> DumpVolumes:
        if self._prefilter is None or vols.disk_pre is not None:
            return vols
        return replace(
            vols,
            disk_pre=self._prefilter(vols.disk),
            jet_pre=None if vols.jet is None else self._prefilter(vols.jet),
        )

    def _compute(self, i: int) -> tuple[DumpVolumes, int, int]:
        """Resample (or load) dump ``i``. Returns the volumes plus cache
        hit / total counts."""
        d = LazyDump(self._paths[i])
        hits = total = 0
        rho, hit = resample_channel(
            d, self._disk, self._grid, cache_dir=self._cache_dir, model=self._model
        )
        hits += int(hit)
        total += 1
        jet_v = None
        if self._jet is not None:
            jet_v, hit = resample_channel(
                d, self._jet, self._grid, cache_dir=self._cache_dir, model=self._model
            )
            hits += int(hit)
            total += 1
        vel_v = None
        if self._with_velocity:
            vel_v, hit = resample_velocity(
                d, self._grid, self._v_max_c, cache_dir=self._cache_dir, model=self._model
            )
            hits += int(hit)
            total += 1
        return DumpVolumes(rho, jet_v, vel_v), hits, total

    def prewarm(
        self, *, n_workers: int, on_done: Callable[[], None] | None = None
    ) -> tuple[int, int]:
        """Resample every dump. Returns ``(cache_hits, cache_total)``."""
        hits = total = 0
        indices = range(len(self._paths))

        def handle(i: int, result: tuple[DumpVolumes, int, int]) -> None:
            nonlocal hits, total
            vols, h, t = result
            hits += h
            total += t
            if self._cache_dir is None:
                self._lru[i] = vols
            if on_done is not None:
                on_done()

        if n_workers > 1 and len(self._paths) > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                for i, result in zip(indices, ex.map(self._compute, indices), strict=True):
                    handle(i, result)
        else:
            for i in indices:
                handle(i, self._compute(i))
        return hits, total

    def get(self, i: int) -> DumpVolumes:
        vols = self._lru.get(i)
        if vols is None:
            vols, _, _ = self._compute(i)
            self._lru[i] = vols
            if self._cache_dir is not None:
                while len(self._lru) > self._keep:
                    self._lru.popitem(last=False)
        else:
            self._lru.move_to_end(i)
        prepared = self._with_prefiltered(vols)
        if prepared is not vols:
            self._lru[i] = prepared
        return prepared


# ---------------------------------------------------------------------------
# Dump acquisition and selection
# ---------------------------------------------------------------------------


def ensure_dumps(cfg: RunConfig, model: ModelSpec, console: Console) -> None:
    """Fetch the dumps the ``[sequence]`` window needs (when downloads are
    enabled). Bootstraps the idx↔time relation from the first local dump."""
    dumps_dir = cfg.download.dest_dir
    seq = cfg.sequence
    dumps_dir.mkdir(parents=True, exist_ok=True)
    remotes = list_remote_files(model)
    if not remotes:
        raise RuntimeError(f"Server returned no dumps for {model.flux} {model.spin}")

    local_pairs = list_dumps_with_times(dumps_dir)
    if not local_pairs:
        # Bootstrap: download the earliest remote dump so we can read its
        # time and infer the (idx -> t) relation for this archive.
        first = min(remotes, key=lambda rf: parse_dump_index(rf.name))
        console.print(f"Bootstrapping idx<->time anchor with {first.name}...")
        download_files([first], dumps_dir, max_workers=cfg.download.workers, overwrite=False)
        local_pairs = list_dumps_with_times(dumps_dir)

    anchor = infer_idx_time_anchor(local_pairs)
    assert anchor is not None  # bootstrap above guarantees this

    # Default start = earliest available time across the full archive.
    if seq.start_M is not None:
        start_M = seq.start_M
    else:
        archive_idx_min = min(parse_dump_index(rf.name) for rf in remotes)
        start_M = anchor.time_for(archive_idx_min)

    plan = plan_window_downloads(
        remotes,
        local_dir=dumps_dir,
        anchor=anchor,
        start_M=start_M,
        duration_M=seq.duration_M,
        dumps=seq.dumps,
    )

    if plan.requested_cadence_M < plan.native_cadence_M - 1e-3:
        console.print(
            f"[yellow]Note:[/yellow] requested cadence {plan.requested_cadence_M:.2f} M "
            f"is finer than the archive's native {plan.native_cadence_M:.2f} M; "
            f"effective Δt = {plan.effective_cadence_M:.2f} M."
        )

    window = f"[{plan.window_start_M:.1f}, {plan.window_end_M:.1f}] M"
    if plan.to_download:
        console.print(
            f"Downloading [bold]{len(plan.to_download)}[/bold] dumps for window {window} "
            f"at Δt = {plan.effective_cadence_M:.2f} M "
            f"({len(plan.picked_indices)} total picked, "
            f"{len(plan.picked_indices) - len(plan.to_download)} already local)..."
        )
        download_files(
            plan.to_download,
            dumps_dir,
            max_workers=cfg.download.workers,
            overwrite=cfg.download.overwrite,
        )
        console.print(f"[green]Downloaded[/green] into {dumps_dir}")
    else:
        console.print(
            f"All {len(plan.picked_indices)} dumps already present for window {window} "
            f"at Δt = {plan.effective_cadence_M:.2f} M."
        )
    # The manifest describes what is on disk, not just this run's downloads.
    write_manifest(dumps_dir, model, [rf for rf in remotes if (dumps_dir / rf.name).exists()])


def select_source_dumps(
    cfg: RunConfig, console: Console
) -> list[tuple[Path, float]]:
    """Pick the source dumps for the ``[sequence]`` window from what is on
    disk. Returns ``(path, time_M)`` pairs sorted by time."""
    seq = cfg.sequence
    dumps_dir = cfg.download.dest_dir
    all_with_times = list_dumps_with_times(dumps_dir)
    if not all_with_times:
        raise FileNotFoundError(f"No torus.out0.*.h5 files found in {dumps_dir}")

    avail_t_min = all_with_times[0][1]
    avail_t_max = all_with_times[-1][1]
    start_M = seq.start_M if seq.start_M is not None else avail_t_min
    end_M = start_M + seq.duration_M

    # Tolerance handles the small (~1e-4 M) noise in iharm3d dump times, so
    # the endpoints picked by the planner aren't accidentally excluded here.
    win_tol = 1e-2
    in_window = [
        (p, t) for (p, t) in all_with_times if start_M - win_tol <= t <= end_M + win_tol
    ]
    if not in_window:
        raise ValueError(
            f"No dumps in time window [{start_M:.1f}, {end_M:.1f}] M. "
            f"Available range: [{avail_t_min:.1f}, {avail_t_max:.1f}] M "
            f"({len(all_with_times)} dumps)."
        )

    actual_start = in_window[0][1]
    actual_end = in_window[-1][1]
    if actual_start > start_M + 1.0 or actual_end < end_M - 1.0:
        console.print(
            f"[yellow]Note:[/yellow] requested window [{start_M:.1f}, {end_M:.1f}] M; "
            f"available coverage [{actual_start:.1f}, {actual_end:.1f}] M "
            f"(full archive: [{avail_t_min:.1f}, {avail_t_max:.1f}] M)."
        )

    # Nearest local dump to each uniformly spaced target time, at a cadence
    # snapped to the archive's native one: the same rule the download
    # planner uses, so leftover dumps from earlier runs at other cadences
    # cannot skew the spacing. The native cadence comes from the dump
    # indices (5 M per index for the v3 library), which is right even when
    # only every other dump is present locally.
    anchor = infer_idx_time_anchor(all_with_times)
    native = anchor.cadence_per_idx if (anchor is not None and len(all_with_times) > 1) else 0.0
    targets = target_times(start_M, seq.duration_M, seq.dumps, native)
    picked_idxs = pick_nearest_times(np.asarray([t for _p, t in in_window]), targets)
    picked = [in_window[i] for i in picked_idxs]
    if len(picked) != seq.dumps:
        console.print(
            f"[yellow]Note:[/yellow] using {len(picked)} source dumps "
            f"(requested {seq.dumps}; cadence snapped to the archive's {native:.1f} M)."
        )
    return picked


# ---------------------------------------------------------------------------
# Frame timing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameSchedule:
    """Uniformly spaced frame times across ``[times[0], times[-1]]``.

    With ``n_frames = (n_src - 1) * frames_per_dump + 1`` (see
    :func:`frame_count`) and evenly spaced source dumps, frame
    ``i * frames_per_dump`` falls exactly on dump ``i`` (``alpha = 0``),
    so "frames per dump" means what it says and the un-interpolated
    frames recur at a fixed period.
    """

    times: np.ndarray  # source dump times (M), ascending
    n_frames: int

    @property
    def t_start(self) -> float:
        return float(self.times[0])

    @property
    def t_end(self) -> float:
        return float(self.times[-1])

    @property
    def span_M(self) -> float:
        return self.t_end - self.t_start

    @property
    def dt_per_frame(self) -> float:
        return self.span_M / (self.n_frames - 1) if self.n_frames > 1 else 0.0

    def position(self, k: int) -> tuple[int, int, float]:
        """Map frame ``k`` to ``(i, j, alpha)``: interpolate between source
        dumps ``i`` and ``j = i + 1`` with weight ``alpha``."""
        n_src = len(self.times)
        if self.n_frames == 1 or n_src == 1 or self.t_end <= self.t_start:
            return 0, 0, 0.0
        if k >= self.n_frames - 1:
            return n_src - 1, n_src - 1, 0.0
        target_t = self.t_start + self.span_M * k / (self.n_frames - 1)
        i = int(np.searchsorted(self.times, target_t, side="right") - 1)
        i = max(0, min(i, n_src - 2))
        span = float(self.times[i + 1] - self.times[i])
        alpha = 0.0 if span <= 0.0 else (target_t - float(self.times[i])) / span
        return i, i + 1, float(min(1.0, max(0.0, alpha)))


def frame_count(n_src: int, frames_per_dump: int) -> int:
    """``frames_per_dump`` frames per source-dump interval, plus the final
    dump itself."""
    return max(1, (n_src - 1) * frames_per_dump + 1)


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def run_pipeline(cfg: RunConfig, *, console: Console | None = None) -> Path:
    """Execute a full run from a parsed config. Returns the mp4 path."""
    from .animate import encode_mp4_from_frames

    console = console or Console()
    model = ModelSpec(flux=cfg.model.flux, spin=cfg.model.spin)
    seq = cfg.sequence

    if cfg.download.enabled:
        ensure_dumps(cfg, model, console)

    picked = select_source_dumps(cfg, console)
    picked_paths = [p for (p, _t) in picked]
    n_src = len(picked_paths)
    times_arr = np.asarray([t for (_p, t) in picked], dtype=np.float64)
    schedule = FrameSchedule(times=times_arr, n_frames=frame_count(n_src, seq.frames_per_dump))
    n_frames = schedule.n_frames

    grid = CartGridSpec(n=cfg.resample.n, r_max=cfg.resample.r_max, block=cfg.resample.block)
    cache_dir = cfg.resample.cache_dir
    seq.frames_dir.mkdir(parents=True, exist_ok=True)

    render_spec = RenderSpec(
        img_size=(cfg.render.width, cfg.render.height),
        background=cfg.render.background,
        azimuth_deg=cfg.render.azimuth_deg,
        elevation_deg=cfg.render.elevation_deg,
        zoom=cfg.render.zoom,
        opacity_unit_distance=cfg.render.opacity_unit_distance,
        shade=cfg.render.shade,
        ambient=cfg.render.ambient,
        diffuse=cfg.render.diffuse,
        specular=cfg.render.specular,
    )

    # (name, config, preset) per rendered channel.
    channel_defs: list[tuple[str, ChannelConfig, TransferPreset]] = [
        ("disk", cfg.disk, TransferPreset(cmap=cfg.disk.cmap, opacity=list(cfg.disk.opacity), clim=cfg.disk.clim))
    ]
    if cfg.jet is not None:
        channel_defs.append(
            ("jet", cfg.jet, TransferPreset(cmap=cfg.jet.cmap, opacity=list(cfg.jet.opacity), clim=cfg.jet.clim))
        )

    # -- report --------------------------------------------------------
    wall_seconds = n_frames / max(1, seq.fps)
    sim_per_wall = schedule.span_M / wall_seconds if wall_seconds > 0 else 0.0
    if n_src > 1:
        dts = np.diff(times_arr)
        console.print(
            f"Window: [{schedule.t_start:.1f}, {schedule.t_end:.1f}] M (span {schedule.span_M:.1f} M). "
            f"Source dumps: {n_src} (Δt min/median/max = "
            f"{dts.min():.2f}/{float(np.median(dts)):.2f}/{dts.max():.2f} M)."
        )
    else:
        console.print(f"Window: t = {schedule.t_start:.1f} M (single dump, no interpolation).")
    console.print(
        f"Output: {n_frames} frames @ {seq.fps} fps → {wall_seconds:.2f} s of video, "
        f"{schedule.dt_per_frame:.3f} M/frame ({sim_per_wall:.1f} M per wall-second)."
    )

    use_warp = cfg.interp.method == "warp" and n_src > 1
    if cfg.interp.method == "warp" and n_src <= 1:
        console.print(
            "[yellow]Note:[/yellow] interp.method = 'warp' has no effect with "
            "a single source dump; falling back to no interpolation."
        )

    n_workers = max(1, int(cfg.perf.workers))

    # -- warp helper ---------------------------------------------------
    # Built before the store because the store prefilters volumes for it
    # at order 3. The console summary follows below.
    warp_helper: WarpHelper | None = None
    r_horizon = r_safe = 0.0
    if use_warp:
        r_horizon = kerr_horizon_radius(parse_spin_string(cfg.model.spin))
        # Default safe radius = horizon + 1 r_g. Conservative for high spin
        # (a=+0.94 -> 2.34); Schwarzschild or low-prograde flows may want
        # this pushed out to ~ISCO + buffer. A value <= r_horizon disables
        # the mask entirely (raw warp everywhere).
        r_safe = (
            r_horizon + 1.0
            if cfg.interp.linear_blend_below_rg is None
            else float(cfg.interp.linear_blend_below_rg)
        )
        mask_kw = (
            dict(r_horizon=r_horizon, linear_below_rg=r_safe) if r_safe > r_horizon else {}
        )
        warp_helper = WarpHelper(
            grid.n, grid.r_max, n_workers=n_workers, order=cfg.interp.order, **mask_kw
        )

    store = VolumeStore(
        picked_paths,
        disk=cfg.disk,
        jet=cfg.jet,
        grid=grid,
        cache_dir=cache_dir,
        model=cfg.model,
        v_max_c=cfg.interp.v_max_c,
        with_velocity=use_warp,
        prefilter=(
            warp_helper.prefilter
            if warp_helper is not None and warp_helper.needs_prefilter
            else None
        ),
    )
    gb_per_dump = grid.n**3 * 4 * store.volumes_per_dump() / 1024**3
    resident = 2 if cache_dir is not None else n_src
    if warp_helper is not None:
        sampling = "cubic B-spline" if warp_helper.needs_prefilter else "trilinear"
        console.print(
            f"Interp: [bold]warp[/bold] (semi-Lagrangian, {sampling} sampling, "
            f"v_max = {cfg.interp.v_max_c:.2f} c)."
        )
        if r_safe > r_horizon:
            console.print(
                f"  Horizon mask: linear blend for r < {r_horizon:.2f} r_g "
                f"(event horizon), smooth taper to full warp by {r_safe:.2f} r_g."
            )
        else:
            console.print(
                f"  Horizon mask: [yellow]disabled[/yellow] "
                f"(linear_blend_below_rg = {r_safe:.2f} <= r_horizon = {r_horizon:.2f})."
            )
    else:
        console.print("Interp: [bold]linear[/bold] (voxel arithmetic blend).")
    console.print(
        f"Volumes: {gb_per_dump * 1024:.0f} MB per source dump, "
        f"{resident} resident → ~{gb_per_dump * resident:.1f} GB peak."
    )
    if cache_dir is not None:
        console.print(
            f"Resample cache: [bold]{cache_dir}/{model_cache_key(cfg.model)}[/bold] "
            f"(delete the model subdir to force recompute for this model only, "
            f"or {cache_dir} for all)."
        )
    else:
        console.print(
            "[yellow]Note:[/yellow] resample cache disabled; every source dump stays in RAM."
        )
    if n_workers > 1:
        console.print(f"Workers: [bold]{n_workers}[/bold] (resample pool and warp sampling).")

    # -- resample ------------------------------------------------------
    with Progress(*PROGRESS_COLUMNS, console=console, transient=False) as progress:
        task = progress.add_task("Resampling source dumps", total=n_src)
        cache_hits, cache_total = store.prewarm(
            n_workers=n_workers, on_done=lambda: progress.advance(task)
        )
    if cache_dir is not None and cache_total > 0:
        console.print(
            f"  Cache: {cache_hits}/{cache_total} volumes loaded from disk "
            f"({cache_total - cache_hits} freshly computed)."
        )

    # -- frames --------------------------------------------------------
    def build_frame(k: int) -> list[Channel]:
        i, j, alpha = schedule.position(k)
        vi = store.get(i)
        vj = store.get(j)
        pairs = [(a, b) for (a, _), (b, _) in zip(vi.scalar_pairs, vj.scalar_pairs, strict=True)]
        if warp_helper is not None and j != i:
            seg_dt = float(times_arr[j] - times_arr[i])
            pre_pairs = None
            if warp_helper.needs_prefilter:
                pre_pairs = [
                    (a, b)  # type: ignore[misc]
                    for (_, a), (_, b) in zip(vi.scalar_pairs, vj.scalar_pairs, strict=True)
                ]
            blended = warp_blend_many(
                pairs, vi.vel, vj.vel, alpha, seg_dt, helper=warp_helper, pre_pairs=pre_pairs  # type: ignore[arg-type]
            )
        else:
            blended = [linear_blend(a, b, alpha) for a, b in pairs]
        return [
            Channel(name=name, volume=to_render_space(vol, ch_cfg), preset=preset)
            for (name, ch_cfg, preset), vol in zip(channel_defs, blended, strict=True)
        ]

    channel_specs = [(name, preset) for name, _cfg, preset in channel_defs]
    try:
        with Progress(*PROGRESS_COLUMNS, console=console, transient=False) as progress:
            task = progress.add_task("Rendering frames", total=n_frames)
            # Interpolate frame k+1 on a worker thread while frame k renders
            # on the GPU. The renderer stays on this thread (VTK requires
            # it); the worker only touches NumPy/SciPy, which release the GIL.
            with silence_native_stderr(), FrameRenderer(
                channel_specs, grid=grid, render=render_spec
            ) as renderer, ThreadPoolExecutor(max_workers=1) as lookahead:
                pending = lookahead.submit(build_frame, 0)
                for k in range(n_frames):
                    channels = pending.result()
                    if k + 1 < n_frames:
                        pending = lookahead.submit(build_frame, k + 1)
                    renderer.render(channels, seq.frames_dir / f"frame_{k:05d}.png")
                    progress.advance(task)
    finally:
        if warp_helper is not None:
            warp_helper.close()

    console.print(f"[green]Wrote[/green] {n_frames} frames to {seq.frames_dir}")
    encode_mp4_from_frames(seq.frames_dir, seq.mp4_path, fps=seq.fps)
    console.print(f"[green]Wrote[/green] {seq.mp4_path}")
    return seq.mp4_path
