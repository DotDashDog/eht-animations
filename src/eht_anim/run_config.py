from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class ModelConfig:
    flux: str
    spin: str


@dataclass(frozen=True)
class DownloadConfig:
    """Auto-download settings.

    When ``enabled`` is true, the run command will fetch any missing dumps
    needed to satisfy the ``[sequence]`` window and cadence (effectively
    sequence-driven). Already-present files are skipped.
    """

    enabled: bool
    dest_dir: Path
    workers: int
    overwrite: bool


@dataclass(frozen=True)
class ResampleConfig:
    """Cartesian resampling parameters.

    ``cache_dir`` (when set) enables an on-disk cache of resampled
    volumes keyed on (dump file mtime + size, grid spec, field, etc.).
    Repeat runs with the same data + grid spec are then near-instantaneous
    on the resample stage. Set to ``None`` (or omit ``cache_dir`` entirely
    in TOML) to disable; delete the directory to invalidate."""

    n: int
    r_max: float
    block: int
    cache_dir: Path | None


@dataclass(frozen=True)
class ChannelConfig:
    """One scalar field rendered as one volume.

    The colormap range (``clim``) is what positions this channel inside the
    palette: a low ``clim`` puts it in the dim/warm end, a high ``clim`` puts
    it in the bright/highlight end. Sharing a ``cmap`` across channels gives
    a single continuous palette while keeping disk vs jet visually distinct
    by *position* rather than *color family*.
    """

    field: str
    log10: bool
    invert: bool  # negate field before mapping (useful when "low value = jet", e.g. beta)
    fill_value: float  # in linear (pre-log10) units; rarely matters with theta-clamp
    cmap: str
    clim: tuple[float, float] | None
    opacity: Sequence[float]


@dataclass(frozen=True)
class RenderConfig:
    width: int
    height: int
    background: str
    azimuth_deg: float
    elevation_deg: float
    zoom: float
    opacity_unit_distance: float | None
    shade: bool
    ambient: float
    diffuse: float
    specular: float


@dataclass(frozen=True)
class InterpConfig:
    """Time-domain interpolation between source dumps.

    ``method = "linear"`` is the default voxel-by-voxel arithmetic blend
    (in linear space when the channel is log10). It's cheap and stable but
    smears bright moving features at intermediate alpha because two
    snapshots' clumps sit at different positions; the blend produces two
    half-amplitude clumps and a perceptible per-segment dimming.

    ``method = "warp"`` performs two-sided semi-Lagrangian advection: each
    output frame samples the two bracketing snapshots at positions
    displaced along the dump's velocity field, so features follow the
    fluid. Eliminates the smearing on slow playback (most visible near
    the horizon) at the cost of also keeping a (3, n, n, n) velocity
    volume per source dump (≈4× the per-dump memory).

    ``v_max_c`` caps the velocity magnitude (in units of c) used by the
    warp; pyharm's ``ucon_base``-derived 3-velocity can approach c in
    low-density regions where the data is meaningless and the warp would
    jump unphysically.

    ``linear_blend_below_rg`` falls back to linear interpolation inside a
    sphere of this radius around the BH (smooth taper from r_horizon).
    The warp method assumes a coherent velocity field, but the inner
    plunging region of MAD flows is turbulent and the single-step Euler
    advection there can place sources on the wrong side of the BH or in
    very low-density bands, producing a per-segment flicker right at
    the horizon edge. ``None`` (default) auto-selects ``r_horizon + 1.0``
    in r_g, which is conservative for high-spin prograde flows; bump it
    up for low spin (Schwarzschild ISCO is at 6 r_g).

    ``order`` is the warp's volume-sampling order: 1 (trilinear, default)
    or 3 (cubic B-spline). Trilinear sampling blurs the in-between frames
    slightly while frames that land on a dump stay sharp, which at
    several frames per dump shows as a brightness pulse and a "swell" of
    thin features at the dump cadence. Order 3 removes that at roughly
    6x the sampling cost per frame plus one prefilter per dump.
    """

    method: str  # "linear" or "warp"
    v_max_c: float
    linear_blend_below_rg: float | None
    order: int = 1


@dataclass(frozen=True)
class SequenceConfig:
    """Time-based animation window.

    The video covers a window of simulation time of length ``duration_M``
    (in code units M = GM/c^3) starting at ``start_M`` (defaults to the
    earliest available dump). ``dumps`` sets the source-dump cadence,
    ``duration_M / (dumps - 1)``, rounded to a multiple of the archive's
    native cadence; the local dumps nearest to the resulting evenly
    spaced target times are used (so the count can differ from ``dumps``
    by one), then voxel-interpolated at uniform Δt_M intervals to produce
    the output frames.

    Total frames = (dumps - 1) * frames_per_dump + 1, so with evenly
    spaced dumps every source dump lands exactly on a frame. Wall-clock
    duration of the encoded mp4 = total_frames / fps. The simulation-time
    rate of the playback is therefore duration_M * fps / total_frames
    (M per second of video).
    """

    duration_M: float
    start_M: float | None
    dumps: int
    frames_per_dump: int
    fps: int
    frames_dir: Path
    mp4_path: Path


@dataclass(frozen=True)
class PerfConfig:
    """Shared parallelism settings for compute-heavy stages.

    ``workers`` is used both for the across-dump resample pool and for
    the slab-parallel sampler inside :class:`~eht_anim.warp.WarpHelper`.
    The two stages don't overlap in time, so it's safe to dedicate the
    same core budget to both. Default: ``min(8, os.cpu_count())``.

    Set to ``1`` for fully serial execution (useful for debugging or
    when running alongside other heavy workloads)."""

    workers: int


@dataclass(frozen=True)
class RunConfig:
    model: ModelConfig
    download: DownloadConfig
    resample: ResampleConfig
    disk: ChannelConfig
    jet: ChannelConfig | None
    render: RenderConfig
    sequence: SequenceConfig
    interp: InterpConfig
    perf: PerfConfig


def _p(p: str | Path) -> Path:
    return p if isinstance(p, Path) else Path(p)


def _parse_channel(raw: dict, *, default_field: str, default_clim: tuple[float, float]) -> ChannelConfig:
    opacity = raw.get("opacity")
    if opacity is None:
        opacity = [0.0, 0.0, 0.02, 0.06, 0.12, 0.2, 0.32, 0.45, 0.6, 0.75]
    clim_raw = raw.get("clim", default_clim)
    clim_t = (float(clim_raw[0]), float(clim_raw[1])) if clim_raw is not None else None
    return ChannelConfig(
        field=str(raw.get("field", default_field)),
        log10=bool(raw.get("log10", True)),
        invert=bool(raw.get("invert", False)),
        fill_value=float(raw.get("fill_value", 0.0)),
        cmap=str(raw.get("cmap", "inferno")),
        clim=clim_t,
        opacity=[float(x) for x in opacity],
    )


def load_run_config(path: Path) -> RunConfig:
    import tomllib

    raw = tomllib.loads(path.read_text())

    model = raw["model"]
    model_cfg = ModelConfig(flux=str(model["flux"]), spin=str(model["spin"]))

    dl = raw.get("download", {})
    if "count" in dl:
        # Quietly drop the legacy field — downloads are now sequence-driven.
        # We don't raise because the field is harmless; just a stale knob.
        pass
    download_cfg = DownloadConfig(
        enabled=bool(dl.get("enabled", False)),
        dest_dir=_p(dl.get("dest_dir", "data")),
        workers=int(dl.get("workers", 4)),
        overwrite=bool(dl.get("overwrite", False)),
    )

    res = raw.get("resample", {})
    cache_raw = res.get("cache_dir", "cache/resample")
    cache_dir: Path | None
    if cache_raw is None or (isinstance(cache_raw, str) and cache_raw == ""):
        cache_dir = None
    else:
        cache_dir = _p(cache_raw)
    res_cfg = ResampleConfig(
        n=int(res.get("n", 96)),
        r_max=float(res.get("r_max", 30.0)),
        block=int(res.get("block", 8)),
        cache_dir=cache_dir,
    )

    if "disk" not in raw:
        raise ValueError("config must include a [disk] section")
    disk_cfg = _parse_channel(raw["disk"], default_field="rho", default_clim=(-4.0, 0.0))

    jet_cfg: ChannelConfig | None
    if "jet" in raw and raw["jet"].get("enabled", True):
        jet_cfg = _parse_channel(raw["jet"], default_field="sigma", default_clim=(0.0, 2.0))
    else:
        jet_cfg = None

    r = raw.get("render", {})
    render_cfg = RenderConfig(
        width=int(r.get("width", 1280)),
        height=int(r.get("height", 720)),
        background=str(r.get("background", "black")),
        azimuth_deg=float(r.get("azimuth_deg", 50.0)),
        elevation_deg=float(r.get("elevation_deg", 25.0)),
        zoom=float(r.get("zoom", 1.4)),
        opacity_unit_distance=(
            None
            if r.get("opacity_unit_distance", 8.0) is None
            else float(r.get("opacity_unit_distance", 8.0))
        ),
        shade=bool(r.get("shade", True)),
        ambient=float(r.get("ambient", 0.5)),
        diffuse=float(r.get("diffuse", 0.6)),
        specular=float(r.get("specular", 0.1)),
    )

    s = raw.get("sequence", {})
    legacy = [k for k in ("source_dumps", "frames") if k in s]
    if legacy:
        raise ValueError(
            f"sequence.{', sequence.'.join(legacy)} are no longer supported. "
            "Use sequence.duration_M, sequence.dumps, sequence.frames_per_dump, "
            "and sequence.fps instead (see config.example.toml)."
        )
    if "duration_M" not in s:
        raise ValueError("sequence.duration_M is required (in code units M)")
    duration_M = float(s["duration_M"])
    if duration_M <= 0:
        raise ValueError("sequence.duration_M must be > 0")
    dumps = int(s.get("dumps", 50))
    if dumps < 1:
        raise ValueError("sequence.dumps must be >= 1")
    fpd = int(s.get("frames_per_dump", 6))
    if fpd < 1:
        raise ValueError("sequence.frames_per_dump must be >= 1")
    seq_cfg = SequenceConfig(
        duration_M=duration_M,
        start_M=(float(s["start_M"]) if "start_M" in s else None),
        dumps=dumps,
        frames_per_dump=fpd,
        fps=int(s.get("fps", 24)),
        frames_dir=_p(s.get("frames_dir", "out/frames")),
        mp4_path=_p(s.get("mp4_path", "out/loop.mp4")),
    )

    interp_raw = raw.get("interp", {})
    method = str(interp_raw.get("method", "linear")).lower()
    if method not in ("linear", "warp"):
        raise ValueError(
            f"interp.method must be 'linear' or 'warp' (got {method!r})"
        )
    lin_below_raw = interp_raw.get("linear_blend_below_rg", None)
    lin_below: float | None
    if lin_below_raw is None:
        lin_below = None
    else:
        lin_below = float(lin_below_raw)
        if lin_below < 0:
            raise ValueError("interp.linear_blend_below_rg must be >= 0")
    order = int(interp_raw.get("order", 1))
    if order not in (1, 3):
        raise ValueError(f"interp.order must be 1 (trilinear) or 3 (cubic) (got {order})")
    interp_cfg = InterpConfig(
        method=method,
        v_max_c=float(interp_raw.get("v_max_c", 0.95)),
        linear_blend_below_rg=lin_below,
        order=order,
    )

    perf_raw = raw.get("perf", {})
    default_workers = min(8, os.cpu_count() or 1)
    workers = int(perf_raw.get("workers", default_workers))
    if workers < 1:
        raise ValueError("perf.workers must be >= 1")
    perf_cfg = PerfConfig(workers=workers)

    return RunConfig(
        model=model_cfg,
        download=download_cfg,
        resample=res_cfg,
        disk=disk_cfg,
        jet=jet_cfg,
        render=render_cfg,
        sequence=seq_cfg,
        interp=interp_cfg,
        perf=perf_cfg,
    )
