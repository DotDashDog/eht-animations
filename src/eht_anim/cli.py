from __future__ import annotations

import os

# Silence macOS's "Context leak detected, msgtracer returned -1" warnings
# emitted by Cocoa/Mach when graphics contexts churn (e.g. our per-frame
# off-screen VTK plotters). Benign cosmetic noise, not a real leak. Must
# be set before any framework imports it.
os.environ.setdefault("OS_ACTIVITY_MODE", "disable")

from pathlib import Path

import numpy as np
import typer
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
    pick_evenly_spaced,
    plan_window_downloads,
    write_manifest,
)
from .io import get_cartesian_3velocity, list_dumps_with_times, open_dump
from .render import (
    Channel,
    FrameRenderer,
    RenderSpec,
    render_channels_pyvista,
    render_volume_pyvista,
    silence_native_stderr,
)
from .resample import (
    CartGridSpec,
    cache_volume_npz,
    resample_spherical_to_cartesian,
    resample_vector_spherical_to_cartesian,
)
from .run_config import ChannelConfig, ModelConfig, RunConfig, load_run_config
from .transfer import TransferPreset


app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()


@app.command("list")
def list_files(
    flux: str = typer.Option(..., help="MAD or SANE"),
    spin: str = typer.Option(..., help="e.g. +0.94, 0, -0.5, -0.94_new (SANE only)"),
    limit: int = typer.Option(20, help="Show first N files"),
):
    model = ModelSpec(flux=flux, spin=spin)
    files = list_remote_files(model)
    for rf in files[:limit]:
        console.print(f"[bold]{rf.name}[/bold]  {rf.size_str or ''}  {rf.url}")
    console.print(f"\nTotal: {len(files)} files")


@app.command()
def download(
    flux: str = typer.Option(..., help="MAD or SANE"),
    spin: str = typer.Option(..., help="e.g. +0.94, 0, -0.5, -0.94_new (SANE only)"),
    dest: Path = typer.Option(..., help="Destination directory"),
    count: int = typer.Option(50, help="Number of dumps to download (evenly spaced)"),
    workers: int = typer.Option(4, help="Concurrent downloads"),
    overwrite: bool = typer.Option(False, help="Overwrite existing files"),
):
    model = ModelSpec(flux=flux, spin=spin)
    files = list_remote_files(model)
    picked = pick_evenly_spaced(files, count=count)
    write_manifest(dest, model, picked)
    download_files(picked, dest, max_workers=workers, overwrite=overwrite)
    console.print(f"[green]Done[/green]. Downloaded into {dest}")


@app.command("render-single")
def render_single(
    dump: Path = typer.Option(..., exists=True, dir_okay=False),
    field: str = typer.Option("rho", help="pyharm key, e.g. rho, sigma, beta"),
    out: Path = typer.Option(..., help="Output image path (png)"),
    n: int = typer.Option(128, help="Cartesian grid resolution (preview default)"),
    r_max: float = typer.Option(35.0, help="Cartesian half-width in code units (r_g)"),
    block: int = typer.Option(8, help="Resample x-slab thickness (memory control)"),
    log10: bool = typer.Option(True, help="Apply log10(field) before rendering"),
):
    d = open_dump(dump)
    grid = CartGridSpec(n=n, r_max=r_max, block=block)
    vol = resample_spherical_to_cartesian(d, field, grid, log10=log10)

    cache_volume_npz(
        Path("cache") / f"{dump.stem}_{field}_n{n}_r{int(r_max)}.npz",
        vol,
        grid,
    )

    preset = TransferPreset(
        cmap="inferno",
        opacity=[0.0, 0.0, 0.02, 0.08, 0.18, 0.30, 0.45, 0.55, 0.65, 0.75],
        clim=None,  # auto
    )
    render_volume_pyvista(vol, out, grid=grid, preset=preset, render=RenderSpec())
    console.print(f"[green]Wrote[/green] {out}")


def _model_cache_key(model: ModelConfig) -> str:
    """Filesystem-safe model identifier used both as a cache subdirectory
    name and as a hash-key entry. Keeping the raw spin string (with its
    sign) means the layout matches the data dirs the user already
    knows: e.g. ``MAD_+0.94`` next to ``data/MAD_a+0.94/``."""
    return f"{model.flux}_{model.spin}"


def _resample_channel(
    d,
    ch: ChannelConfig,
    grid: CartGridSpec,
    *,
    cache_dir: Path | None,
    model: ModelConfig,
) -> tuple[np.ndarray, bool]:
    """Resample a scalar channel to the Cartesian grid in **linear space**.

    The per-channel ``log10``/``invert`` knobs are intentionally *not*
    applied here. They are render-space transforms (defined by where each
    channel sits in its colormap) and the pipeline now applies them once
    per frame after the per-frame blend, via :func:`_to_render_space`.
    Doing the blend on linear-space ρ avoids the log/exp round-trip the
    old code paid every frame, and makes the linear blend physically a
    simple mass-weighted average rather than a geometric mean.

    Returns ``(volume, was_cached)`` so the caller can report cache hits.

    The model (flux + spin) is folded into both the cache subdirectory
    and the cache hash key so MAD/SANE volumes can never accidentally
    serve each other's data — every v3 archive dump is exactly the same
    byte size, so mtime/size alone are not enough to discriminate.
    """
    model_key = _model_cache_key(model)
    params = {
        "kind": "scalar",
        "field": ch.field,
        "n": int(grid.n),
        "r_max": float(grid.r_max),
        "block": int(grid.block),
        "fill_value": float(ch.fill_value),
        "model": model_key,
    }

    def compute() -> np.ndarray:
        return resample_spherical_to_cartesian(
            d, ch.field, grid, log10=False, fill_value=ch.fill_value,
        )

    return load_or_compute(cache_dir, d.path, params, compute, subdir=model_key)


def _resample_velocity(
    d,
    grid: CartGridSpec,
    v_max_c: float,
    *,
    cache_dir: Path | None,
    model: ModelConfig,
) -> tuple[np.ndarray, bool]:
    """Resample the Cartesian 3-velocity field to the same grid as the
    scalar channels. Cached the same way (per-model subdir + model in
    the hash key)."""
    model_key = _model_cache_key(model)
    params = {
        "kind": "velocity_3vec",
        "n": int(grid.n),
        "r_max": float(grid.r_max),
        "block": int(grid.block),
        "v_max_c": float(v_max_c),
        "model": model_key,
    }

    def compute() -> np.ndarray:
        ucart = get_cartesian_3velocity(d, v_max_c=v_max_c)
        return resample_vector_spherical_to_cartesian(d, ucart, grid)

    return load_or_compute(cache_dir, d.path, params, compute, subdir=model_key)


def _to_render_space(vol_lin: np.ndarray, ch: ChannelConfig) -> np.ndarray:
    """Apply per-channel render-space transforms (log10 then invert) to a
    blended linear-space volume."""
    if ch.log10:
        out = np.log10(np.maximum(vol_lin, 1e-30, dtype=np.float32))
    else:
        out = vol_lin
    if ch.invert:
        out = -out
    return out


def _kerr_horizon_radius(spin: float) -> float:
    """Outer event-horizon radius (in r_g) for spin parameter ``spin = a/M``.

    Valid for ``|a| <= 1``; the outer horizon is at
    :math:`r_+ = M(1 + \\sqrt{1 - a^2})`. Returns 2 r_g for Schwarzschild,
    and approaches 1 r_g as ``|a| -> 1``.
    """
    a = float(spin)
    if abs(a) > 1.0:
        raise ValueError(f"|spin| must be <= 1 (got {a})")
    return 1.0 + float(np.sqrt(max(0.0, 1.0 - a * a)))


def parse_spin_string(spin: str) -> float:
    """Parse a model-spec spin string (e.g. ``"+0.94"``, ``"-0.5"``,
    ``"-0.94_new"``) to a float. Anything past the leading numeric prefix
    is dropped (used for archive variants like ``"_new"``)."""
    s = spin.strip()
    if not s:
        raise ValueError("empty spin string")
    end = 1 if s[0] in "+-" else 0
    while end < len(s) and (s[end].isdigit() or s[end] == "."):
        end += 1
    if end == 0 or (end == 1 and s[0] in "+-"):
        raise ValueError(f"could not parse spin: {spin!r}")
    return float(s[:end])


class WarpHelper:
    """Pre-computes coordinate grids for one-step semi-Lagrangian volume
    advection in cylindrical (R, θ, z) coordinates around the BH spin axis.

    Why cylindrical and not Cartesian? At small radii the dominant motion
    is orbital, and a Cartesian one-step Euler step approximates an arc
    by a straight chord — with our 5 M dump cadence and r ≲ 3 r_g the
    angular travel is large (≈60°-100° per dump), and the chord falls
    over a radius_g away from the actual arc. In cylindrical coordinates
    the orbital component is just an angular shift Δθ = Δt · v_θ / R,
    which is *exact* whenever ω is constant along the trajectory (true
    for Keplerian flow). Vertical and radial components reduce to plain
    Euler steps — strictly no worse than the Cartesian version. The cost
    is identical (one ``map_coordinates`` call per advect, plus a handful
    of cheap per-voxel arithmetic ops for the coord transform).

    Built once per run (shared between channels) since the grid spec is
    fixed.

    The optional ``r_horizon`` and ``linear_below_rg`` arguments enable a
    smooth radial mask: voxels at ``r < r_horizon`` are tagged for full
    linear blending (mask = 0), voxels at ``r >= linear_below_rg`` for
    full warp (mask = 1), with a smoothstep taper in between. The mask
    is what ``_warp_interp_volumes`` uses to side-step the warp inside
    the plunging region where MAD turbulence + huge per-step
    displacements cause horizon-edge flicker.

    ``n_workers`` controls intra-call parallelism in :meth:`advect`. The
    SciPy ``map_coordinates`` C kernel releases the GIL, so threading
    it across z-slabs gives near-linear speedup up to ~4 cores. Set to
    1 for a strictly serial advect.
    """

    def __init__(
        self,
        n: int,
        r_max: float,
        *,
        r_horizon: float | None = None,
        linear_below_rg: float | None = None,
        n_workers: int = 1,
    ) -> None:
        self.n = int(n)
        self.r_max = float(r_max)
        self.phys_per_voxel = 2.0 * self.r_max / max(1, self.n - 1)
        self._n_workers = max(1, int(n_workers))
        self._pool = None  # lazy ThreadPoolExecutor
        # Physical voxel-center coordinates, shape (n, n, n) each.
        idx = np.arange(self.n, dtype=np.float32)
        ii, jj, kk = np.meshgrid(idx, idx, idx, indexing="ij")
        x = (ii * self.phys_per_voxel - self.r_max).astype(np.float32)
        y = (jj * self.phys_per_voxel - self.r_max).astype(np.float32)
        self._z = (kk * self.phys_per_voxel - self.r_max).astype(np.float32)
        # Cylindrical decomposition of the Eulerian grid (constant; cached).
        self._R = np.sqrt(x * x + y * y).astype(np.float32)
        # cos θ, sin θ at every voxel (handles axis robustly via R floor).
        R_safe = np.maximum(self._R, 0.5 * self.phys_per_voxel)
        self._cos_th = (x / R_safe).astype(np.float32)
        self._sin_th = (y / R_safe).astype(np.float32)

        # Optional horizon-aware blend mask. Stored as float32 (n,n,n) so we
        # can multiply blends element-wise without broadcasting cost.
        # Use the cylindrical R + z we already cached instead of x + y + z;
        # saves recomputing one (n,n,n) sqrt and one (n,n,n) array of x²+y².
        self.warp_weight: np.ndarray | None = None
        if r_horizon is not None and linear_below_rg is not None:
            r_h = float(r_horizon)
            r_safe = float(linear_below_rg)
            if r_safe > r_h:
                R3d = np.sqrt(
                    self._R * self._R + self._z * self._z, dtype=np.float32
                )
                t = np.clip((R3d - r_h) / (r_safe - r_h), 0.0, 1.0).astype(
                    np.float32, copy=False
                )
                # Smoothstep: 0 at r=r_h, 1 at r=r_safe, with zero slope at both ends.
                self.warp_weight = (t * t * (3.0 - 2.0 * t)).astype(
                    np.float32, copy=False
                )
            elif r_safe == r_h:
                R3d = np.sqrt(
                    self._R * self._R + self._z * self._z, dtype=np.float32
                )
                self.warp_weight = (R3d >= r_h).astype(np.float32, copy=False)

        # x and y are no longer needed after R, cos_th, sin_th are derived.
        # Their two (n,n,n) float32 arrays cost ≈64 MB at n=256 / ≈108 MB at
        # n=300 each — the bulk of the per-helper RAM. Drop the local refs.
        del x, y

    def _get_pool(self):
        if self._n_workers <= 1:
            return None
        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(max_workers=self._n_workers)
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def __enter__(self) -> "WarpHelper":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def advect(self, vol: np.ndarray, vel: np.ndarray, signed_dt: float) -> np.ndarray:
        """One-step semi-Lagrangian advection of ``vol`` by ``signed_dt``
        (in M) under the frozen velocity field ``vel`` (shape
        ``(3, n, n, n)``, components in *c*; Cartesian KS frame).

        Positive ``signed_dt`` evolves the field forward in time:
        ``vol_new(x) = vol(x_src)`` where ``x_src`` is the position at
        time 0 of the parcel currently at ``x``. We compute ``x_src`` in
        cylindrical coordinates (so orbital motion follows arcs, not
        chords) and then resample ``vol`` at the corresponding Cartesian
        voxel indices via trilinear interpolation. ``signed_dt = 0``
        returns ``vol`` unchanged (bit-exact).

        With ``n_workers > 1`` the trilinear sample is partitioned along
        the z axis and run on a shared ``ThreadPoolExecutor``. SciPy's
        ``map_coordinates`` releases the GIL during the C kernel, so this
        delivers wall-clock speedup roughly proportional to core count
        (typically 2.5×–3× at 4 workers on a laptop).
        """
        from scipy.ndimage import map_coordinates

        if signed_dt == 0.0:
            return vol

        v_x, v_y, v_z = vel[0], vel[1], vel[2]
        # Project Cartesian velocity onto cylindrical (R̂, θ̂, ẑ).
        v_R = v_x * self._cos_th + v_y * self._sin_th
        v_th_lin = -v_x * self._sin_th + v_y * self._cos_th  # linear, not angular

        # Backward characteristic in cylindrical coords. Clamping R near
        # the axis caps the angular step so on-axis voxels (where θ is
        # ill-defined and v_θ_lin is tiny) just translate.
        R_safe = np.maximum(self._R, 0.5 * self.phys_per_voxel)
        R_src = self._R - signed_dt * v_R
        delta_theta = signed_dt * v_th_lin / R_safe
        cos_dt = np.cos(delta_theta, dtype=np.float32)
        sin_dt = np.sin(delta_theta, dtype=np.float32)
        # Rotate the (cos θ, sin θ) at each voxel by -delta_theta and
        # rescale to R_src; this is x_src = R_src·cos(θ - Δθ),
        # y_src = R_src·sin(θ - Δθ) without ever computing θ itself.
        cos_th_src = self._cos_th * cos_dt + self._sin_th * sin_dt
        sin_th_src = self._sin_th * cos_dt - self._cos_th * sin_dt
        x_src = R_src * cos_th_src
        y_src = R_src * sin_th_src
        z_src = self._z - signed_dt * v_z

        coords = np.stack(
            [
                (x_src + self.r_max) / self.phys_per_voxel,
                (y_src + self.r_max) / self.phys_per_voxel,
                (z_src + self.r_max) / self.phys_per_voxel,
            ]
        )

        pool = self._get_pool()
        if pool is None:
            return map_coordinates(vol, coords, order=1, mode="nearest").astype(
                vol.dtype, copy=False
            )

        # Partition the (n,n,n) output along z; each chunk gets its own
        # contiguous slice of coords and writes into a pre-allocated
        # output. Chunks are picked to be roughly equal-size to keep the
        # threads balanced.
        z_chunks = np.array_split(np.arange(self.n), self._n_workers)
        out = np.empty(coords[0].shape, dtype=vol.dtype)

        def _do_chunk(z_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            sub = coords[:, :, :, z_idx]
            return z_idx, map_coordinates(vol, sub, order=1, mode="nearest").astype(
                vol.dtype, copy=False
            )

        for z_idx, sub_out in pool.map(_do_chunk, z_chunks):
            out[:, :, z_idx] = sub_out
        return out


def _warp_interp_volumes(
    a: np.ndarray,
    b: np.ndarray,
    va: np.ndarray,
    vb: np.ndarray,
    alpha: float,
    dt: float,
    *,
    helper: WarpHelper,
) -> np.ndarray:
    """Two-sided semi-Lagrangian interpolation between volumes ``a`` (at
    relative time 0) and ``b`` (at relative time ``dt``) using the
    velocity fields at each endpoint, in linear (mass-density) space.

    At ``alpha = 0`` both warps collapse to zero displacement and the
    result is exactly ``a``; at ``alpha = 1``, exactly ``b``. In between,
    bright features advect along the (frozen-per-side) velocity field, so
    a clump at ``x_a`` in dump i and at ``x_a + dt·v`` in dump i+1 traces
    a continuous trajectory through the intermediate frames instead of
    being smeared across two locations. See :class:`WarpHelper`.

    Both inputs are linear-space ρ. The blend is therefore an
    arithmetic mass-weighted average — no log/exp round-trip per frame,
    no geometric-mean brightness dip.

    If ``helper.warp_weight`` is set, the warp result is convex-combined
    with the plain linear blend using that mask: full warp far from the
    BH, full linear inside the horizon, smoothstep transition through the
    plunging region. This avoids the horizon-edge per-segment flicker
    where a single 5 M Euler step in the noisy MAD inner flow can sample
    sources on the wrong side of the BH or in essentially-empty bands.
    """
    if alpha <= 0.0:
        return a
    if alpha >= 1.0:
        return b

    a_fwd = helper.advect(a, va, alpha * dt)
    b_bwd = helper.advect(b, vb, -(1.0 - alpha) * dt)

    blended_warp = (1.0 - alpha) * a_fwd + alpha * b_bwd
    weight = helper.warp_weight  # 0 inside r_horizon, 1 outside r_safe, smooth between
    if weight is None:
        return blended_warp.astype(a.dtype, copy=False)
    blended_lin = (1.0 - alpha) * a + alpha * b
    return (weight * blended_warp + (1.0 - weight) * blended_lin).astype(
        a.dtype, copy=False
    )


def _interp_volumes(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """Plain linear blend between two resampled volumes (in linear,
    mass-density space). Used for the no-warp fast path and as the
    near-horizon fallback inside :func:`_warp_interp_volumes`."""
    if alpha <= 0.0:
        return a
    if alpha >= 1.0:
        return b
    return ((1.0 - alpha) * a + alpha * b).astype(a.dtype, copy=False)


@app.command()
def run(
    config: Path = typer.Option(..., exists=True, dir_okay=False, help="Path to TOML config"),
):
    """Run the full pipeline using a single config file:
    optional download -> render frames -> encode mp4.
    """
    from .animate import encode_mp4_from_frames

    cfg: RunConfig = load_run_config(config)

    model = ModelSpec(flux=cfg.model.flux, spin=cfg.model.spin)
    dumps_dir = cfg.download.dest_dir

    seq = cfg.sequence

    if cfg.download.enabled:
        dumps_dir.mkdir(parents=True, exist_ok=True)
        remotes = list_remote_files(model)
        if not remotes:
            raise typer.BadParameter(
                f"Server returned no dumps for {model.flux} {model.spin}"
            )

        local_pairs = list_dumps_with_times(dumps_dir)
        if not local_pairs:
            # Bootstrap: download the earliest remote dump so we can read its
            # time and infer the (idx -> t) relation for this archive.
            first = min(remotes, key=lambda rf: parse_dump_index(rf.name))
            console.print(f"Bootstrapping idx<->time anchor with {first.name}...")
            download_files(
                [first],
                dumps_dir,
                max_workers=cfg.download.workers,
                overwrite=False,
            )
            local_pairs = list_dumps_with_times(dumps_dir)

        anchor = infer_idx_time_anchor(local_pairs)
        assert anchor is not None  # bootstrap above guarantees this

        # Determine the time window. Default start = earliest available time
        # (across the full archive, not just locally).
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

        if plan.to_download:
            console.print(
                f"Downloading [bold]{len(plan.to_download)}[/bold] dumps for window "
                f"[{plan.window_start_M:.1f}, {plan.window_end_M:.1f}] M "
                f"at Δt = {plan.effective_cadence_M:.2f} M "
                f"({len(plan.picked_indices)} total picked, "
                f"{len(plan.picked_indices) - len(plan.to_download)} already local)..."
            )
            write_manifest(dumps_dir, model, plan.to_download)
            download_files(
                plan.to_download,
                dumps_dir,
                max_workers=cfg.download.workers,
                overwrite=cfg.download.overwrite,
            )
            console.print(f"[green]Downloaded[/green] into {dumps_dir}")
        else:
            console.print(
                f"All {len(plan.picked_indices)} dumps already present "
                f"for window [{plan.window_start_M:.1f}, {plan.window_end_M:.1f}] M "
                f"at Δt = {plan.effective_cadence_M:.2f} M."
            )

    all_with_times = list_dumps_with_times(dumps_dir)
    if not all_with_times:
        raise typer.BadParameter(f"No torus.out0.*.h5 files found in {dumps_dir}")

    avail_t_min = all_with_times[0][1]
    avail_t_max = all_with_times[-1][1]

    start_M = seq.start_M if seq.start_M is not None else avail_t_min
    end_M = start_M + seq.duration_M

    # Tolerance handles the small (~1e-4 M) noise in iharm3d dump times, so the
    # endpoints picked by the planner aren't accidentally excluded here.
    win_tol = 1e-2
    in_window = [
        (p, t) for (p, t) in all_with_times if start_M - win_tol <= t <= end_M + win_tol
    ]
    if len(in_window) < 1:
        raise typer.BadParameter(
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

    n_in_window = len(in_window)
    requested_dumps = seq.dumps
    if requested_dumps == 1 or n_in_window == 1:
        picked_idxs = [0]
    else:
        idxs = np.linspace(0, n_in_window - 1, num=min(requested_dumps, n_in_window))
        picked_idxs = list(dict.fromkeys(int(round(x)) for x in idxs))
    picked_pairs = [in_window[i] for i in picked_idxs]
    picked_paths = [p for (p, _t) in picked_pairs]
    n_src = len(picked_paths)
    if n_src < requested_dumps:
        console.print(
            f"[yellow]Note:[/yellow] requested {requested_dumps} dumps but only "
            f"{n_src} unique dumps in window; proceeding with {n_src}."
        )

    n_frames = max(1, (n_src - 1) * seq.frames_per_dump)

    grid = CartGridSpec(n=cfg.resample.n, r_max=cfg.resample.r_max, block=cfg.resample.block)
    cache_dir = cfg.resample.cache_dir
    cfg.sequence.frames_dir.mkdir(parents=True, exist_ok=True)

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

    disk_preset = TransferPreset(cmap=cfg.disk.cmap, opacity=list(cfg.disk.opacity), clim=cfg.disk.clim)
    jet_preset: TransferPreset | None = None
    if cfg.jet is not None:
        jet_preset = TransferPreset(cmap=cfg.jet.cmap, opacity=list(cfg.jet.opacity), clim=cfg.jet.clim)

    times_arr = np.asarray([t for (_p, t) in picked_pairs], dtype=np.float64)
    t_start = float(times_arr[0])
    t_end = float(times_arr[-1])
    span_M = t_end - t_start
    wall_seconds = n_frames / max(1, seq.fps)
    sim_per_wall = span_M / wall_seconds if wall_seconds > 0 else 0.0
    dt_per_frame = span_M / max(1, n_frames - 1) if n_frames > 1 else 0.0

    if n_src > 1:
        dts = np.diff(times_arr)
        console.print(
            f"Window: [{t_start:.1f}, {t_end:.1f}] M (span {span_M:.1f} M). "
            f"Source dumps: {n_src} (Δt min/median/max = "
            f"{dts.min():.2f}/{float(np.median(dts)):.2f}/{dts.max():.2f} M)."
        )
    else:
        console.print(f"Window: t = {t_start:.1f} M (single dump, no interpolation).")
    console.print(
        f"Output: {n_frames} frames @ {seq.fps} fps → {wall_seconds:.2f} s of video, "
        f"{dt_per_frame:.3f} M/frame ({sim_per_wall:.1f} M per wall-second)."
    )

    progress_columns = (
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("[progress.percentage]{task.percentage:>5.1f}%"),
        TimeElapsedColumn(),
        TextColumn("•"),
        TimeRemainingColumn(),
    )

    use_warp = cfg.interp.method == "warp" and n_src > 1
    if cfg.interp.method == "warp" and n_src <= 1:
        console.print(
            "[yellow]Note:[/yellow] interp.method = 'warp' has no effect with "
            "a single source dump; falling back to no interpolation."
        )
    if use_warp:
        bytes_per_dump = grid.n ** 3 * 4 * (1 + (3 if cfg.jet is not None else 0))
        bytes_vel = grid.n ** 3 * 4 * 3
        total_gb = (bytes_per_dump + bytes_vel) * n_src / (1024 ** 3)
        console.print(
            f"Interp: [bold]warp[/bold] (semi-Lagrangian, v_max = "
            f"{cfg.interp.v_max_c:.2f} c). "
            f"Storing velocity volumes: ~{total_gb:.1f} GB peak."
        )
    else:
        console.print(f"Interp: [bold]linear[/bold] (voxel arithmetic blend).")

    if cache_dir is not None:
        model_key = _model_cache_key(cfg.model)
        console.print(
            f"Resample cache: [bold]{cache_dir}/{model_key}[/bold] "
            f"(delete the model subdir to force recompute for this model only, "
            f"or {cache_dir} for all)."
        )
    n_workers = max(1, int(cfg.perf.workers))
    if n_workers > 1:
        console.print(
            f"Resample workers: [bold]{n_workers}[/bold] "
            "(SciPy interp + NumPy ops release the GIL)."
        )

    def _resample_one_dump(
        p: Path,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, int, int]:
        """Worker for the across-dumps thread pool. Reads the dump,
        resamples the active channels (disk, optionally jet, optionally
        velocity for warp), and returns them along with cache stats so
        the caller can aggregate hits/misses without sharing mutable
        state."""
        d = open_dump(p)
        hits = 0
        total = 0
        rho, hit = _resample_channel(
            d, cfg.disk, grid, cache_dir=cache_dir, model=cfg.model
        )
        hits += int(hit)
        total += 1
        jet_v: np.ndarray | None = None
        if cfg.jet is not None:
            jet_v, hit = _resample_channel(
                d, cfg.jet, grid, cache_dir=cache_dir, model=cfg.model
            )
            hits += int(hit)
            total += 1
        vel_v: np.ndarray | None = None
        if use_warp:
            vel_v, hit = _resample_velocity(
                d, grid, cfg.interp.v_max_c, cache_dir=cache_dir, model=cfg.model
            )
            hits += int(hit)
            total += 1
        return rho, jet_v, vel_v, hits, total

    disk_vols: list[np.ndarray] = []
    jet_vols: list[np.ndarray] = []
    vel_vols: list[np.ndarray] = []  # populated only when use_warp
    cache_hits = 0
    cache_total = 0
    with Progress(*progress_columns, console=console, transient=False) as progress:
        task = progress.add_task("Resampling source dumps", total=n_src)
        if n_workers > 1 and len(picked_paths) > 1:
            # ThreadPoolExecutor.map preserves submission order, so the
            # output lists end up indexed the same way picked_paths is.
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                for rho, jet_v, vel_v, hits, total in ex.map(
                    _resample_one_dump, picked_paths
                ):
                    disk_vols.append(rho)
                    if jet_v is not None:
                        jet_vols.append(jet_v)
                    if vel_v is not None:
                        vel_vols.append(vel_v)
                    cache_hits += hits
                    cache_total += total
                    progress.advance(task)
        else:
            for p in picked_paths:
                rho, jet_v, vel_v, hits, total = _resample_one_dump(p)
                disk_vols.append(rho)
                if jet_v is not None:
                    jet_vols.append(jet_v)
                if vel_v is not None:
                    vel_vols.append(vel_v)
                cache_hits += hits
                cache_total += total
                progress.advance(task)
    if cache_dir is not None and cache_total > 0:
        console.print(
            f"  Cache: {cache_hits}/{cache_total} volumes loaded from disk "
            f"({cache_total - cache_hits} freshly computed)."
        )

    warp_helper: WarpHelper | None
    if use_warp:
        spin_val = parse_spin_string(cfg.model.spin)
        r_horizon = _kerr_horizon_radius(spin_val)
        # Default safe radius = horizon + 1 r_g. Conservative for high spin
        # (a=+0.94 -> 2.34); users with Schwarzschild or low-prograde flows
        # may want to push this out to ~ISCO + buffer. A value <= r_horizon
        # disables the mask entirely (raw warp everywhere).
        if cfg.interp.linear_blend_below_rg is None:
            r_safe = r_horizon + 1.0
        else:
            r_safe = float(cfg.interp.linear_blend_below_rg)
        if r_safe > r_horizon:
            warp_helper = WarpHelper(
                grid.n,
                grid.r_max,
                r_horizon=r_horizon,
                linear_below_rg=r_safe,
                n_workers=cfg.perf.workers,
            )
            console.print(
                f"  Horizon mask: linear blend for r < {r_horizon:.2f} r_g "
                f"(event horizon), smooth taper to full warp by {r_safe:.2f} r_g."
            )
        else:
            warp_helper = WarpHelper(
                grid.n, grid.r_max, n_workers=cfg.perf.workers
            )
            console.print(
                f"  Horizon mask: [yellow]disabled[/yellow] "
                f"(linear_blend_below_rg = {r_safe:.2f} <= r_horizon = {r_horizon:.2f})."
            )
    else:
        warp_helper = None

    def frame_position(k: int) -> tuple[int, int, float]:
        """Map output frame index k -> (i, j, alpha) such that the frame
        corresponds to simulation time linearly spaced in [t_start, t_end],
        interpolated between source dumps i and j with weight alpha."""
        if n_frames == 1 or n_src == 1 or t_end <= t_start:
            return 0, 0, 0.0
        if k >= n_frames - 1:
            return n_src - 1, n_src - 1, 0.0
        target_t = t_start + (t_end - t_start) * k / (n_frames - 1)
        # Find i such that times[i] <= target_t < times[i+1].
        i = int(np.searchsorted(times_arr, target_t, side="right") - 1)
        i = max(0, min(i, n_src - 2))
        span = float(times_arr[i + 1] - times_arr[i])
        alpha = 0.0 if span <= 0.0 else (target_t - float(times_arr[i])) / span
        alpha = float(min(1.0, max(0.0, alpha)))
        return i, i + 1, alpha

    channel_specs: list[tuple[str, TransferPreset]] = [("disk", disk_preset)]
    if jet_preset is not None:
        channel_specs.append(("jet", jet_preset))

    try:
        with Progress(*progress_columns, console=console, transient=False) as progress:
            task = progress.add_task("Rendering frames", total=n_frames)
            with silence_native_stderr(), FrameRenderer(
                channel_specs, grid=grid, render=render_spec
            ) as renderer:
                for k in range(n_frames):
                    i, j, alpha = frame_position(k)
                    seg_dt = (
                        float(times_arr[j] - times_arr[i]) if j != i else 0.0
                    )
                    if use_warp and warp_helper is not None and j != i:
                        disk_lin = _warp_interp_volumes(
                            disk_vols[i], disk_vols[j],
                            vel_vols[i], vel_vols[j],
                            alpha, seg_dt,
                            helper=warp_helper,
                        )
                    else:
                        disk_lin = _interp_volumes(disk_vols[i], disk_vols[j], alpha)
                    disk_vol = _to_render_space(disk_lin, cfg.disk)
                    channels = [Channel(name="disk", volume=disk_vol, preset=disk_preset)]
                    if jet_preset is not None and cfg.jet is not None:
                        if use_warp and warp_helper is not None and j != i:
                            jet_lin = _warp_interp_volumes(
                                jet_vols[i], jet_vols[j],
                                vel_vols[i], vel_vols[j],
                                alpha, seg_dt,
                                helper=warp_helper,
                            )
                        else:
                            jet_lin = _interp_volumes(jet_vols[i], jet_vols[j], alpha)
                        jet_vol = _to_render_space(jet_lin, cfg.jet)
                        channels.append(Channel(name="jet", volume=jet_vol, preset=jet_preset))

                    frame_path = cfg.sequence.frames_dir / f"frame_{k:05d}.png"
                    renderer.render(channels, frame_path)
                    progress.advance(task)
    finally:
        if warp_helper is not None:
            warp_helper.close()

    console.print(f"[green]Wrote[/green] {n_frames} frames to {cfg.sequence.frames_dir}")

    encode_mp4_from_frames(cfg.sequence.frames_dir, cfg.sequence.mp4_path, fps=seq.fps)
    console.print(f"[green]Wrote[/green] {cfg.sequence.mp4_path}")
