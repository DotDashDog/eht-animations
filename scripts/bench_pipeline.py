"""Profile the per-stage cost of the pipeline against real data.

Not a unit test: runs each stage in isolation and prints timings so the
optimizations can be sanity-checked. Run from the repository root with
dumps present in ``data/MAD_a+0.94``.
"""

from __future__ import annotations

import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eht_anim.io import open_dump
from eht_anim.pipeline import resample_channel, resample_velocity, to_render_space
from eht_anim.resample import CartGridSpec
from eht_anim.run_config import ChannelConfig, ModelConfig
from eht_anim.warp import WarpHelper, linear_blend, warp_blend, warp_blend_many

DATA_DIR = Path("data/MAD_a+0.94")
MODEL = ModelConfig(flux="MAD", spin="+0.94")
N_DUMPS = 5
GRID_N = 200
GRID_RMAX = 10.0
CACHE_DIR = Path("cache/bench_pipeline")


def _print(name: str, t: float, *, n: int = 1) -> None:
    if n > 1:
        print(f"  {name:<40s}  {t * 1000 / n:7.1f} ms/op  (n={n}, total={t:.2f}s)")
    else:
        print(f"  {name:<40s}  {t:7.3f} s")


def main() -> None:
    paths = sorted(DATA_DIR.glob("torus.out0.*.h5"))[:N_DUMPS]
    if len(paths) < N_DUMPS:
        print(f"Need at least {N_DUMPS} dumps in {DATA_DIR}, only found {len(paths)}.")
        return

    grid = CartGridSpec(n=GRID_N, r_max=GRID_RMAX)
    disk_cfg = ChannelConfig(
        field="rho", log10=True, invert=False, fill_value=0.0,
        cmap="inferno", clim=(-1.3, 1.0),
        opacity=[0.0, 0.0, 0.02, 0.05, 0.10, 0.16, 0.24, 0.34, 0.45, 0.55],
    )
    kw = dict(cache_dir=CACHE_DIR, model=MODEL)

    print(f"\n=== Benchmark pipeline (grid n={GRID_N}, {N_DUMPS} dumps) ===\n")

    # Wipe cache for cold-start measurement.
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)

    # --- Resample, cold ---
    t0 = time.perf_counter()
    disk_vols = []
    for p in paths:
        vol, _ = resample_channel(open_dump(p), disk_cfg, grid, **kw)
        disk_vols.append(vol)
    cold = time.perf_counter() - t0
    _print(f"Resample disk x{N_DUMPS} (cold)", cold)

    # --- Resample, warm cache ---
    t0 = time.perf_counter()
    for p in paths:
        _vol, hit = resample_channel(open_dump(p), disk_cfg, grid, **kw)
        assert hit
    warm = time.perf_counter() - t0
    _print(f"Resample disk x{N_DUMPS} (cached)", warm)
    print(f"  -> cache speedup: {cold / warm:.1f}x")

    # --- Velocity resample (cold) ---
    t0 = time.perf_counter()
    vel_vols = []
    for p in paths:
        vol, _ = resample_velocity(open_dump(p), grid, 0.95, **kw)
        vel_vols.append(vol)
    cold_v = time.perf_counter() - t0
    _print(f"Resample velocity x{N_DUMPS} (cold)", cold_v)

    # --- Threaded resample (cold; new cache dir) ---
    cache_thr = Path("cache/bench_pipeline_thr")
    if cache_thr.exists():
        shutil.rmtree(cache_thr)
    kw_thr = dict(cache_dir=cache_thr, model=MODEL)

    def _resample_dump(p: Path):
        d = open_dump(p)
        rho, _ = resample_channel(d, disk_cfg, grid, **kw_thr)
        vel, _ = resample_velocity(d, grid, 0.95, **kw_thr)
        return rho, vel

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_resample_dump, paths))
    par_cold = time.perf_counter() - t0
    _print(f"Resample disk+vel x{N_DUMPS} (4 thr)", par_cold)
    print(f"  -> thread speedup vs serial (disk+vel): {(cold + cold_v) / par_cold:.2f}x")

    # --- Per-frame interp (linear) ---
    a, b = disk_vols[0], disk_vols[1]
    n_iter = 20
    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = linear_blend(a, b, 0.5)
    _print("Linear blend (linear-space)", time.perf_counter() - t0, n=n_iter)

    out_render = to_render_space(linear_blend(a, b, 0.5), disk_cfg)
    print(f"  blended log10 stats: min={out_render.min():.2f} mean="
          f"{out_render.mean():.2f} max={out_render.max():.2f}")

    # --- Per-frame interp (warp) ---
    helper_serial = WarpHelper(grid.n, grid.r_max, r_horizon=1.34, linear_below_rg=2.34, n_workers=1)
    helper_par = WarpHelper(grid.n, grid.r_max, r_horizon=1.34, linear_below_rg=2.34, n_workers=4)
    va, vb = vel_vols[0], vel_vols[1]

    # Warmup
    warp_blend(a, b, va, vb, 0.5, 5.0, helper=helper_serial)
    warp_blend(a, b, va, vb, 0.5, 5.0, helper=helper_par)

    n_iter = 5
    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = warp_blend(a, b, va, vb, 0.5, 5.0, helper=helper_serial)
    serial_warp = time.perf_counter() - t0
    _print("Warp blend, 1 channel (1 worker)", serial_warp, n=n_iter)

    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = warp_blend(a, b, va, vb, 0.5, 5.0, helper=helper_par)
    par_warp = time.perf_counter() - t0
    _print("Warp blend, 1 channel (4 workers)", par_warp, n=n_iter)
    print(f"  -> warp thread speedup: {serial_warp / par_warp:.2f}x")

    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = warp_blend_many([(a, b), (a, b)], va, vb, 0.5, 5.0, helper=helper_par)
    two = time.perf_counter() - t0
    _print("Warp blend, 2 channels shared coords", two, n=n_iter)
    print(f"  -> per extra channel: {(two - par_warp) * 1000 / n_iter:.0f} ms")

    # --- Cubic sampling (order 3): prefilter once per dump, then sample ---
    helper_cubic = WarpHelper(
        grid.n, grid.r_max, r_horizon=1.34, linear_below_rg=2.34, n_workers=4, order=3
    )
    t0 = time.perf_counter()
    a_pre, b_pre = helper_cubic.prefilter(a), helper_cubic.prefilter(b)
    _print("Cubic prefilter, 2 volumes (once per dump)", time.perf_counter() - t0)
    warp_blend_many([(a, b)], va, vb, 0.5, 5.0, helper=helper_cubic, pre_pairs=[(a_pre, b_pre)])
    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = warp_blend_many(
            [(a, b)], va, vb, 0.5, 5.0, helper=helper_cubic, pre_pairs=[(a_pre, b_pre)]
        )
    cubic = time.perf_counter() - t0
    _print("Warp blend, 1 channel, cubic (4 workers)", cubic, n=n_iter)
    print(f"  -> cubic vs trilinear: {cubic / par_warp:.2f}x")
    helper_cubic.close()

    helper_serial.close()
    helper_par.close()

    # Cleanup bench caches
    for p in (CACHE_DIR, cache_thr):
        if p.exists():
            shutil.rmtree(p)
    print("\nDone.\n")


if __name__ == "__main__":
    main()
