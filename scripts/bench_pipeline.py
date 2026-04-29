"""Profile the per-stage cost of the pipeline against real data.

Drops a few synthetic perf numbers so we can sanity-check the optimizations.
Not a unit test: just runs each stage in isolation, prints timings.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np

from eht_anim.cache import load_or_compute
from eht_anim.cli import (
    WarpHelper,
    _interp_volumes,
    _resample_channel,
    _resample_velocity,
    _to_render_space,
    _warp_interp_volumes,
)
from eht_anim.io import open_dump
from eht_anim.resample import CartGridSpec
from eht_anim.run_config import ChannelConfig

DATA_DIR = Path("data/MAD_a+0.94")
N_DUMPS = 5
GRID_N = 200
GRID_RMAX = 10.0
CACHE_DIR = Path("cache/bench_pipeline")


def _print(name: str, t: float, *, n: int = 1) -> None:
    if n > 1:
        print(f"  {name:<35s}  {t * 1000 / n:7.1f} ms/op  (n={n}, total={t:.2f}s)")
    else:
        print(f"  {name:<35s}  {t:7.3f} s")


def main() -> None:
    paths = sorted(DATA_DIR.glob("torus.out0.*.h5"))[:N_DUMPS]
    if len(paths) < N_DUMPS:
        print(f"Need at least {N_DUMPS} dumps in {DATA_DIR}, only found {len(paths)}.")
        return

    grid = CartGridSpec(n=GRID_N, r_max=GRID_RMAX, block=8)
    disk_cfg = ChannelConfig(
        field="rho", log10=True, invert=False, fill_value=0.0,
        cmap="inferno", clim=(-1.3, 1.0),
        opacity=[0.0, 0.0, 0.02, 0.05, 0.10, 0.16, 0.24, 0.34, 0.45, 0.55],
    )

    print(f"\n=== Benchmark pipeline (grid n={GRID_N}, {N_DUMPS} dumps) ===\n")

    # Wipe cache for cold-start measurement.
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)

    # --- Resample, cold ---
    t0 = time.perf_counter()
    disk_vols = []
    for p in paths:
        d = open_dump(p)
        vol, _ = _resample_channel(d, disk_cfg, grid, cache_dir=CACHE_DIR)
        disk_vols.append(vol)
    cold = time.perf_counter() - t0
    _print(f"Resample disk x{N_DUMPS} (cold)", cold)

    # --- Resample, warm cache ---
    t0 = time.perf_counter()
    for p in paths:
        d = open_dump(p)
        vol, hit = _resample_channel(d, disk_cfg, grid, cache_dir=CACHE_DIR)
        assert hit
    warm = time.perf_counter() - t0
    _print(f"Resample disk x{N_DUMPS} (cached)", warm)
    print(f"  -> cache speedup: {cold/warm:.1f}x")

    # --- Velocity resample (cold) ---
    t0 = time.perf_counter()
    vel_vols = []
    for p in paths:
        d = open_dump(p)
        vol, _ = _resample_velocity(d, grid, 0.95, cache_dir=CACHE_DIR)
        vel_vols.append(vol)
    cold_v = time.perf_counter() - t0
    _print(f"Resample velocity x{N_DUMPS} (cold)", cold_v)

    # --- Threaded resample (cold; new cache dir) ---
    cache_thr = Path("cache/bench_pipeline_thr")
    if cache_thr.exists():
        shutil.rmtree(cache_thr)
    from concurrent.futures import ThreadPoolExecutor

    def _resample_dump(p: Path):
        d = open_dump(p)
        rho, _ = _resample_channel(d, disk_cfg, grid, cache_dir=cache_thr)
        vel, _ = _resample_velocity(d, grid, 0.95, cache_dir=cache_thr)
        return rho, vel

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        out_thr = list(ex.map(_resample_dump, paths))
    par_cold = time.perf_counter() - t0
    _print(f"Resample disk+vel x{N_DUMPS} (4 thr)", par_cold)
    print(f"  -> thread speedup vs serial (disk+vel): "
          f"{(cold + cold_v) / par_cold:.2f}x")

    # --- Per-frame interp (linear) ---
    a, b = disk_vols[0], disk_vols[1]
    n_iter = 20
    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = _interp_volumes(a, b, 0.5)
    _print("Linear blend (linear-space)", time.perf_counter() - t0, n=n_iter)

    out_lin = _interp_volumes(a, b, 0.5)
    out_render = _to_render_space(out_lin, disk_cfg)
    print(f"  blended log10 stats: min={out_render.min():.2f} mean="
          f"{out_render.mean():.2f} max={out_render.max():.2f}")

    # --- Per-frame interp (warp) ---
    helper_serial = WarpHelper(grid.n, grid.r_max, n_workers=1)
    helper_par = WarpHelper(grid.n, grid.r_max, n_workers=4)
    va, vb = vel_vols[0], vel_vols[1]

    # Warmup
    _warp_interp_volumes(a, b, va, vb, 0.5, 5.0, helper=helper_serial)
    _warp_interp_volumes(a, b, va, vb, 0.5, 5.0, helper=helper_par)

    n_iter = 5
    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = _warp_interp_volumes(a, b, va, vb, 0.5, 5.0, helper=helper_serial)
    serial_warp = time.perf_counter() - t0
    _print("Warp blend (1 worker)", serial_warp, n=n_iter)

    t0 = time.perf_counter()
    for _ in range(n_iter):
        _ = _warp_interp_volumes(a, b, va, vb, 0.5, 5.0, helper=helper_par)
    par_warp = time.perf_counter() - t0
    _print("Warp blend (4 workers)", par_warp, n=n_iter)
    print(f"  -> warp thread speedup: {serial_warp/par_warp:.2f}x")

    helper_serial.close()
    helper_par.close()

    # Cleanup bench caches
    for p in (CACHE_DIR, cache_thr):
        if p.exists():
            shutil.rmtree(p)
    print("\nDone.\n")


if __name__ == "__main__":
    main()
