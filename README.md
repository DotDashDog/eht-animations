# EHT Animations

A small pipeline for downloading and visualizing the Illinois v3 GRMHD
simulation library used in the EHT Sgr A\* analysis. Renders 3D volume
animations of black-hole accretion flows from `iharm3d`/`KHARMA` HDF5
dumps via PyVista/VTK, optionally with semi-Lagrangian voxel advection
along the GRMHD velocity field for smooth playback at fine cadence.

**These visualizations are designed for aesthetic qualities, not scientific usefulness. The rendering doesn't represent anything close to what the real-world system would look like. No emission physics is calculated, no lensing effects are incorporated, and this certainly isn't close to what the EHT would see.**

**WARNING: The downloaded dumps take up a LOT of disk space. After messing around with this for a while, I've accumulated ~70 GB of dump data. You've been warned.**

- Data portal: <https://thz.astro.illinois.edu/v3_grmhd.html>
- Library paper (Dhruv et al. 2025, ApJS 277, 16):
  <https://ui.adsabs.harvard.edu/abs/2025ApJS..277...16D/abstract>
- Underlying analysis tools: [`pyharm`](https://github.com/AFD-Illinois/pyharm)

## Install

Recommended toolchain: [`uv`](https://docs.astral.sh/uv/).

```bash
uv venv
uv sync
```

Native deps:

- `ffmpeg` (for `mp4` encoding) — `brew install ffmpeg` on macOS.

## Run a full animation

The main entry point is `eht-anim run --config <toml>`. The TOML drives
every stage: which simulation to fetch, which time window to render,
how many source dumps to interpolate between, the resample grid,
transfer functions per channel, camera, and output paths. See
[`configs/config.example.toml`](configs/config.example.toml) for an
exhaustively-commented template.

```bash
uv run eht-anim run --config configs/config.tune.toml
```

That command will (per config):

1. Fetch any missing dumps from the Illinois server (sequence-driven —
   only the dumps required to cover the requested time window at the
   requested cadence).
2. Resample each dump from native spherical to Cartesian volumes.
   Cached on disk at `cache/resample/`; re-runs are near-instantaneous.
3. Interpolate between source dumps either by linear voxel blending or
   by two-sided semi-Lagrangian advection along the velocity field
   (`interp.method = "warp"`). The warp uses cylindrical coordinates so
   orbital motion follows arcs, not chords. Frames are spaced uniformly
   in simulation time, `frames_per_dump` per dump interval, with every
   source dump landing exactly on a frame.
4. Render each frame with PyVista/VTK off-screen, sharing one GL context
   across the whole sequence (no macOS context exhaustion).
5. Encode the frames into `mp4` with `ffmpeg`.

## Other commands

```bash
# List the dumps available for a model.
uv run eht-anim list --flux MAD --spin +0.94 --limit 10

# Manual download (the `run` command does this automatically, but useful for
# bootstrapping a different workflow).
uv run eht-anim download \
  --flux MAD --spin +0.94 --count 20 \
  --dest data/MAD_a+0.94

# Render a single still frame from one dump (good for transfer-function tuning).
uv run eht-anim render-single \
  --dump data/MAD_a+0.94/torus.out0.05000.h5 \
  --field rho --out out/frame.png
```

## Performance knobs

- `[resample].cache_dir` — on-disk cache of resampled volumes keyed on
  dump file name/mtime/size + grid spec + model. Delete the directory to
  force recompute. Set to `""` (or omit the key) to disable. With the
  cache on, only the two source dumps bracketing the current frame are
  held in RAM; without it every source dump stays resident.
- `[perf].workers` — thread pool size for across-dump resampling and for
  the warp sampler. Defaults to `min(8, os.cpu_count())`. Drop to `1`
  for fully-serial execution. Independently of this, frame k+1 is
  interpolated on a worker thread while frame k renders.
- `[interp].method = "linear"` is fastest; `"warp"` is required for
  smooth playback when zooming inside ~5 r_g where the dump cadence
  undersamples the dynamical timescale. The warp adds a (3, n, n, n)
  velocity volume per source dump.
- `[interp].order = 3` switches the warp from trilinear to cubic
  B-spline sampling. Trilinear sampling slightly blurs every in-between
  frame while the frames on a dump stay sharp, which at high
  `frames_per_dump` reads as a brightness pulse at the dump cadence.
  Cubic sampling removes it for ~6x the per-frame sampling time.

## Repository layout

```
src/eht_anim/      # package code
  cli.py           #   typer commands (thin)
  pipeline.py      #   the run: dump selection, cached resampling, frame loop
  resample.py      #   native FMKS grid -> Cartesian box
  warp.py          #   time interpolation (linear blend, semi-Lagrangian warp)
  render.py        #   PyVista/VTK off-screen volume rendering
  download.py      #   Illinois portal listing, planning, fetching
configs/           # commented TOML templates and tuning configs
notebooks/         # exploratory Jupyter notebooks (early prototyping; stale)
scripts/           # standalone tools (perf benchmarks, etc.)
```

`data/`, `cache/`, and `out/` are gitignored; they hold the (large) raw
dumps, intermediate resampled volumes, and rendered media respectively.
