from __future__ import annotations

import os

# Silence macOS's "Context leak detected, msgtracer returned -1" warnings
# emitted by Cocoa/Mach when graphics contexts churn. Benign cosmetic
# noise, not a real leak. Must be set before any framework imports it.
os.environ.setdefault("OS_ACTIVITY_MODE", "disable")

from pathlib import Path

import typer
from rich.console import Console

from .config import ModelSpec
from .download import download_files, list_remote_files, pick_evenly_spaced, write_manifest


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
    log10: bool = typer.Option(True, help="Apply log10(field) before rendering"),
):
    """Render one still from one dump (handy for transfer-function tuning)."""
    from .io import open_dump
    from .render import Channel, RenderSpec, render_channels_pyvista, silence_native_stderr
    from .resample import CartGridSpec, resample_spherical_to_cartesian
    from .transfer import TransferPreset

    d = open_dump(dump)
    grid = CartGridSpec(n=n, r_max=r_max)
    vol = resample_spherical_to_cartesian(d, field, grid, log10=log10)
    preset = TransferPreset(
        cmap="inferno",
        opacity=[0.0, 0.0, 0.02, 0.08, 0.18, 0.30, 0.45, 0.55, 0.65, 0.75],
        clim=None,  # auto
    )
    with silence_native_stderr():
        render_channels_pyvista(
            [Channel(name=field, volume=vol, preset=preset)], out, grid=grid, render=RenderSpec()
        )
    console.print(f"[green]Wrote[/green] {out}")


@app.command()
def run(
    config: Path = typer.Option(..., exists=True, dir_okay=False, help="Path to TOML config"),
):
    """Run the full pipeline using a single config file:
    optional download -> resample -> render frames -> encode mp4.
    """
    from .pipeline import run_pipeline
    from .run_config import load_run_config

    cfg = load_run_config(config)
    try:
        run_pipeline(cfg, console=console)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        raise typer.BadParameter(str(e)) from e
