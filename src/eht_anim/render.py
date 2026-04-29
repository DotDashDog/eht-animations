from __future__ import annotations

import contextlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from .resample import CartGridSpec
from .transfer import TransferPreset, auto_clim

_VTK_WARNINGS_SILENCED = False


@contextlib.contextmanager
def silence_native_stderr() -> Iterator[None]:
    """Redirect file descriptor 2 to /dev/null for the duration of the block.

    Catches output from C/C++ libraries (VTK, Cocoa/Mach, etc.) that write
    directly to fd 2, bypassing Python's ``sys.stderr``. Used to mute the
    macOS "Context leak detected, msgtracer returned -1" messages emitted
    by the windowing/graphics frameworks during off-screen rendering. They
    are cosmetic (no actual leak) and not actionable from user code.

    Python-level tracebacks raised inside the block still print correctly
    because the file descriptor is restored before the interpreter prints
    them.
    """
    sys.stderr.flush()
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


def _silence_vtk_warnings() -> None:
    """Silence VTK's per-frame warnings on first call.

    On macOS, off-screen volume rendering routinely prints
    "vtkOpenGL... does not support the required texture size of 32768"
    because VTK requests a 32k-entry LUT and macOS GL caps at 16384.
    VTK falls back to 16384 cleanly (imperceptible color quantization),
    so we just turn the noise off.
    """
    global _VTK_WARNINGS_SILENCED
    if _VTK_WARNINGS_SILENCED:
        return
    import vtk

    vtk.vtkObject.GlobalWarningDisplayOff()
    _VTK_WARNINGS_SILENCED = True


@dataclass(frozen=True)
class RenderSpec:
    img_size: tuple[int, int] = (1920, 1080)
    background: str = "black"
    azimuth_deg: float = 35.0
    elevation_deg: float = 20.0
    zoom: float = 1.3
    opacity_unit_distance: float | None = 8.0
    shade: bool = True
    ambient: float = 0.5
    diffuse: float = 0.6
    specular: float = 0.1


@dataclass(frozen=True)
class Channel:
    """One scalar field rendered as one PyVista volume."""

    name: str
    volume: np.ndarray
    preset: TransferPreset


def _add_channel(pl, ch: Channel, grid: CartGridSpec, render: RenderSpec) -> None:
    import pyvista as pv

    spacing = (2.0 * grid.r_max) / (grid.n - 1)
    img = pv.ImageData(
        dimensions=ch.volume.shape,
        spacing=(spacing, spacing, spacing),
        origin=(-grid.r_max, -grid.r_max, -grid.r_max),
    )
    img.point_data[ch.name] = ch.volume.ravel(order="F")

    clim = ch.preset.clim if ch.preset.clim is not None else auto_clim(ch.volume)

    pl.add_volume(
        img,
        scalars=ch.name,
        cmap=ch.preset.cmap,
        opacity=ch.preset.opacity,
        clim=clim,
        shade=render.shade,
        opacity_unit_distance=render.opacity_unit_distance,
        ambient=render.ambient,
        diffuse=render.diffuse,
        specular=render.specular,
        show_scalar_bar=False,
    )


def render_channels_pyvista(
    channels: Sequence[Channel],
    out_path: Path,
    *,
    grid: CartGridSpec,
    render: RenderSpec = RenderSpec(),
) -> Path:
    """
    Composite one or more scalar volumes in a single off-screen PyVista scene.

    Each channel has its own colormap, clim, and opacity profile, so different
    physical fields can occupy different regions of the *same* aesthetic palette
    (e.g. disk in the mid-tones, jet in the highlights). Camera and lighting
    are shared across channels.
    """
    import pyvista as pv

    _silence_vtk_warnings()

    if not channels:
        raise ValueError("render_channels_pyvista needs at least one channel")

    shapes = {tuple(ch.volume.shape) for ch in channels}
    if len(shapes) != 1:
        raise ValueError(f"All channel volumes must share a shape; got {shapes!r}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    pl = pv.Plotter(off_screen=True, window_size=render.img_size)
    pl.set_background(render.background)

    for ch in channels:
        _add_channel(pl, ch, grid, render)

    pl.camera_position = "yz"
    pl.camera.azimuth = render.azimuth_deg
    pl.camera.elevation = render.elevation_deg
    pl.camera.zoom(render.zoom)

    pl.show(screenshot=str(out_path), auto_close=True)
    return out_path


def render_volume_pyvista(
    vol: np.ndarray,
    out_path: Path,
    *,
    grid: CartGridSpec,
    preset: TransferPreset,
    render: RenderSpec = RenderSpec(),
    scalar_name: str = "field",
) -> Path:
    """Convenience single-channel wrapper around `render_channels_pyvista`."""
    return render_channels_pyvista(
        [Channel(name=scalar_name, volume=vol, preset=preset)],
        out_path,
        grid=grid,
        render=render,
    )


class FrameRenderer:
    """Reusable off-screen renderer for animation sequences.

    Creates a single VTK GL context and reuses it for every frame, updating
    the volume data in place between screenshots. This avoids the macOS
    GL-context exhaustion that occurs after ~1000 fresh
    ``pv.Plotter(off_screen=True)`` instantiations and which manifests as
    ``ERROR: OpenGL MAX_3D_TEXTURE_SIZE is -1`` followed by blank frames
    toward the end of long sequences.

    The plotter is built lazily on the first call to :meth:`render`, so
    auto-clim presets get to see real data before the volume is added.
    Use as a context manager to guarantee the GL context is released:

        with FrameRenderer(specs, grid=grid, render=render) as fr:
            for ch_set, path in frames:
                fr.render(ch_set, path)
    """

    def __init__(
        self,
        channel_specs: Sequence[tuple[str, TransferPreset]],
        *,
        grid: CartGridSpec,
        render: RenderSpec = RenderSpec(),
    ) -> None:
        if not channel_specs:
            raise ValueError("FrameRenderer needs at least one channel spec")
        self._render = render
        self._grid = grid
        self._channel_specs = list(channel_specs)
        self._channel_names = [name for name, _ in channel_specs]
        self._pl = None
        self._imgs: dict[str, object] = {}
        self._shape: tuple[int, ...] | None = None

    def _build(self, first_frame: Sequence[Channel]) -> None:
        import pyvista as pv

        _silence_vtk_warnings()

        by_name = {ch.name: ch for ch in first_frame}
        missing = [n for n in self._channel_names if n not in by_name]
        if missing:
            raise ValueError(
                f"First frame is missing channels {missing!r}; "
                f"got {[c.name for c in first_frame]!r}"
            )

        shape = tuple(by_name[self._channel_names[0]].volume.shape)
        for name in self._channel_names:
            if tuple(by_name[name].volume.shape) != shape:
                raise ValueError(
                    f"All channel volumes must share a shape; got "
                    f"{ {n: by_name[n].volume.shape for n in self._channel_names} !r}"
                )
        self._shape = shape

        spacing = (2.0 * self._grid.r_max) / (self._grid.n - 1)
        origin = (-self._grid.r_max, -self._grid.r_max, -self._grid.r_max)

        self._pl = pv.Plotter(off_screen=True, window_size=self._render.img_size)
        self._pl.set_background(self._render.background)

        for name, preset in self._channel_specs:
            ch = by_name[name]
            img = pv.ImageData(
                dimensions=shape, spacing=(spacing, spacing, spacing), origin=origin
            )
            # Stash a stable, contiguous float32 buffer in the ImageData. We
            # mutate this same buffer in-place every frame so the volume
            # mapper's array reference stays valid and its GPU upload is
            # invalidated correctly. Reassigning ``point_data[name]`` would
            # swap the underlying vtkArray and the mapper would keep showing
            # the original frame.
            buf = np.ascontiguousarray(ch.volume.ravel(order="F"), dtype=np.float32)
            img.point_data[name] = buf
            self._imgs[name] = img
            clim = preset.clim if preset.clim is not None else auto_clim(ch.volume)
            self._pl.add_volume(
                img,
                scalars=name,
                cmap=preset.cmap,
                opacity=preset.opacity,
                clim=clim,
                shade=self._render.shade,
                opacity_unit_distance=self._render.opacity_unit_distance,
                ambient=self._render.ambient,
                diffuse=self._render.diffuse,
                specular=self._render.specular,
                show_scalar_bar=False,
            )

        self._pl.camera_position = "yz"
        self._pl.camera.azimuth = self._render.azimuth_deg
        self._pl.camera.elevation = self._render.elevation_deg
        self._pl.camera.zoom(self._render.zoom)

    def render(self, channels: Sequence[Channel], out_path: Path) -> Path:
        if self._pl is None:
            self._build(channels)
        else:
            by_name = {ch.name: ch for ch in channels}
            for name in self._channel_names:
                if name not in by_name:
                    raise ValueError(f"Frame missing channel '{name}'")
                vol = by_name[name].volume
                if tuple(vol.shape) != self._shape:
                    raise ValueError(
                        f"Channel '{name}' shape {vol.shape} != expected {self._shape}"
                    )
                img = self._imgs[name]
                arr = img.point_data[name]
                arr[:] = vol.ravel(order="F").astype(np.float32, copy=False)

            # Force a fresh render. ``pl.screenshot()`` alone does not pick up
            # in-place data mutations because nothing in the render-window
            # observation chain marks itself modified — VTK's smart volume
            # mapper short-circuits and re-emits the cached GPU texture. An
            # explicit ``pl.render()`` rebuilds the pipeline state so the new
            # voxel data is uploaded before the screenshot is captured.
            self._pl.render()

        out_path.parent.mkdir(parents=True, exist_ok=True)
        self._pl.screenshot(str(out_path))
        return out_path

    def close(self) -> None:
        if self._pl is not None:
            try:
                self._pl.close()
            finally:
                self._pl = None

    def __enter__(self) -> "FrameRenderer":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
