from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .io import Dump, get_field, get_spherical_axes


@dataclass(frozen=True)
class CartGridSpec:
    n: int = 256
    r_max: float = 50.0  # in r_g units (code units)
    block: int = 8  # x-slab thickness when resampling (memory control)


def _cartesian_lin(spec: CartGridSpec) -> np.ndarray:
    return np.linspace(-spec.r_max, spec.r_max, spec.n, dtype=np.float32)


def _wrap_phi_axis(
    ph1: np.ndarray, data: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pad the phi axis with one wrap-around sample on each end so a
    non-periodic interpolator like ``RegularGridInterpolator`` sees a
    seamless φ ∈ [0, 2π] domain.

    The simulation grid stores phi at cell centers (e.g. ``[Δφ/2, 3Δφ/2,
    …, 2π - Δφ/2]``), so a Cartesian voxel whose ``atan2(y, x)`` lands in
    the gaps ``[0, ph[0]]`` or ``[ph[-1], 2π]`` would otherwise fall out
    of bounds and inherit ``fill_value``. With log10=True and a near-zero
    fill, that gap renders as a thin black radial ray on the +x axis —
    visible whenever the camera looks down the spin axis.

    The padded grid is ``[ph[-1] - 2π, ph[0], …, ph[-1], ph[0] + 2π]``
    with the corresponding data slabs prepended/appended.
    """
    ph_ext = np.concatenate(
        [
            np.array([ph1[-1] - 2.0 * np.pi]),
            ph1,
            np.array([ph1[0] + 2.0 * np.pi]),
        ]
    )
    data_ext = np.concatenate([data[..., -1:], data, data[..., :1]], axis=-1)
    return ph_ext, data_ext


def resample_spherical_to_cartesian(
    dump: Dump,
    field_key: str,
    spec: CartGridSpec,
    *,
    fill_value: float = 0.0,
    log10: bool = False,
    clamp_theta_to_grid: bool = True,
) -> np.ndarray:
    """
    Resample a scalar field defined on (r, th, phi) to a uniform Cartesian grid.

    Assumptions:
    - The dump provides separable 1D axes r(th,phi) usable for RegularGridInterpolator.
    - This uses a flat-space mapping r=sqrt(x^2+y^2+z^2), theta=acos(z/r), phi=atan2(y,x).
      (Good enough for visualizations; we can refine to Kerr-Schild later if needed.)

    The simulation grid carves out a small wedge near each pole (typically ~5°),
    so a naive interpolation paints those polar cones with `fill_value`, producing
    bright cone-shaped artifacts when ``log10=True`` and ``fill_value=0`` (since
    log10(0)=0 corresponds to rho=1, i.e. very bright). Two mitigations:

    - ``log10`` is applied *after* interpolation, so ``fill_value`` is interpreted
      in linear units. For density-like fields, pass e.g. ``fill_value=1e-8``
      (a true density floor) and the polar carve-out becomes faint, as
      physically appropriate for a jet funnel.
    - ``clamp_theta_to_grid=True`` clamps sampled theta to ``[th_min, th_max]``
      so points inside the polar wedge inherit the *nearest valid* simulation
      cell instead of the fill value. This is the better default for visuals
      because the funnel transitions smoothly to the disk-pole region.
    """
    r1, th1, ph1 = get_spherical_axes(dump)
    data = get_field(dump, field_key).astype(np.float32, copy=False)
    ph_ext, data_ext = _wrap_phi_axis(ph1, data)

    interp = RegularGridInterpolator(
        (r1.astype(np.float64), th1.astype(np.float64), ph_ext.astype(np.float64)),
        data_ext.astype(np.float32, copy=False),
        bounds_error=False,
        fill_value=fill_value,
    )

    th_min = float(th1.min())
    th_max = float(th1.max())

    lin = _cartesian_lin(spec)
    out = np.empty((spec.n, spec.n, spec.n), dtype=np.float32)

    # Chunk along x to avoid allocating (n^3) sample points at once.
    block = max(1, int(spec.block))
    Y, Z = np.meshgrid(lin, lin, indexing="ij")  # (n, n)

    for i0 in range(0, spec.n, block):
        i1 = min(spec.n, i0 + block)
        X = lin[i0:i1].astype(np.float64)[:, None, None]  # (bx,1,1)
        y = Y.astype(np.float64)[None, :, :]  # (1,n,n)
        z = Z.astype(np.float64)[None, :, :]  # (1,n,n)

        rr = np.sqrt(X * X + y * y + z * z)
        with np.errstate(invalid="ignore", divide="ignore"):
            th = np.arccos(np.clip(z / np.where(rr == 0, 1.0, rr), -1.0, 1.0))
        ph = np.arctan2(y, X)
        ph = np.where(ph < 0, ph + 2.0 * np.pi, ph)

        if clamp_theta_to_grid:
            th = np.clip(th, th_min, th_max)

        sample_pts = np.stack([rr, th, ph], axis=-1).reshape(-1, 3)
        slab = interp(sample_pts).astype(np.float32).reshape(i1 - i0, spec.n, spec.n)
        out[i0:i1, :, :] = slab

    if log10:
        out = np.log10(np.maximum(out, 1e-30, dtype=np.float32))

    return out


def resample_vector_spherical_to_cartesian(
    dump: Dump,
    components: np.ndarray,
    spec: CartGridSpec,
    *,
    fill_value: float = 0.0,
    clamp_theta_to_grid: bool = True,
) -> np.ndarray:
    """Resample a vector field with shape ``(3, n1, n2, n3)`` to the same
    Cartesian grid used by :func:`resample_spherical_to_cartesian`.

    The three components are interpreted as living in the same Cartesian
    frame as the output (e.g. ``ucon_cart`` from pyharm). Each component
    is interpolated independently; they share the meshgrid + ray-cast
    setup so the cost is roughly 1.5× a single scalar resample, not 3×.

    No log10 is applied — velocity components can be negative.

    Returns shape ``(3, n, n, n)``, dtype float32.
    """
    if components.shape[0] != 3:
        raise ValueError(
            f"Expected (3, n1, n2, n3) input; got shape {components.shape}"
        )

    r1, th1, ph1 = get_spherical_axes(dump)
    th_min, th_max = float(th1.min()), float(th1.max())
    # Wrap phi for each component so the interpolator is periodic at φ=0/2π.
    ph_ext, _ = _wrap_phi_axis(ph1, components[0])
    components_ext = [_wrap_phi_axis(ph1, components[c])[1] for c in range(3)]

    interps = [
        RegularGridInterpolator(
            (r1.astype(np.float64), th1.astype(np.float64), ph_ext.astype(np.float64)),
            components_ext[c].astype(np.float32, copy=False),
            bounds_error=False,
            fill_value=fill_value,
        )
        for c in range(3)
    ]

    lin = _cartesian_lin(spec)
    out = np.empty((3, spec.n, spec.n, spec.n), dtype=np.float32)
    block = max(1, int(spec.block))
    Y, Z = np.meshgrid(lin, lin, indexing="ij")  # (n, n)

    for i0 in range(0, spec.n, block):
        i1 = min(spec.n, i0 + block)
        X = lin[i0:i1].astype(np.float64)[:, None, None]
        y = Y.astype(np.float64)[None, :, :]
        z = Z.astype(np.float64)[None, :, :]

        rr = np.sqrt(X * X + y * y + z * z)
        with np.errstate(invalid="ignore", divide="ignore"):
            th = np.arccos(np.clip(z / np.where(rr == 0, 1.0, rr), -1.0, 1.0))
        ph = np.arctan2(y, X)
        ph = np.where(ph < 0, ph + 2.0 * np.pi, ph)

        if clamp_theta_to_grid:
            th = np.clip(th, th_min, th_max)

        sample_pts = np.stack([rr, th, ph], axis=-1).reshape(-1, 3)
        for c in range(3):
            slab = interps[c](sample_pts).astype(np.float32).reshape(
                i1 - i0, spec.n, spec.n
            )
            out[c, i0:i1, :, :] = slab

    return out


def cache_volume_npz(path: Path, vol: np.ndarray, spec: CartGridSpec) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, volume=vol.astype(np.float16), n=spec.n, r_max=spec.r_max)
    return path

