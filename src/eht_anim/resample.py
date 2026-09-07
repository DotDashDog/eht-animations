"""Resample fields from the dump's native spherical grid to a Cartesian box.

The dump grid is logically rectangular in the native coordinates
``(x1, x2, x3)`` but, because the Illinois library uses FMKS coordinates,
the physical polar angle of a cell depends on *both* ``x1`` and ``x2``
(see :func:`eht_anim.io.get_grid_axes`). We therefore never build a 1D θ
axis. Instead, every Cartesian voxel is mapped to a fractional index
``(i, j, k)`` into the native grid:

- ``i`` from ``r`` via piecewise-linear lookup on the radial shells,
- ``j`` from ``(i, θ)`` via a per-shell lookup table ``J[i, θ]`` that is
  itself bilinearly interpolated, so the θ index varies smoothly with
  radius,
- ``k`` from ``φ`` on a φ axis padded with one wrap-around sample per
  side so the seam at φ = 0 / 2π is seamless.

Given those indices, sampling any field is one trilinear
``scipy.ndimage.map_coordinates`` call. The index array depends only on
the grid axes and the :class:`CartGridSpec`, both identical for every
dump of a model, so it is computed once and cached in memory.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from .io import Dump, get_field, get_grid_axes


@dataclass(frozen=True)
class CartGridSpec:
    n: int = 256
    r_max: float = 50.0  # in r_g units (code units)
    block: int = 8  # x-slab thickness when building sample coordinates (memory control)


def _cartesian_lin(spec: CartGridSpec) -> np.ndarray:
    return np.linspace(-spec.r_max, spec.r_max, spec.n, dtype=np.float32)


# Number of uniform θ samples in the per-shell index lookup table. The
# index-vs-θ relation is smooth and the coarsest cells are a few degrees
# wide, so 4096 samples over [0, π] (≈0.04° spacing) is far finer than the
# data can resolve.
_THETA_TABLE_SIZE = 4096

# Fractional index used for "outside the grid": anything < -1 is beyond
# the reach of trilinear interpolation, so map_coordinates(mode="constant")
# returns cval there without blending against the edge cell.
_OUTSIDE = -2.0


def _theta_index_table(th2d: np.ndarray, *, clamp: bool) -> np.ndarray:
    """Build ``J[i, m]`` = fractional θ-index in shell ``i`` of the uniform
    angle ``θ_m = m π / (M-1)``. Shape ``(n1, M)``, float32.

    With ``clamp`` the index saturates at the first/last cell, so points
    inside the polar wedge inherit the nearest valid cell; otherwise they
    map to ``_OUTSIDE`` and pick up the fill value.
    """
    n1, n2 = th2d.shape
    th_tab = np.linspace(0.0, np.pi, _THETA_TABLE_SIZE)
    j_axis = np.arange(n2, dtype=np.float64)
    edge = {} if clamp else {"left": _OUTSIDE, "right": _OUTSIDE}
    J = np.empty((n1, _THETA_TABLE_SIZE), dtype=np.float32)
    for i in range(n1):
        J[i] = np.interp(th_tab, th2d[i], j_axis, **edge)
    return J


def native_index_coords(
    r1: np.ndarray,
    th2d: np.ndarray,
    ph1: np.ndarray,
    spec: CartGridSpec,
    *,
    clamp_theta_to_grid: bool = True,
) -> np.ndarray:
    """Fractional native-grid indices for every voxel of the Cartesian box.

    Returns float32 ``(3, n, n, n)`` holding ``(i, j, k)`` for the voxel
    at ``(x_i, y_j, z_k)``; ``k`` indexes the φ axis *padded* by one
    wrap-around sample on each side (see :func:`_pad_phi`). Voxels with
    ``r`` outside ``[r1[0], r1[-1]]`` get ``i = _OUTSIDE``.

    Uses the flat-space mapping ``r = |x|``, ``θ = acos(z/r)``,
    ``φ = atan2(y, x)``. Good enough for visualization.
    """
    n1 = r1.shape[0]
    n3 = ph1.shape[0]
    i_axis = np.arange(n1, dtype=np.float64)
    k_axis = np.arange(n3 + 2, dtype=np.float64)
    ph_ext = np.concatenate([[ph1[-1] - 2.0 * np.pi], ph1, [ph1[0] + 2.0 * np.pi]])
    J = _theta_index_table(th2d, clamp=clamp_theta_to_grid)
    th_scale = (_THETA_TABLE_SIZE - 1) / np.pi

    lin = _cartesian_lin(spec).astype(np.float64)
    Y, Z = np.meshgrid(lin, lin, indexing="ij")  # (n, n)
    y = Y[None, :, :]
    z = Z[None, :, :]

    coords = np.empty((3, spec.n, spec.n, spec.n), dtype=np.float32)
    block = max(1, int(spec.block))
    for i0 in range(0, spec.n, block):
        i1 = min(spec.n, i0 + block)
        X = lin[i0:i1][:, None, None]  # (bx, 1, 1)

        rr = np.sqrt(X * X + y * y + z * z)
        th = np.arccos(np.clip(z / np.where(rr == 0, 1.0, rr), -1.0, 1.0))
        ph = np.arctan2(y, X)
        ph = np.where(ph < 0, ph + 2.0 * np.pi, ph)

        fi = np.interp(rr, r1, i_axis, left=_OUTSIDE, right=_OUTSIDE)
        # θ index: bilinear lookup in the (shell, angle) table. Use the
        # clipped shell index so out-of-range r still yields a finite j;
        # such voxels are discarded via fi = _OUTSIDE anyway.
        fj = map_coordinates(
            J, [np.clip(fi, 0.0, n1 - 1.0), th * th_scale], order=1, mode="nearest"
        )
        fk = np.interp(ph, ph_ext, k_axis)

        coords[0, i0:i1] = fi
        coords[1, i0:i1] = fj
        coords[2, i0:i1] = fk
    return coords


# One-entry cache of the index array. Every dump of a model shares the
# same grid, so a full run reuses a single (3, n, n, n) array across all
# dumps, fields and worker threads. The lock keeps concurrent resample
# workers from each building their own copy.
_coords_lock = threading.Lock()
_coords_cache: dict[tuple, np.ndarray] = {}


def _axes_fingerprint(r1: np.ndarray, th2d: np.ndarray, ph1: np.ndarray) -> str:
    h = hashlib.sha1()
    for a in (r1, th2d, ph1):
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()


def sample_coords_for(
    dump: Dump, spec: CartGridSpec, *, clamp_theta_to_grid: bool = True
) -> np.ndarray:
    """Return the (cached) fractional index array for this dump's grid."""
    r1, th2d, ph1 = get_grid_axes(dump)
    key = (spec, bool(clamp_theta_to_grid), _axes_fingerprint(r1, th2d, ph1))
    with _coords_lock:
        coords = _coords_cache.get(key)
        if coords is None:
            coords = native_index_coords(
                r1, th2d, ph1, spec, clamp_theta_to_grid=clamp_theta_to_grid
            )
            _coords_cache.clear()
            _coords_cache[key] = coords
    return coords


def _pad_phi(data: np.ndarray) -> np.ndarray:
    """Append one wrap-around φ sample on each end of the last axis so the
    non-periodic interpolator sees a seamless φ ∈ [0, 2π] domain. Without
    it the gap between the last and first cell centers renders as a thin
    black radial ray on the +x axis."""
    return np.concatenate([data[..., -1:], data, data[..., :1]], axis=-1)


def sample_native_field(
    data: np.ndarray, coords: np.ndarray, *, fill_value: float = 0.0
) -> np.ndarray:
    """Trilinearly sample a native ``(n1, n2, n3)`` field at ``coords``
    (from :func:`native_index_coords`). Returns float32 ``(n, n, n)``."""
    data32 = _pad_phi(np.asarray(data, dtype=np.float32))
    return map_coordinates(data32, coords, order=1, mode="constant", cval=fill_value)


def resample_spherical_to_cartesian(
    dump: Dump,
    field_key: str,
    spec: CartGridSpec,
    *,
    fill_value: float = 0.0,
    log10: bool = False,
    clamp_theta_to_grid: bool = True,
) -> np.ndarray:
    """Resample a scalar field from the native grid to a uniform Cartesian box.

    The simulation grid carves out a small wedge near each pole (a few
    degrees, wider near the horizon), so a naive interpolation paints those
    polar cones with ``fill_value``, producing bright cone-shaped artifacts
    when ``log10=True`` and ``fill_value=0`` (since log10(0)=0 corresponds
    to rho=1, i.e. very bright). Two mitigations:

    - ``log10`` is applied *after* interpolation, so ``fill_value`` is
      interpreted in linear units.
    - ``clamp_theta_to_grid=True`` (default) makes points inside the polar
      wedge inherit the nearest valid simulation cell instead of the fill
      value, so the funnel transitions smoothly to the disk-pole region.

    Voxels inside the grid's inner radius (well inside the horizon) always
    receive ``fill_value``.
    """
    coords = sample_coords_for(dump, spec, clamp_theta_to_grid=clamp_theta_to_grid)
    out = sample_native_field(get_field(dump, field_key), coords, fill_value=fill_value)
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
    frame as the output (e.g. the output of
    :func:`eht_anim.io.get_cartesian_3velocity`). Each component is
    interpolated independently on the shared index array. No log10 is
    applied — velocity components can be negative.

    Returns shape ``(3, n, n, n)``, dtype float32.
    """
    if components.shape[0] != 3:
        raise ValueError(
            f"Expected (3, n1, n2, n3) input; got shape {components.shape}"
        )
    coords = sample_coords_for(dump, spec, clamp_theta_to_grid=clamp_theta_to_grid)
    return np.stack(
        [sample_native_field(components[c], coords, fill_value=fill_value) for c in range(3)],
        axis=0,
    )


def cache_volume_npz(path: Path, vol: np.ndarray, spec: CartGridSpec) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, volume=vol.astype(np.float16), n=spec.n, r_max=spec.r_max)
    return path
