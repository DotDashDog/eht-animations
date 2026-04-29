from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Dump:
    path: Path
    fd: Any  # pyharm FluidState


def open_dump(path: Path) -> Dump:
    # Import lazily to avoid import cost for commands that don't need it.
    from pyharm.fluid_state import FluidState

    fd = FluidState(str(path))
    return Dump(path=path, fd=fd)


def get_field(d: Dump, key: str) -> np.ndarray:
    # pyharm keys: "rho", "u", "bsq", "sigma", "beta", ...
    arr = d.fd[key]
    return np.asarray(arr)


def get_dump_time(d: Dump) -> float:
    """Return the simulation time (in M) of this dump."""
    return float(d.fd["t"])


def read_dump_time(path: Path) -> float:
    """Read just the simulation time (in M) from an iharm3d dump file.

    Uses h5py directly — much faster than constructing a full pyharm
    FluidState when all we want is the timestamp for indexing.
    """
    import h5py

    with h5py.File(path, "r") as f:
        return float(f["t"][()])


def list_dumps_with_times(dumps_dir: Path) -> list[tuple[Path, float]]:
    """Return all `torus.out0.*.h5` dumps in ``dumps_dir`` paired with their
    simulation time (in M), sorted by time.

    Times are read from each file via h5py (cheap) on every call; pyharm is
    not invoked here.
    """
    paths = sorted(dumps_dir.glob("torus.out0.*.h5"))
    out = [(p, read_dump_time(p)) for p in paths]
    out.sort(key=lambda pt: pt[1])
    return out


def get_cartesian_3velocity(d: Dump, *, v_max_c: float = 0.95) -> np.ndarray:
    """Return the Cartesian 3-velocity field ``(v_x, v_y, v_z)`` in units
    of ``c``, sampled on the simulation's native ``(n1, n2, n3)`` spherical
    grid.

    The renderer treats the Cartesian box as flat space. We convert the
    fluid 4-velocity into that frame by:

    1. Reading ``ucon_base`` from pyharm — the contravariant 4-velocity
       in BL/KS proper spherical coords ``(t, r, θ, φ)``.
    2. Applying the standard contravariant transform
       :math:`v^{i}_{\\mathrm{cart}} = (\\partial x^{i}/\\partial x^{j}_{\\mathrm{sph}})\\, v^{j}_{\\mathrm{sph}}`
       at each cell's actual ``(r, θ, φ)``.

    .. note::
       We deliberately do **not** use pyharm's ``ucon_cart``. Despite the
       name, that field is computed against a φ-symmetric cached Jacobian
       and yields components in a *local* cylindrical frame
       (radial / tangential / polar), not in the global Cartesian basis.
       Treating it as global Cartesian gave a velocity field whose
       x-component was negative everywhere, which made the warp
       interpolation drift features the wrong way.

    The magnitude is capped at ``v_max_c`` to keep warp displacements
    finite in the polar funnel where the raw ucon can produce ≳0.99 c.
    The cap only matters where ρ is essentially zero anyway.

    Returns shape ``(3, n1, n2, n3)``, dtype float32.
    """
    ucon_base = np.asarray(d.fd["ucon_base"])  # (4, n1, n2, n3) in (t, r, θ, φ)
    g = d.fd.grid
    # r/th/phi may be cached as 2D (φ-symmetric) or full 3D. Broadcast to 3D.
    target_shape = ucon_base.shape[1:]
    r = np.broadcast_to(np.asarray(g["r"]), target_shape)
    th = np.broadcast_to(np.asarray(g["th"]), target_shape)
    ph = np.broadcast_to(np.asarray(g["phi"]), target_shape)

    sin_t = np.sin(th).astype(np.float32, copy=False)
    cos_t = np.cos(th).astype(np.float32, copy=False)
    sin_p = np.sin(ph).astype(np.float32, copy=False)
    cos_p = np.cos(ph).astype(np.float32, copy=False)
    r32 = r.astype(np.float32, copy=False)

    ut = ucon_base[0].astype(np.float32, copy=False)
    ur = ucon_base[1].astype(np.float32, copy=False)
    uth = ucon_base[2].astype(np.float32, copy=False)
    uph = ucon_base[3].astype(np.float32, copy=False)

    # Contravariant transform from (r, θ, φ) to (x, y, z):
    #   x = r sin θ cos φ,  y = r sin θ sin φ,  z = r cos θ
    ux = sin_t * cos_p * ur + r32 * cos_t * cos_p * uth - r32 * sin_t * sin_p * uph
    uy = sin_t * sin_p * ur + r32 * cos_t * sin_p * uth + r32 * sin_t * cos_p * uph
    uz = cos_t * ur - r32 * sin_t * uth

    inv_ut = np.where(ut > 0, np.float32(1.0) / np.maximum(ut, np.float32(1e-30)), np.float32(0.0))
    vx = ux * inv_ut
    vy = uy * inv_ut
    vz = uz * inv_ut

    vmag = np.sqrt(vx * vx + vy * vy + vz * vz)
    scale = np.where(
        vmag > v_max_c, np.float32(v_max_c) / np.maximum(vmag, np.float32(1e-30)), np.float32(1.0)
    ).astype(np.float32, copy=False)
    return np.stack([vx * scale, vy * scale, vz * scale], axis=0)


def get_spherical_axes(d: Dump) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return 1D arrays (r, theta, phi) suitable for scipy RegularGridInterpolator.

    pyharm typically provides r/th/phi as 3D arrays on the grid; we reduce to 1D
    by slicing along the appropriate axes.
    """
    g = d.fd.grid
    r3 = np.asarray(g["r"])
    th3 = np.asarray(g["th"])
    ph3 = np.asarray(g["phi"])

    # Common convention: r varies along axis 0, th along axis 1, phi along axis 2.
    # Some grids store singleton dims (e.g. r: (Nr, Nth, 1)), so we slice robustly.
    r1 = r3[:, 0, 0]
    th1 = th3[0, :, 0]
    ph1 = ph3[0, 0, :]
    return r1, th1, ph1

