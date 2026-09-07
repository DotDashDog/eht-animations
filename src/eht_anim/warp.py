"""Time interpolation between resampled volumes.

Two methods, both operating on linear-space (mass-density-like) volumes:

- :func:`linear_blend`: voxel-by-voxel arithmetic blend. Cheap and stable
  but smears bright moving features when the dump cadence undersamples
  the dynamical timescale: two snapshots' clumps sit at different
  positions, and the blend shows two half-amplitude clumps plus a
  per-segment dimming.

- :func:`warp_blend_many`: two-sided semi-Lagrangian advection along the
  velocity field of each bracketing dump (see :class:`WarpHelper`), so
  bright features follow the fluid through the intermediate frames.
  Costs a ``(3, n, n, n)`` velocity volume per source dump and a few
  volume samples per frame.

Sampling order matters for the look of a sequence. Trilinear sampling
(``order = 1``) is a low-pass filter, and the warp only samples the
in-between frames: the frames that land on a dump are the raw volume.
With several frames per dump that alternates one sharp frame with a run
of slightly blurred ones, a brightness pulse at the dump cadence, and
thin bright filaments visibly "swell" between dumps. Cubic B-spline
sampling (``order = 3``, volumes prefiltered once per dump) has an
essentially flat response at the scales that matter, so every frame
matches the dump sharpness. It costs about 6x the trilinear sampling
time.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

SAMPLE_ORDERS = (1, 3)


def kerr_horizon_radius(spin: float) -> float:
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


def linear_blend(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """Plain linear blend between two volumes. ``alpha <= 0`` returns ``a``
    itself and ``alpha >= 1`` returns ``b`` itself (no copy)."""
    if alpha <= 0.0:
        return a
    if alpha >= 1.0:
        return b
    return ((1.0 - alpha) * a + alpha * b).astype(a.dtype, copy=False)


class WarpHelper:
    """Pre-computed geometry for one-step semi-Lagrangian advection in
    cylindrical (R, θ, z) coordinates around the BH spin axis.

    Why cylindrical and not Cartesian? At small radii the dominant motion
    is orbital, and a Cartesian one-step Euler step approximates an arc
    by a straight chord. With a 5 M dump cadence and r ≲ 3 r_g the
    angular travel is large (≈60°-100° per dump), and the chord falls
    over a r_g away from the actual arc. In cylindrical coordinates the
    orbital component is just an angular shift Δθ = Δt · v_θ / R, which
    is exact whenever ω is constant along the trajectory (true for
    Keplerian flow). Vertical and radial components reduce to plain
    Euler steps, no worse than the Cartesian version.

    Built once per run and shared between channels: the source
    coordinates of a warp depend only on the velocity field and the time
    step, so :meth:`source_coords` is evaluated once per frame side and
    :meth:`sample` is then applied to every channel.

    ``r_horizon`` / ``linear_below_rg`` enable a smooth radial mask:
    voxels at ``r < r_horizon`` are tagged for full linear blending
    (weight 0), voxels at ``r >= linear_below_rg`` for full warp
    (weight 1), with a smoothstep taper in between. The mask side-steps
    the warp inside the plunging region, where MAD turbulence plus huge
    per-step displacements cause horizon-edge flicker. It differs from 1
    only inside a small sphere, so :meth:`apply_horizon_mask` touches
    just the bounding subcube of that sphere.

    ``n_workers`` controls intra-call parallelism in :meth:`sample`. The
    SciPy ``map_coordinates`` C kernel releases the GIL, so threading it
    across x-slabs gives real speedup up to a few cores.

    ``order`` is the spline order of :meth:`sample`: 1 (trilinear) or 3
    (cubic B-spline). Cubic sampling expects volumes that went through
    :meth:`prefilter` once; sampling a raw volume at order 3 would blur
    it instead. See the module docstring for why order 3 exists.
    """

    def __init__(
        self,
        n: int,
        r_max: float,
        *,
        r_horizon: float | None = None,
        linear_below_rg: float | None = None,
        n_workers: int = 1,
        order: int = 1,
    ) -> None:
        self.n = int(n)
        self.r_max = float(r_max)
        self.phys_per_voxel = 2.0 * self.r_max / max(1, self.n - 1)
        self._n_workers = max(1, int(n_workers))
        self._pool: ThreadPoolExecutor | None = None
        if int(order) not in SAMPLE_ORDERS:
            raise ValueError(f"order must be one of {SAMPLE_ORDERS} (got {order})")
        self.order = int(order)

        # Physical voxel-center coordinates, shape (n, n, n) each.
        idx = np.arange(self.n, dtype=np.float32)
        ii, jj, kk = np.meshgrid(idx, idx, idx, indexing="ij")
        x = (ii * self.phys_per_voxel - self.r_max).astype(np.float32)
        y = (jj * self.phys_per_voxel - self.r_max).astype(np.float32)
        self._z = (kk * self.phys_per_voxel - self.r_max).astype(np.float32)
        del ii, jj, kk
        # Cylindrical decomposition of the Eulerian grid (constant; cached).
        # R is floored at half a voxel so on-axis voxels, where θ is
        # ill-defined and v_θ is tiny, simply translate.
        self._R = np.sqrt(x * x + y * y).astype(np.float32)
        self._R_safe = np.maximum(self._R, 0.5 * self.phys_per_voxel)
        self._cos_th = (x / self._R_safe).astype(np.float32)
        self._sin_th = (y / self._R_safe).astype(np.float32)
        del x, y

        # Optional horizon-aware blend mask (float32 (n,n,n)) plus the
        # bounding box of the region where it is < 1.
        self.warp_weight: np.ndarray | None = None
        self._blend_box: tuple[slice, slice, slice] | None = None
        if r_horizon is not None and linear_below_rg is not None:
            r_h = float(r_horizon)
            r_safe = float(linear_below_rg)
            if r_safe >= r_h:
                R3d = np.sqrt(self._R * self._R + self._z * self._z, dtype=np.float32)
                if r_safe > r_h:
                    t = np.clip((R3d - r_h) / (r_safe - r_h), 0.0, 1.0).astype(
                        np.float32, copy=False
                    )
                    # Smoothstep: 0 at r=r_h, 1 at r=r_safe, zero slope at both ends.
                    weight = (t * t * (3.0 - 2.0 * t)).astype(np.float32, copy=False)
                else:
                    weight = (R3d >= r_h).astype(np.float32, copy=False)
                self.warp_weight = weight
                inside = np.nonzero(weight < 1.0)
                if inside[0].size:
                    self._blend_box = tuple(  # type: ignore[assignment]
                        slice(int(ax.min()), int(ax.max()) + 1) for ax in inside
                    )

    # -- lifecycle -----------------------------------------------------

    def _get_pool(self) -> ThreadPoolExecutor | None:
        if self._n_workers <= 1:
            return None
        if self._pool is None:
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

    # -- advection -----------------------------------------------------

    def source_coords(self, vel: np.ndarray, signed_dt: float) -> np.ndarray:
        """Fractional voxel indices of the backward characteristic.

        For every voxel ``x`` return the index-space position at time 0
        of the parcel that sits at ``x`` after ``signed_dt`` (in M) under
        the frozen velocity field ``vel`` (``(3, n, n, n)``, in *c*,
        Cartesian frame). Computed in cylindrical coordinates so orbital
        motion follows arcs rather than chords. Shape ``(3, n, n, n)``.
        """
        v_x, v_y, v_z = vel[0], vel[1], vel[2]
        # Project Cartesian velocity onto cylindrical (R̂, θ̂, ẑ).
        v_R = v_x * self._cos_th + v_y * self._sin_th
        v_th_lin = -v_x * self._sin_th + v_y * self._cos_th  # linear, not angular

        R_src = self._R - signed_dt * v_R
        delta_theta = signed_dt * v_th_lin / self._R_safe
        cos_dt = np.cos(delta_theta, dtype=np.float32)
        sin_dt = np.sin(delta_theta, dtype=np.float32)
        # Rotate (cos θ, sin θ) at each voxel by -Δθ and rescale to R_src:
        # x_src = R_src·cos(θ - Δθ), y_src = R_src·sin(θ - Δθ), without
        # ever computing θ itself.
        cos_th_src = self._cos_th * cos_dt + self._sin_th * sin_dt
        sin_th_src = self._sin_th * cos_dt - self._cos_th * sin_dt
        x_src = R_src * cos_th_src
        y_src = R_src * sin_th_src
        z_src = self._z - signed_dt * v_z

        return np.stack(
            [
                (x_src + self.r_max) / self.phys_per_voxel,
                (y_src + self.r_max) / self.phys_per_voxel,
                (z_src + self.r_max) / self.phys_per_voxel,
            ]
        )

    @property
    def needs_prefilter(self) -> bool:
        """True when :meth:`sample` expects :meth:`prefilter` output."""
        return self.order > 1

    def prefilter(self, vol: np.ndarray) -> np.ndarray:
        """B-spline coefficients of ``vol`` for :meth:`sample` at
        ``order > 1``; ``vol`` itself (no copy) at order 1. Do this once
        per source volume, not per frame: it is a separable recursive
        filter over the whole cube (a few hundred ms at n = 200), and the
        result is reused by every frame that samples the dump.
        """
        if not self.needs_prefilter:
            return vol
        return spline_filter(vol, order=self.order, output=np.float32, mode="nearest")

    def sample(self, vol: np.ndarray, coords: np.ndarray) -> np.ndarray:
        """Sample ``vol`` at ``coords`` (from :meth:`source_coords`) at
        the helper's spline order, clamping to the box edge. At order 3
        ``vol`` must be :meth:`prefilter` output. With ``n_workers > 1``
        the work is split into contiguous x-slabs on a shared thread
        pool; every voxel is computed independently, so the result does
        not depend on the split.
        """
        order = self.order
        pool = self._get_pool()
        if pool is None:
            return map_coordinates(vol, coords, order=order, mode="nearest", prefilter=False)

        bounds = np.linspace(0, self.n, self._n_workers + 1).astype(int)
        out = np.empty(coords.shape[1:], dtype=vol.dtype)

        def _do_slab(x0: int, x1: int) -> None:
            if x1 > x0:
                out[x0:x1] = map_coordinates(
                    vol, coords[:, x0:x1], order=order, mode="nearest", prefilter=False
                )

        futures = [
            pool.submit(_do_slab, int(x0), int(x1))
            for x0, x1 in zip(bounds[:-1], bounds[1:], strict=True)
        ]
        for fut in futures:
            fut.result()
        return out

    def advect(self, vol: np.ndarray, vel: np.ndarray, signed_dt: float) -> np.ndarray:
        """One-step semi-Lagrangian advection of the raw volume ``vol`` by
        ``signed_dt`` (in M) under ``vel``. ``signed_dt = 0`` returns
        ``vol`` unchanged. Prefilters internally when needed, so prefer
        :func:`warp_blend_many` with cached coefficients in a frame loop."""
        if signed_dt == 0.0:
            return vol
        out = self.sample(self.prefilter(vol), self.source_coords(vel, signed_dt))
        if self.needs_prefilter:
            np.maximum(out, 0.0, out=out)
        return out

    def apply_horizon_mask(
        self, blended_warp: np.ndarray, a: np.ndarray, b: np.ndarray, alpha: float
    ) -> np.ndarray:
        """Replace the warp blend by the plain linear blend inside the
        horizon mask (weight 0 → linear, 1 → warp, smoothstep between).

        ``blended_warp`` is modified in place and returned; pass a fresh
        array. Outside the mask's bounding subcube the weight is exactly
        1, so only the subcube is touched.
        """
        weight = self.warp_weight
        box = self._blend_box
        if weight is None or box is None:
            return blended_warp.astype(a.dtype, copy=False)
        w = weight[box]
        blended_lin = (1.0 - alpha) * a[box] + alpha * b[box]
        blended_warp[box] = w * blended_warp[box] + (1.0 - w) * blended_lin
        return blended_warp.astype(a.dtype, copy=False)


def warp_blend_many(
    pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    va: np.ndarray,
    vb: np.ndarray,
    alpha: float,
    dt: float,
    *,
    helper: WarpHelper,
    pre_pairs: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[np.ndarray]:
    """Two-sided semi-Lagrangian interpolation for several channels at once.

    Each ``(a, b)`` pair holds one channel at relative time 0 and at
    relative time ``dt``; ``va`` / ``vb`` are the velocity fields at those
    two times. Every channel is sampled at the same source coordinates,
    which are computed once per call.

    At ``alpha = 0`` the result is exactly ``a`` for each pair, at
    ``alpha = 1`` exactly ``b``. In between, a clump at ``x_a`` in dump i
    and at ``x_a + dt·v`` in dump i+1 traces a continuous trajectory
    through the intermediate frames instead of being smeared across two
    locations. Blending is done in linear (mass-density) space, so it is
    an arithmetic mass-weighted average with no geometric-mean dip.

    If the helper carries a horizon mask, the warp is convex-combined
    with the plain linear blend inside it (see
    :meth:`WarpHelper.apply_horizon_mask`).

    When the helper samples at order 3, ``pre_pairs`` supplies the
    :meth:`WarpHelper.prefilter` output of each pair (the raw pairs are
    still used for the endpoints and the horizon-mask linear blend).
    Without it the coefficients are computed here, once per call, which
    is correct but wasteful across the frames of a segment. Cubic
    samples can undershoot at sharp edges, so the warp is clipped at
    zero (the volumes are densities).
    """
    if alpha <= 0.0:
        return [a for a, _ in pairs]
    if alpha >= 1.0:
        return [b for _, b in pairs]

    dt_fwd = alpha * dt
    dt_bwd = -(1.0 - alpha) * dt
    coords_fwd = helper.source_coords(va, dt_fwd) if dt_fwd != 0.0 else None
    coords_bwd = helper.source_coords(vb, dt_bwd) if dt_bwd != 0.0 else None

    if pre_pairs is None or not helper.needs_prefilter:
        pre_pairs = [(helper.prefilter(a), helper.prefilter(b)) for a, b in pairs]
    if len(pre_pairs) != len(pairs):
        raise ValueError("pre_pairs must match pairs one-to-one")

    out: list[np.ndarray] = []
    for (a, b), (a_pre, b_pre) in zip(pairs, pre_pairs, strict=True):
        a_fwd = a if coords_fwd is None else helper.sample(a_pre, coords_fwd)
        b_bwd = b if coords_bwd is None else helper.sample(b_pre, coords_bwd)
        blended_warp = (1.0 - alpha) * a_fwd + alpha * b_bwd
        if helper.needs_prefilter:
            np.maximum(blended_warp, 0.0, out=blended_warp)
        out.append(helper.apply_horizon_mask(blended_warp, a, b, alpha))
    return out


def warp_blend(
    a: np.ndarray,
    b: np.ndarray,
    va: np.ndarray,
    vb: np.ndarray,
    alpha: float,
    dt: float,
    *,
    helper: WarpHelper,
) -> np.ndarray:
    """Single-channel convenience wrapper around :func:`warp_blend_many`."""
    return warp_blend_many([(a, b)], va, vb, alpha, dt, helper=helper)[0]
