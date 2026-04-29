from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TransferPreset:
    """Where one channel sits in the colormap, and how opaque it is."""

    cmap: str
    opacity: list[float]
    clim: tuple[float, float] | None = None


def auto_clim(vol: np.ndarray, qlo: float = 0.01, qhi: float = 0.995) -> tuple[float, float]:
    v = vol[np.isfinite(vol)]
    if v.size == 0:
        return (0.0, 1.0)
    return (float(np.quantile(v, qlo)), float(np.quantile(v, qhi)))
