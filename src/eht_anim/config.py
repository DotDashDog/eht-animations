from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


BASE_URL = "https://thz.astro.illinois.edu"
FETCH_FILES_ENDPOINT = f"{BASE_URL}/fetch_files_v3_grmhd.php"


@dataclass(frozen=True)
class ModelSpec:
    flux: str  # "MAD" or "SANE"
    spin: str  # "-0.94", "-0.5", "0", "+0.5", "+0.94", "-0.94_new" (SANE only)

    def label(self) -> str:
        return f"{self.flux}_a{self.spin}"


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p

