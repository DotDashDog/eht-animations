from __future__ import annotations

from pathlib import Path

import ffmpeg


def encode_mp4_from_frames(
    frames_dir: Path,
    out_path: Path,
    *,
    fps: int = 30,
    pattern: str = "frame_%05d.png",
    crf: int = 18,
    preset: str = "slow",
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    (
        ffmpeg.input(str(frames_dir / pattern), framerate=fps)
        .output(
            str(out_path),
            vcodec="libx264",
            pix_fmt="yuv420p",
            crf=crf,
            preset=preset,
            movflags="+faststart",
        )
        .overwrite_output()
        .run(quiet=True)
    )
    return out_path

