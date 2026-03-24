"""Extract a mono WAV from muxed video (browser WebM/MP4) for ASR."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)


def extract_audio_wav_from_video(video_path: str, out_wav: str, sample_rate: int = 16000) -> bool:
    """
    Write 16-bit PCM WAV using bundled imageio-ffmpeg.

    Returns True if ``out_wav`` was written.
    """
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        logger.warning("imageio_ffmpeg not available; cannot demux audio from video")
        return False

    path = Path(video_path)
    out = Path(out_wav)
    if not path.is_file():
        return False

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i", str(path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
        "-ac", "1",
        str(out)
    ]

    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return out.is_file()
    except Exception as exc:
        logger.warning("Audio extraction failed: %s", exc)
        return False
