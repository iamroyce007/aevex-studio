"""Audio preservation: lossless stream-copy extraction and timeline-aligned PCM for processing."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from aevex.core.config import get_settings
from aevex.services.media_ingestion.probe import MediaInfo


class AudioError(RuntimeError):
    pass


def extract_original_audio(source: Path, info: MediaInfo, out_path: Path) -> Path | None:
    """Stream-copy every audio stream (all channels, languages, original codec) into Matroska audio."""
    if not info.audio:
        return None
    s = get_settings()
    cmd = [s.ffmpeg_bin, "-nostdin", "-v", "error", "-y", "-i", str(source), "-map", "0:a", "-c", "copy",
           "-map_metadata", "0", str(out_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AudioError(f"audio extraction failed: {proc.stderr.strip()[-400:]}")
    return out_path


def decode_pcm(source: Path, info: MediaInfo, out_wav: Path, *, stream: int = 0, sample_rate: int | None = None,
               mono: bool = False) -> tuple[Path, int, int]:
    """Decode one audio stream to float32 WAV whose sample 0 is t=0 on the normalized timeline.

    The stream's start offset relative to the container start is applied by padding/trimming, so
    processed audio can be muxed back without drift. Returns (path, sample_rate, channels).
    """
    if not info.audio:
        raise AudioError("no audio stream")
    a = info.audio[stream]
    s = get_settings()
    sr = sample_rate or a.sample_rate or 48000
    cmd = [s.ffmpeg_bin, "-nostdin", "-v", "error", "-y", "-i", str(source), "-map", f"0:{a.index}",
           "-ar", str(sr), "-c:a", "pcm_f32le"]
    if mono:
        cmd += ["-ac", "1"]
    cmd += ["-f", "wav", str(out_wav)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise AudioError(f"audio decode failed: {proc.stderr.strip()[-400:]}")
    data, file_sr = sf.read(out_wav, dtype="float32", always_2d=True)
    offset = (a.start_time or 0.0) - (info.start_time or 0.0)
    shift = int(round(offset * file_sr))
    if shift > 0:
        data = np.concatenate([np.zeros((shift, data.shape[1]), np.float32), data])
    elif shift < 0:
        data = data[-shift:]
    sf.write(out_wav, data, file_sr, subtype="FLOAT")
    return out_wav, file_sr, data.shape[1]
