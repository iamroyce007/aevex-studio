"""Live render streams: while a render runs, its frames are also written as an HLS stream (H.264 in
fragmented-MP4 segments, at most 1280 px) so the editor can play the result up to the frame rendered so
far. When the render finishes, the stream is remuxed (no re-encode) into the project's playable MP4.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import time
from pathlib import Path

from aevex.core.config import get_settings
from aevex.core.security import _sig, sign_path

SEGMENT_S = 1  # short segments: playback can start one second of video after the render starts
MAX_SIDE = 1280
SAFE_NAME = re.compile(r"^(index\.m3u8|init\.mp4|seg_\d{5}\.m4s)$")


def live_root() -> Path:
    return Path(get_settings().scratch_dir) / "live"


def live_dir(job_id: str, *, create: bool = False) -> Path:
    d = live_root() / job_id
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def clean_live(max_age_s: float = 6 * 3600) -> None:
    root = live_root()
    if not root.exists():
        return
    now = time.time()
    for d in root.iterdir():
        if d.is_dir() and now - d.stat().st_mtime > max_age_s:
            shutil.rmtree(d, ignore_errors=True)


def live_url(job_id: str, user_id: str) -> str | None:
    if not (live_dir(job_id) / "index.m3u8").exists():
        return None
    from aevex.api.deps import API_PREFIX

    # the signature sits in the path so the playlist's relative segment links inherit it
    signed = sign_path("", f"live:{job_id}:{user_id}")
    q = dict(kv.split("=", 1) for kv in signed.lstrip("?").split("&"))
    return f"{API_PREFIX}/live/{job_id}/{user_id}/{q['exp']}/{q['sig']}/index.m3u8"


def live_signature_ok(job_id: str, user_id: str, exp: int, sig: str) -> bool:
    import hmac

    return exp >= time.time() and hmac.compare_digest(_sig(f"live:{job_id}:{user_id}", exp), sig)


def _fit(width: int, height: int) -> tuple[int, int]:
    s = min(1.0, MAX_SIDE / max(width, height))
    return max(2, int(round(width * s / 2)) * 2), max(2, int(round(height * s / 2)) * 2)


def hls_output_args(d: Path, width: int, height: int, audio_map: str | None) -> list[str]:
    """A second ffmpeg output (same input) writing the live HLS stream into ``d``."""
    from aevex.services.media_ingestion.capabilities import get_capabilities

    w, h = _fit(width, height)
    caps = get_capabilities()
    if caps.has_encoder("libx264"):
        video = ["-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency", "-crf", "23", "-profile:v", "high"]
    else:
        video = ["-c:v", "h264_videotoolbox", "-q:v", "55", "-realtime", "1"]
    args = ["-map", "0:v:0", *(["-map", audio_map] if audio_map else []),
            "-vf", f"scale={w}:{h}:flags=bicubic:out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-fps_mode", "passthrough", *video, "-pix_fmt", "yuv420p",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-force_key_frames", f"expr:gte(t,n_forced*{SEGMENT_S})"]
    args += ["-c:a", "aac", "-b:a", "128k", "-ac", "2"] if audio_map else ["-an"]
    args += ["-f", "hls", "-hls_time", str(SEGMENT_S), "-hls_list_size", "0", "-hls_playlist_type", "event",
             "-hls_segment_type", "fmp4", "-hls_fmp4_init_filename", "init.mp4", "-hls_flags", "independent_segments",
             "-hls_segment_filename", str(d / "seg_%05d.m4s"), str(d / "index.m3u8")]
    return args


def remux_to_mp4(d: Path, out: Path) -> Path:
    """The finished stream as one MP4 (stream copy, moov first so it starts playing at once)."""
    s = get_settings()
    cmd = [s.ffmpeg_bin, "-nostdin", "-v", "error", "-y", "-i", str(d / "index.m3u8"), "-c", "copy",
           "-movflags", "+faststart", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"could not finalise the preview stream: {proc.stderr[-400:]}")
    return out
