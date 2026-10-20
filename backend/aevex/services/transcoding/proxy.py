"""Browser-friendly proxies for large/professional sources (frame- and timestamp-exact)."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

from aevex.core.config import get_settings
from aevex.services.media_ingestion.capabilities import get_capabilities
from aevex.services.media_ingestion.probe import MediaInfo
from aevex.services.transcoding.color import is_yuv, swscale_matrix, swscale_range
from aevex.services.transcoding.frames import fit_size
from aevex.services.transcoding.presets import ExportOptions


class ProxyError(RuntimeError):
    pass


def proxy_size(info: MediaInfo) -> tuple[int, int]:
    v = info.video
    assert v is not None
    long_side = get_settings().proxy_long_side
    if max(v.display_width, v.display_height) > 3840:
        long_side = min(long_side, 1280)
    w, h = fit_size(v.display_width, v.display_height, long_side)
    return w + (w % 2), h + (h % 2)


def make_proxy(source: Path, info: MediaInfo, out_path: Path, *, on_progress: Callable[[float], None] | None = None) -> Path:
    """H.264 proxy, short GOP for scrubbing, every frame and timestamp preserved (proxy frame i ≡ source frame i).

    HDR sources go through the frame pipeline so the proxy is tone-mapped to SDR for display.
    """
    v = info.video
    if v is None:
        raise ProxyError("no video stream")
    w, h = proxy_size(info)
    if v.hdr:
        from aevex.services.transcoding.export import transcode

        opts = ExportOptions(preset="mp4_h264", quality="draft", resolution=h, hdr="tonemap_sdr", ai_disclosure=False, audio="transcode", audio_bitrate="128k")
        transcode(source, info, opts, out_path, on_progress=on_progress)
        return out_path

    s = get_settings()
    caps = get_capabilities()
    vf = []
    if v.interlaced:
        vf.append("bwdif=mode=send_frame:deint=interlaced")
    scale = f"scale={w}:{h}:flags=bicubic"
    if is_yuv(v):
        scale += f":in_color_matrix={swscale_matrix(v)}:in_range={swscale_range(v)}:out_color_matrix=bt709:out_range=tv"
    vf += [scale, "setsar=1", "format=yuv420p", "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"]
    enc = "libx264" if caps.has_encoder("libx264") else ("h264_videotoolbox" if caps.has_encoder("h264_videotoolbox") else None)
    if enc is None:
        raise ProxyError("no H.264 encoder available for proxies")
    venc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-g", "12", "-keyint_min", "1", "-sc_threshold", "0", "-bf", "0"] \
        if enc == "libx264" else ["-c:v", "h264_videotoolbox", "-q:v", "55", "-g", "12"]
    cmd = [s.ffmpeg_bin, "-nostdin", "-v", "error", "-y", "-progress", "pipe:1", "-i", str(source),
           "-map", f"0:{v.index}", "-map", "0:a:0?", "-vf", ",".join(vf), "-fps_mode", "passthrough", *venc,
           "-c:a", "aac", "-b:a", "128k", "-ac", "2", "-movflags", "+faststart", str(out_path)]
    duration = v.duration or info.duration or 0.0
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        if line.startswith("out_time_us=") and duration and on_progress:
            try:
                on_progress(min(int(line.split("=")[1]) / 1e6 / duration, 0.999))
            except ValueError:
                pass
    err = proc.stderr.read() if proc.stderr else ""
    if proc.wait() != 0:
        raise ProxyError(f"proxy encode failed: {err.strip()[-500:]}")
    if on_progress:
        on_progress(1.0)
    return out_path
