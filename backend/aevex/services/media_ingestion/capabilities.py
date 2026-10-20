"""Detect what the installed FFmpeg can actually do. Nothing in AEVEX assumes an encoder exists."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache

from aevex.core.config import get_settings


class FFmpegNotFound(RuntimeError):
    pass


@dataclass
class FFmpegCapabilities:
    version: str
    encoders: dict[str, str] = field(default_factory=dict)  # name -> type (V/A/S)
    decoders: dict[str, str] = field(default_factory=dict)
    muxers: set[str] = field(default_factory=set)
    demuxers: set[str] = field(default_factory=set)
    filters: set[str] = field(default_factory=set)
    hwaccels: list[str] = field(default_factory=list)

    def has_encoder(self, name: str) -> bool:
        return name in self.encoders

    def has_decoder(self, name: str) -> bool:
        return name in self.decoders

    def has_filter(self, name: str) -> bool:
        return name in self.filters

    def summary(self) -> dict:
        interesting_v = [
            "libx264", "h264_nvenc", "h264_videotoolbox", "h264_qsv", "h264_vaapi",
            "libx265", "hevc_nvenc", "hevc_videotoolbox", "hevc_qsv",
            "libvpx", "libvpx-vp9", "libsvtav1", "libaom-av1", "av1_nvenc",
            "prores_ks", "prores_videotoolbox", "dnxhd", "ffv1", "png", "mjpeg",
        ]
        interesting_a = ["aac", "aac_at", "libfdk_aac", "libopus", "libvorbis", "libmp3lame", "flac", "alac", "pcm_s16le", "pcm_s24le"]
        return {
            "version": self.version,
            "video_encoders": [e for e in interesting_v if e in self.encoders],
            "audio_encoders": [e for e in interesting_a if e in self.encoders],
            "hwaccels": self.hwaccels,
            # HDR→SDR tone mapping is done in NumPy (services/transcoding/color.py); zscale is optional.
            "ffmpeg_tonemap": self.has_filter("zscale") and self.has_filter("tonemap"),
            "deinterlace": self.has_filter("bwdif") or self.has_filter("yadif"),
            "decoders_count": len(self.decoders),
        }


def _run(args: list[str]) -> str:
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=30, check=False)
    except FileNotFoundError as exc:
        raise FFmpegNotFound(f"{args[0]} not found on PATH") from exc
    return out.stdout + out.stderr


def _parse_codecs(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    body = text.split("------", 1)[-1]
    for line in body.splitlines():
        m = re.match(r"^\s([VAS.])[F.][S.][X.][B.][D.]\s+(\S+)", line)
        if m:
            result[m.group(2)] = m.group(1)
    return result


def _parse_formats(text: str, flag: str) -> set[str]:
    names: set[str] = set()
    body = text.split("--", 1)[-1]
    for line in body.splitlines():
        m = re.match(r"^\s([D ])([E ])\s?d?\s+(\S+)", line)
        if not m:
            continue
        if (flag == "D" and m.group(1) == "D") or (flag == "E" and m.group(2) == "E"):
            names.update(m.group(3).split(","))
    return names


def _parse_filters(text: str) -> set[str]:
    names: set[str] = set()
    for line in text.splitlines():
        # FFmpeg ≤ 6 prints three flag columns (T S C), FFmpeg ≥ 7 prints two.
        m = re.match(r"^\s[T.][S.][C.]?\s+(\S+)\s+\S+->\S+", line)
        if m:
            names.add(m.group(1))
    return names


@lru_cache
def get_capabilities() -> FFmpegCapabilities:
    ff = get_settings().ffmpeg_bin
    version_line = _run([ff, "-hide_banner", "-version"]).splitlines()[0]
    version = version_line.replace("ffmpeg version", "").split("Copyright")[0].strip()
    hw = _run([ff, "-hide_banner", "-hwaccels"]).splitlines()
    return FFmpegCapabilities(
        version=version,
        encoders=_parse_codecs(_run([ff, "-hide_banner", "-encoders"])),
        decoders=_parse_codecs(_run([ff, "-hide_banner", "-decoders"])),
        muxers=_parse_formats(_run([ff, "-hide_banner", "-muxers"]), "E"),
        demuxers=_parse_formats(_run([ff, "-hide_banner", "-demuxers"]), "D"),
        filters=_parse_filters(_run([ff, "-hide_banner", "-filters"])),
        hwaccels=[h.strip() for h in hw[1:] if h.strip()],
    )
