"""Validate uploads before they enter the pipeline: format family, decodability, limits, warnings."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from aevex.core.config import get_settings
from aevex.services.media_ingestion.capabilities import get_capabilities
from aevex.services.media_ingestion.formats import AUDIO_CONTAINERS, IMAGE_CONTAINERS, VIDEO_CONTAINERS
from aevex.services.media_ingestion.probe import MediaInfo, ProbeError, probe


@dataclass
class ValidationResult:
    ok: bool
    info: MediaInfo | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings, "info": self.info.to_dict() if self.info else None}


def _decode_test(path: Path, stream_spec: str) -> str | None:
    """Decode the first frame/second to prove the stream is actually readable."""
    s = get_settings()
    args = [s.ffmpeg_bin, "-nostdin", "-v", "error", "-xerror", "-i", str(path), "-map", f"0:{stream_spec}"]
    args += ["-frames:v", "1"] if stream_spec.startswith("v") else ["-t", "1"]
    args += ["-f", "null", "-"]
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        return "decode test timed out"
    if proc.returncode != 0:
        return (proc.stderr.strip().splitlines() or ["decode failed"])[-1]
    return None


def validate_media(path: str | Path, expected: str) -> ValidationResult:
    """``expected``: video | image | audio | reference (video or image) | any."""
    path = Path(path)
    s = get_settings()
    errors: list[str] = []
    warnings: list[str] = []
    if path.stat().st_size == 0:
        return ValidationResult(False, None, ["file is empty"])
    if path.stat().st_size > s.max_upload_bytes:
        return ValidationResult(False, None, [f"file exceeds the {s.max_upload_bytes} byte limit"])
    try:
        info = probe(path)
    except ProbeError as exc:
        return ValidationResult(False, None, [f"unreadable media: {exc}"])

    allowed = {"video": {"video"}, "image": {"image"}, "audio": {"audio"}, "reference": {"video", "image"}, "any": {"video", "image", "audio"}}[expected]
    if info.kind not in allowed:
        errors.append(f"expected {expected} media but found {info.kind}")

    caps = get_capabilities()
    if info.kind == "video":
        if info.container not in VIDEO_CONTAINERS:
            errors.append(f"unsupported video container '{info.format_name}'")
    elif info.kind == "image" and info.container not in IMAGE_CONTAINERS and info.container != "gif":
        errors.append(f"unsupported image format '{info.format_name}'")
    elif info.kind == "audio" and info.container not in AUDIO_CONTAINERS:
        errors.append(f"unsupported audio container '{info.format_name}'")

    v = info.video
    if v is not None:
        if not caps.has_decoder(v.codec):
            errors.append(f"installed FFmpeg has no decoder for video codec '{v.codec}'")
        if max(v.width, v.height) > s.max_dimension:
            errors.append(f"resolution {v.width}x{v.height} exceeds the {s.max_dimension}px limit")
        if v.width < 16 or v.height < 16:
            errors.append("video dimensions are too small")
        if info.kind == "video":
            if info.duration and info.duration > s.max_duration_s:
                errors.append(f"duration {info.duration:.0f}s exceeds the {s.max_duration_s:.0f}s limit")
            if v.vfr:
                warnings.append("variable frame rate detected: original per-frame timestamps will be preserved")
            if v.interlaced:
                warnings.append(f"interlaced source ({v.field_order}): frames are deinterlaced (bwdif) for processing")
            if v.hdr:
                warnings.append(f"HDR ({v.hdr_format}) source: processing runs at 16 bits per channel; choose a 10-bit export to keep HDR")
            if v.rotation:
                warnings.append(f"rotation metadata {v.rotation}° is applied once during decoding; exports are stored upright")
            if (v.width % 2 or v.height % 2):
                warnings.append("odd frame dimensions: 4:2:0 exports are padded by one pixel")
            if not info.audio:
                warnings.append("no audio stream")
    for a in info.audio:
        if not caps.has_decoder(a.codec):
            warnings.append(f"audio stream {a.index} codec '{a.codec}' cannot be decoded and will be dropped")

    if not errors:
        if v is not None:
            err = _decode_test(path, "v:0")
            if err:
                errors.append(f"video stream failed to decode: {err}")
        elif info.audio:
            err = _decode_test(path, "a:0")
            if err:
                errors.append(f"audio stream failed to decode: {err}")

    return ValidationResult(not errors, info, errors, warnings)
