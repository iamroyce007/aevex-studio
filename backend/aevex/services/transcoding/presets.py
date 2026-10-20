"""Export presets resolved against the installed FFmpeg's encoders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from aevex.services.media_ingestion.capabilities import FFmpegCapabilities, get_capabilities
from aevex.services.media_ingestion.probe import MediaInfo

Quality = Literal["draft", "standard", "high", "master"]


class ExportOptions(BaseModel):
    preset: str = "mp4_h264"
    quality: Quality = "high"
    video_bitrate: str | None = None  # e.g. "20M"; overrides quality-based rate control
    encoder: str | None = None  # force a specific encoder from the preset's candidates
    resolution: Literal["source"] | int = "source"  # int = target height, aspect preserved
    frame_rate: Literal["source"] | float = "source"  # "source" keeps every original timestamp (VFR safe)
    audio: Literal["auto", "copy", "transcode", "none"] = "auto"
    audio_codec: str | None = None
    audio_bitrate: str | None = None
    hdr: Literal["preserve", "tonemap_sdr"] = "preserve"
    prores_profile: Literal["proxy", "lt", "standard", "hq", "4444"] = "hq"
    ai_disclosure: bool = True
    metadata: dict[str, str] = Field(default_factory=dict)


@dataclass
class EncoderChoice:
    name: str
    args_by_quality: dict[str, list[str]]
    ten_bit: bool = False  # supports 10-bit output
    hw: bool = False


@dataclass
class Preset:
    id: str
    label: str
    container: str  # key into formats.CONTAINER_MATRIX
    codec: str
    encoders: list[EncoderChoice]
    pix_fmt_8: str
    pix_fmt_10: str | None
    extra: list[str] = field(default_factory=list)
    supports_hdr: bool = False


def _x264(crf: int, preset: str) -> list[str]:
    return ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-profile:v", "high"]


def _x265(crf: int, preset: str) -> list[str]:
    return ["-c:v", "libx265", "-preset", preset, "-crf", str(crf), "-tag:v", "hvc1"]


PRESETS: dict[str, Preset] = {
    "mp4_h264": Preset(
        "mp4_h264", "MP4 · H.264", "mp4", "h264",
        [
            EncoderChoice("libx264", {"draft": _x264(28, "veryfast"), "standard": _x264(21, "medium"), "high": _x264(17, "slow"), "master": _x264(12, "slow")}),
            EncoderChoice("h264_nvenc", {q: ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(c)] for q, c in {"draft": 30, "standard": 23, "high": 19, "master": 15}.items()}, hw=True),
            EncoderChoice("h264_videotoolbox", {q: ["-c:v", "h264_videotoolbox", "-q:v", str(c)] for q, c in {"draft": 45, "standard": 60, "high": 70, "master": 80}.items()}, hw=True),
        ],
        "yuv420p", None, ["-movflags", "+faststart"],
    ),
    "mp4_h265": Preset(
        "mp4_h265", "MP4 · H.265 / HEVC", "mp4", "hevc",
        [
            EncoderChoice("libx265", {"draft": _x265(30, "veryfast"), "standard": _x265(24, "medium"), "high": _x265(19, "slow"), "master": _x265(14, "slow")}, ten_bit=True),
            EncoderChoice("hevc_nvenc", {q: ["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(c), "-tag:v", "hvc1"] for q, c in {"draft": 32, "standard": 25, "high": 21, "master": 17}.items()}, ten_bit=True, hw=True),
            EncoderChoice("hevc_videotoolbox", {q: ["-c:v", "hevc_videotoolbox", "-q:v", str(c), "-tag:v", "hvc1"] for q, c in {"draft": 45, "standard": 60, "high": 70, "master": 80}.items()}, ten_bit=True, hw=True),
        ],
        "yuv420p", "yuv420p10le", ["-movflags", "+faststart"], supports_hdr=True,
    ),
    "webm_vp9": Preset(
        "webm_vp9", "WebM · VP9", "webm", "vp9",
        [EncoderChoice("libvpx-vp9", {q: ["-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(c), "-row-mt", "1", "-deadline", "good", "-cpu-used", str(cu)]
                                       for q, (c, cu) in {"draft": (40, 5), "standard": (33, 3), "high": (28, 2), "master": (20, 1)}.items()}, ten_bit=True)],
        "yuv420p", "yuv420p10le", supports_hdr=True,
    ),
    "webm_av1": Preset(
        "webm_av1", "WebM · AV1", "webm", "av1",
        [
            EncoderChoice("libsvtav1", {q: ["-c:v", "libsvtav1", "-crf", str(c), "-preset", str(p)] for q, (c, p) in {"draft": (40, 10), "standard": (32, 8), "high": (26, 6), "master": (20, 4)}.items()}, ten_bit=True),
            EncoderChoice("libaom-av1", {q: ["-c:v", "libaom-av1", "-crf", str(c), "-b:v", "0", "-cpu-used", "6", "-row-mt", "1"] for q, c in {"draft": 40, "standard": 32, "high": 26, "master": 20}.items()}, ten_bit=True),
        ],
        "yuv420p", "yuv420p10le", supports_hdr=True,
    ),
    "mov_prores": Preset(
        "mov_prores", "MOV · Apple ProRes", "mov", "prores",
        [
            EncoderChoice("prores_ks", {q: ["-c:v", "prores_ks", "-vendor", "apl0"] for q in ("draft", "standard", "high", "master")}, ten_bit=True),
            EncoderChoice("prores_videotoolbox", {q: ["-c:v", "prores_videotoolbox"] for q in ("draft", "standard", "high", "master")}, ten_bit=True, hw=True),
        ],
        "yuv422p10le", "yuv422p10le", supports_hdr=True,
    ),
    "mov_dnxhr": Preset(
        "mov_dnxhr", "MOV · Avid DNxHR", "mov", "dnxhd",
        [EncoderChoice("dnxhd", {"draft": ["-c:v", "dnxhd", "-profile:v", "dnxhr_lb"], "standard": ["-c:v", "dnxhd", "-profile:v", "dnxhr_sq"],
                                 "high": ["-c:v", "dnxhd", "-profile:v", "dnxhr_hq"], "master": ["-c:v", "dnxhd", "-profile:v", "dnxhr_hqx"]}, ten_bit=True)],
        "yuv422p", "yuv422p10le",
    ),
    "mkv_ffv1": Preset(
        "mkv_ffv1", "MKV · FFV1 lossless", "mkv", "ffv1",
        [EncoderChoice("ffv1", {q: ["-c:v", "ffv1", "-level", "3", "-g", "1", "-slicecrc", "1"] for q in ("draft", "standard", "high", "master")}, ten_bit=True)],
        "yuv444p", "yuv444p10le", supports_hdr=True,
    ),
}

PRORES_PROFILES = {"proxy": "0", "lt": "1", "standard": "2", "hq": "3", "4444": "4"}


class PresetUnavailable(Exception):
    pass


def available_presets(caps: FFmpegCapabilities | None = None) -> list[dict]:
    caps = caps or get_capabilities()
    out = []
    for p in PRESETS.values():
        encs = [e.name for e in p.encoders if caps.has_encoder(e.name)]
        out.append({"id": p.id, "label": p.label, "container": p.container, "codec": p.codec, "available": bool(encs),
                    "encoders": encs, "ten_bit": p.pix_fmt_10 is not None, "hdr": p.supports_hdr})
    return out


@dataclass
class ResolvedVideoArgs:
    preset: Preset
    encoder: str
    args: list[str]
    pix_fmt: str
    ten_bit: bool
    keep_hdr: bool
    notes: list[str]


def resolve_video(opts: ExportOptions, info: MediaInfo | None, caps: FFmpegCapabilities | None = None) -> ResolvedVideoArgs:
    caps = caps or get_capabilities()
    if opts.preset not in PRESETS:
        raise PresetUnavailable(f"unknown preset '{opts.preset}'")
    p = PRESETS[opts.preset]
    candidates = [e for e in p.encoders if caps.has_encoder(e.name)]
    if opts.encoder:
        candidates = [e for e in candidates if e.name == opts.encoder]
    if not candidates:
        raise PresetUnavailable(f"no encoder for {p.label} in this FFmpeg build (needs one of {[e.name for e in p.encoders]})")
    enc = candidates[0]
    notes: list[str] = []
    v = info.video if info else None
    src_high_depth = bool(v and v.bit_depth > 8)
    src_hdr = bool(v and v.hdr)
    keep_hdr = src_hdr and opts.hdr == "preserve"
    if keep_hdr and not (p.supports_hdr and enc.ten_bit):
        raise PresetUnavailable(f"{p.label} cannot carry HDR; choose H.265/VP9/AV1/ProRes/FFV1 or set hdr='tonemap_sdr'")
    ten_bit = bool(p.pix_fmt_10 and enc.ten_bit and (src_high_depth or p.id in ("mov_prores",)))
    if p.id == "mov_dnxhr":
        ten_bit = opts.quality == "master"
    pix_fmt = (p.pix_fmt_10 if ten_bit else p.pix_fmt_8) or p.pix_fmt_8
    if p.id == "mov_prores" and opts.prores_profile == "4444":
        pix_fmt = "yuv444p10le"
    if src_high_depth and not ten_bit:
        notes.append(f"source is {v.bit_depth}-bit; {p.label} via {enc.name} exports 8-bit")
    args = list(enc.args_by_quality[opts.quality])
    if opts.video_bitrate and p.id not in ("mov_prores", "mov_dnxhr", "mkv_ffv1"):
        args = [a for a in args]  # keep codec selection, override rate control
        drop = {"-crf", "-cq", "-q:v", "-b:v"}
        cleaned: list[str] = []
        skip = False
        for a in args:
            if skip:
                skip = False
                continue
            if a in drop:
                skip = True
                continue
            cleaned.append(a)
        args = cleaned + ["-b:v", opts.video_bitrate, "-maxrate", opts.video_bitrate, "-bufsize", opts.video_bitrate]
    if p.id == "mov_prores" and enc.name == "prores_ks":
        args += ["-profile:v", PRORES_PROFILES[opts.prores_profile]]
    if p.id == "mp4_h264" and enc.name == "libx264" and ten_bit:
        args = [a if a != "high" else "high10" for a in args]
    if keep_hdr and enc.name == "libx265" and v is not None:
        from aevex.services.transcoding.color import x265_hdr_params

        args += ["-x265-params", x265_hdr_params(v)]
    if keep_hdr and enc.name == "libvpx-vp9":
        args += ["-profile:v", "2"]
    args += ["-pix_fmt", pix_fmt]
    return ResolvedVideoArgs(p, enc.name, args, pix_fmt, ten_bit, keep_hdr, notes)
