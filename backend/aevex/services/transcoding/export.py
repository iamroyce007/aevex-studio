"""Export planning (video args, audio copy/transcode, colour, metadata) and a frame-pipeline transcode.

The same ``ExportPlan`` drives both a plain transcode and the final encode of an edited render, so
the media engine is exercised identically in both paths.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from aevex.services.media_ingestion.capabilities import get_capabilities
from aevex.services.media_ingestion.formats import AUDIO_FALLBACK, CONTAINER_MATRIX, container_accepts
from aevex.services.media_ingestion.probe import MediaInfo
from aevex.services.transcoding.color import output_color, tonemap_to_sdr
from aevex.services.transcoding.frames import Frame, FrameDecoder, FrameEncoder, even
from aevex.services.transcoding.presets import ExportOptions, ResolvedVideoArgs, resolve_video

AI_DISCLOSURE = "Contains AI-assisted visual and/or audio modifications made with AEVEX Studio."


class Cancelled(Exception):
    pass


@dataclass
class ExportPlan:
    video: ResolvedVideoArgs
    out_width: int
    out_height: int
    process_depth: int  # bit depth frames are produced at (8|16)
    encode_depth: int
    tonemap: bool
    video_filter: str
    fps_mode: str
    output_args: list[str]
    extra_inputs: list[list[str]]
    extra_maps: list[str]
    notes: list[str] = field(default_factory=list)
    extra_outputs: list[list[str]] = field(default_factory=list)  # e.g. the live preview stream

    @property
    def extension(self) -> str:
        return CONTAINER_MATRIX[self.video.preset.container]["ext"]


def _audio_plan(opts: ExportOptions, info: MediaInfo, container: str, *, clip: tuple[float, float] | None,
                override_audio: Path | None, source_path: Path) -> tuple[list[list[str]], list[str], list[str], list[str]]:
    notes: list[str] = []
    if opts.audio == "none":
        return [], [], ["-an"], notes
    caps = get_capabilities()
    seek: list[str] = []
    if clip is not None:
        seek = ["-ss", f"{clip[0]:.6f}", "-t", f"{max(clip[1] - clip[0], 0.001):.6f}"]
    if override_audio is not None:
        codec, kw = AUDIO_FALLBACK[container]
        codec = opts.audio_codec or codec
        args = ["-c:a", codec]
        if kw.get("bitrate") or opts.audio_bitrate:
            args += ["-b:a", opts.audio_bitrate or kw["bitrate"]]
        notes.append("audio: processed dialogue track")
        return [[*seek, "-i", str(override_audio)]], ["1:a:0"], args, notes
    streams = [a for a in info.audio if caps.has_decoder(a.codec)]
    if not streams:
        return [], [], ["-an"], notes
    maps: list[str] = []
    args: list[str] = []
    for out_i, a in enumerate(streams):
        maps.append(f"1:{a.index}")
        can_copy = container_accepts(container, "audio", a.codec) and clip is None
        if opts.audio == "copy" and not can_copy:
            notes.append(f"audio stream {a.index} ({a.codec}) cannot be copied into {container}; transcoding")
        if (opts.audio in ("auto", "copy")) and can_copy:
            args += [f"-c:a:{out_i}", "copy"]
            continue
        codec, kw = AUDIO_FALLBACK[container]
        codec = opts.audio_codec or codec
        if codec == "pcm_s24le" and (a.sample_fmt or "").startswith(("s16",)):
            codec = "pcm_s16le"
        if not caps.has_encoder(codec):
            codec = "aac" if caps.has_encoder("aac") else codec
        args += [f"-c:a:{out_i}", codec]
        br = opts.audio_bitrate or kw.get("bitrate")
        if br and not codec.startswith(("pcm", "flac", "alac")):
            if codec == "aac" and a.channels > 2:
                br = f"{64 * a.channels}k"
            args += [f"-b:a:{out_i}", br]
        if codec == "libopus":
            args += [f"-ar:a:{out_i}", "48000"]
            if a.channels > 2:
                args += [f"-mapping_family:a:{out_i}", "1"]
        notes.append(f"audio stream {a.index}: {a.codec} → {codec} ({a.channels} ch preserved)")
    return [[*seek, "-i", str(source_path)]], maps, args, notes


def plan_export(
    opts: ExportOptions,
    info: MediaInfo,
    source_path: Path,
    *,
    clip: tuple[float, float] | None = None,
    override_audio: Path | None = None,
    frame_size: tuple[int, int] | None = None,
) -> ExportPlan:
    v = info.video
    if v is None:
        raise ValueError("export requires a video stream")
    rv = resolve_video(opts, info)
    container = rv.preset.container
    tonemap = bool(v.hdr and opts.hdr == "tonemap_sdr")
    process_depth = 16 if (v.bit_depth > 8 and (rv.ten_bit or tonemap)) else 8
    encode_depth = 8 if tonemap else process_depth
    in_w, in_h = frame_size or (v.display_width, v.display_height)

    filters: list[str] = []
    out_w, out_h = in_w, in_h
    if opts.resolution != "source":
        target_h = int(opts.resolution)
        out_h = even(target_h)
        out_w = even(in_w * target_h / in_h)
    four20 = rv.pix_fmt.startswith("yuv420")
    if four20:
        out_w, out_h = out_w + (out_w % 2), out_h + (out_h % 2)
    out_matrix, setparams = output_color(v, keep_hdr=rv.keep_hdr)
    scale = f"scale={out_w}:{out_h}:flags=lanczos+accurate_rnd+full_chroma_int:out_color_matrix={out_matrix}:out_range=tv"
    filters += [scale, setparams]
    fps_mode = "passthrough"
    if opts.frame_rate != "source":
        filters.insert(0, f"fps={float(opts.frame_rate):.6f}")
        fps_mode = "cfr"

    audio_inputs, audio_maps, audio_args, audio_notes = _audio_plan(
        opts, info, container, clip=clip, override_audio=override_audio, source_path=source_path)

    meta: list[str] = []
    if container in ("mp4", "mov"):
        meta += ["-movflags", "+use_metadata_tags" + ("+faststart" if container == "mp4" else "")]
    if opts.ai_disclosure:
        meta += ["-metadata", f"comment={AI_DISCLOSURE}", "-metadata", "aevex_ai_modified=true"]
    for k, val in opts.metadata.items():
        meta += ["-metadata", f"{k}={val}"]
    if audio_inputs and override_audio is None:
        meta += ["-map_metadata", "1"]

    video_args = [a for a in rv.args if a not in ("-movflags", "+faststart")]
    output_args = [*video_args, *audio_args, *meta, "-max_muxing_queue_size", "4096"]
    notes = rv.notes + audio_notes
    if tonemap:
        notes.append("HDR tone-mapped to SDR BT.709 (Hable)")
    return ExportPlan(rv, out_w, out_h, process_depth, encode_depth, tonemap, ",".join(filters), fps_mode,
                      output_args, audio_inputs, audio_maps, notes)


def open_encoder(plan: ExportPlan, out_path: Path, *, width: int, height: int, time_base, first_time: float,
                 timeline_origin: float = 0.0) -> FrameEncoder:
    return FrameEncoder(
        out_path,
        width=width,
        height=height,
        depth=plan.encode_depth,
        time_base=time_base,
        output_args=plan.output_args,
        input_offset=max(first_time - timeline_origin, 0.0),
        extra_inputs=plan.extra_inputs,
        extra_maps=plan.extra_maps,
        video_filter=plan.video_filter,
        fps_mode=plan.fps_mode,
        extra_outputs=plan.extra_outputs,
    )


def finalize_frame(plan: ExportPlan, img: np.ndarray, transfer: str | None) -> np.ndarray:
    if plan.tonemap:
        return tonemap_to_sdr(img, transfer or "smpte2084")
    if plan.encode_depth == 8 and img.dtype != np.uint8:
        return (img >> 8).astype(np.uint8)
    return img


def encode_frames(
    plan: ExportPlan,
    frames: Iterable[Frame],
    out_path: Path,
    *,
    info: MediaInfo,
    width: int,
    height: int,
    timeline_origin: float = 0.0,
    on_frame: Callable[[int], None] | None = None,
) -> int:
    """Encode an iterable of (possibly edited) frames using ``plan``. Returns frames written."""
    encoder: FrameEncoder | None = None
    transfer = info.video.color_transfer if info.video else None
    try:
        for fr in frames:
            if encoder is None:
                encoder = open_encoder(plan, out_path, width=width, height=height, time_base=fr.time_base,
                                       first_time=fr.time, timeline_origin=timeline_origin)
            encoder.write(finalize_frame(plan, fr.image, transfer), fr.pts)
            if on_frame:
                on_frame(encoder.frames_written)
        if encoder is None:
            raise ValueError("no frames to encode")
        encoder.close()
        return encoder.frames_written
    except BaseException:
        if encoder is not None:
            encoder.abort()
        raise


def transcode(
    source_path: Path,
    info: MediaInfo,
    opts: ExportOptions,
    out_path: Path,
    *,
    clip: tuple[float, float] | None = None,
    on_progress: Callable[[float], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[int, ExportPlan]:
    """Universal export through the frame pipeline (decode → [tonemap] → encode with audio)."""
    plan = plan_export(opts, info, source_path, clip=clip)
    dec = FrameDecoder(source_path, info, depth=plan.process_depth,
                       start_time=clip[0] if clip else None, end_time=clip[1] if clip else None)
    v = info.video
    assert v is not None
    duration = (clip[1] - clip[0]) if clip else (v.duration or info.duration or 0)
    expected = max(1, int(round(duration * (v.fps or 25)))) if duration else (v.nb_frames or 1)

    def frames() -> Iterator[Frame]:
        for fr in dec:
            if should_cancel and fr.index % 10 == 0 and should_cancel():
                dec.close()
                raise Cancelled()
            yield fr

    def tick(n: int) -> None:
        if on_progress and n % 5 == 0:
            on_progress(min(n / expected, 0.999))

    written = encode_frames(plan, frames(), out_path, info=info, width=dec.width,
                            height=dec.height, timeline_origin=clip[0] if clip else 0.0, on_frame=tick)
    if on_progress:
        on_progress(1.0)
    return written, plan
