"""Frame-exact decoding and encoding.

decode: ffmpeg (any codec, autorotate, deinterlace, colour-matrix aware RGB conversion)
        → rawvideo in NUT (carries per-frame pts) → NumPy
encode: NumPy → NUT rawvideo with original pts → ffmpeg encoder (any preset)

Every decoded frame maps 1:1 to an encoded frame (``-fps_mode passthrough``), so VFR timing is kept.
Timestamps are on the *normalized timeline*: seconds relative to the source's format start.
"""

from __future__ import annotations

import subprocess
import threading
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from aevex.core.config import get_settings
from aevex.services.media_ingestion.probe import MediaInfo
from aevex.services.transcoding.color import is_yuv, swscale_matrix, swscale_range

NUT_TIME_BASE = Fraction(1, 90000)


class DecodeError(RuntimeError):
    pass


class EncodeError(RuntimeError):
    pass


@dataclass
class Frame:
    index: int  # 0-based position within this decode
    pts: int  # in ``time_base`` units on the normalized timeline
    time: float  # seconds on the normalized timeline
    image: np.ndarray  # HxWx3 BGR, uint8 or uint16
    time_base: Fraction = NUT_TIME_BASE


class _StderrPump(threading.Thread):
    def __init__(self, stream):
        super().__init__(daemon=True)
        self.stream = stream
        self.lines: deque[str] = deque(maxlen=40)

    def run(self):
        for raw in iter(self.stream.readline, b""):
            self.lines.append(raw.decode(errors="replace").rstrip())

    def tail(self) -> str:
        return "\n".join(self.lines)


def even(x: float) -> int:
    return max(2, int(round(x / 2.0)) * 2)


def fit_size(w: int, h: int, max_side: int | None) -> tuple[int, int]:
    if not max_side or max(w, h) <= max_side:
        return w, h
    s = max_side / max(w, h)
    return even(w * s), even(h * s)


class FrameDecoder:
    """Iterate decoded frames with exact timestamps. Bounded memory: one frame at a time."""

    def __init__(
        self,
        path: str | Path,
        info: MediaInfo,
        *,
        depth: int | None = None,
        max_side: int | None = None,
        size: tuple[int, int] | None = None,
        square_pixels: bool = False,
        start_time: float | None = None,
        end_time: float | None = None,
        deinterlace: bool | None = None,
    ):
        if info.video is None:
            raise DecodeError("media has no video stream")
        v = info.video
        self.info = info
        self.depth = depth or (16 if v.bit_depth > 8 else 8)
        self.pix_fmt = "bgr48le" if self.depth == 16 else "bgr24"
        dw, dh = v.display_width, v.display_height
        if square_pixels and v.sar and v.sar not in ("1:1", "0:1"):
            try:
                n, d = (int(x) for x in v.sar.split(":"))
                dw = even(dw * n / d)
            except (ValueError, ZeroDivisionError):
                pass
        self.width, self.height = size if size else fit_size(dw, dh, max_side)
        self.start_time = start_time
        self.end_time = end_time
        self.deinterlace = v.interlaced if deinterlace is None else deinterlace
        self.path = Path(path)
        self._proc: subprocess.Popen | None = None
        self.time_base: Fraction = NUT_TIME_BASE

    def _command(self) -> list[str]:
        s = get_settings()
        v = self.info.video
        assert v is not None
        filters = []
        if self.deinterlace:
            filters.append("bwdif=mode=send_frame:deint=interlaced")
        scale = f"scale={self.width}:{self.height}:flags=bicubic+accurate_rnd+full_chroma_int"
        if is_yuv(v):
            scale += f":in_color_matrix={swscale_matrix(v)}:in_range={swscale_range(v)}"
        filters += [scale, "setsar=1", f"format={self.pix_fmt}"]
        cmd = [s.ffmpeg_bin, "-nostdin", "-v", "error", "-copyts", "-start_at_zero"]
        if self.start_time is not None and self.start_time > 0:
            cmd += ["-ss", f"{self.start_time:.6f}"]
        cmd += ["-i", str(self.path), "-map", f"0:{v.index}"]
        if self.end_time is not None:
            cmd += ["-to", f"{self.end_time:.6f}"]
        cmd += ["-vf", ",".join(filters), "-fps_mode", "passthrough", "-c:v", "rawvideo", "-f", "nut", "pipe:1"]
        return cmd

    def __iter__(self) -> Iterator[Frame]:
        cmd = self._command()
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        pump = _StderrPump(self._proc.stderr)
        pump.start()
        frame_bytes = self.width * self.height * 3 * (2 if self.depth == 16 else 1)
        dtype = np.dtype("<u2") if self.depth == 16 else np.uint8
        container = None
        idx = 0
        last_pts = None
        try:
            try:
                container = av.open(self._proc.stdout, format="nut", mode="r")
            except av.error.FFmpegError as exc:
                self._proc.wait()
                pump.join(timeout=2)
                raise DecodeError(f"decoder failed to start: {pump.tail() or exc}") from exc
            stream = container.streams.video[0]
            self.time_base = stream.time_base or NUT_TIME_BASE
            for packet in container.demux(stream):
                if packet.size == 0 or packet.pts is None:
                    continue
                buf = bytes(packet)
                if len(buf) != frame_bytes:
                    raise DecodeError(f"unexpected raw frame size {len(buf)} != {frame_bytes}")
                pts = int(packet.pts)
                if last_pts is not None and pts <= last_pts:
                    pts = last_pts + 1  # keep strictly increasing timestamps
                last_pts = pts
                img = np.frombuffer(buf, dtype=dtype).reshape(self.height, self.width, 3)
                yield Frame(index=idx, pts=pts, time=float(pts * self.time_base), image=img, time_base=self.time_base)
                idx += 1
        finally:
            if container is not None:
                container.close()
            if self._proc.poll() is None:
                self._proc.kill()
            rc = self._proc.wait()
            pump.join(timeout=2)
            if rc not in (0, -9) and idx == 0:
                raise DecodeError(f"ffmpeg decode failed: {pump.tail()}")

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait()


class FrameEncoder:
    """Stream frames (with their original pts) into an FFmpeg encoder process."""

    def __init__(
        self,
        out_path: str | Path,
        *,
        width: int,
        height: int,
        depth: int,
        time_base: Fraction,
        output_args: list[str],
        input_offset: float = 0.0,
        extra_inputs: list[list[str]] | None = None,
        extra_maps: list[str] | None = None,
        video_filter: str | None = None,
        fps_mode: str = "passthrough",
        extra_outputs: list[list[str]] | None = None,
    ):
        s = get_settings()
        self.width, self.height, self.depth = width, height, depth
        self.time_base = time_base
        pix_fmt = "bgr48le" if depth == 16 else "bgr24"
        cmd = [s.ffmpeg_bin, "-nostdin", "-v", "error", "-y"]
        if input_offset:
            cmd += ["-itsoffset", f"{input_offset:.6f}"]
        cmd += ["-f", "nut", "-i", "pipe:0"]
        for inp in extra_inputs or []:
            cmd += inp
        cmd += ["-map", "0:v:0"]
        for m in extra_maps or []:
            cmd += ["-map", m]
        if video_filter:
            cmd += ["-vf", video_filter]
        cmd += ["-fps_mode", fps_mode, *output_args, str(out_path)]
        for extra in extra_outputs or []:  # further outputs of the same frames (each carries its own -map/codec args)
            cmd += extra
        self.command = cmd
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self._pump = _StderrPump(self._proc.stderr)
        self._pump.start()
        self._container = av.open(self._proc.stdin, mode="w", format="nut")
        # The NUT muxer derives its time base from the declared rate; declaring 1/time_base keeps every pts exact.
        self._stream = self._container.add_stream("rawvideo", rate=Fraction(1, 1) / time_base)
        self._stream.width = width
        self._stream.height = height
        self._stream.pix_fmt = pix_fmt
        self._stream.time_base = time_base
        self._last_pts: int | None = None
        self.frames_written = 0
        self._closed = False

    def write(self, image: np.ndarray, pts: int) -> None:
        if image.shape[:2] != (self.height, self.width):
            raise EncodeError(f"frame size {image.shape[:2]} != encoder size {(self.height, self.width)}")
        want = np.dtype("<u2") if self.depth == 16 else np.uint8
        if image.dtype != want:
            raise EncodeError(f"frame dtype {image.dtype} != {want}")
        if self._last_pts is not None and pts <= self._last_pts:
            pts = self._last_pts + 1
        self._last_pts = pts
        pkt = av.Packet(np.ascontiguousarray(image).tobytes())
        pkt.stream = self._stream
        pkt.pts = pts
        pkt.dts = pts
        pkt.time_base = self.time_base
        try:
            self._container.mux(pkt)
        except (BrokenPipeError, av.error.FFmpegError) as exc:
            self._proc.wait()
            self._pump.join(timeout=2)
            raise EncodeError(f"encoder exited: {self._pump.tail() or exc}") from exc
        self.frames_written += 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._container.close()
        except Exception:
            pass
        try:
            self._proc.stdin.close()
        except Exception:
            pass
        rc = self._proc.wait()
        self._pump.join(timeout=5)
        if rc != 0:
            raise EncodeError(f"ffmpeg encode failed (rc={rc}): {self._pump.tail()}")

    def abort(self) -> None:
        self._closed = True
        try:
            self._proc.kill()
        finally:
            self._proc.wait()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self.close()
        else:
            self.abort()
