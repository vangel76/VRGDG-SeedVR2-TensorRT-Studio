"""Upscale a video with NVIDIA RTX Video Super Resolution (Video Effects SDK via the nvidia-vfx wheel).

Everything runs in this one process: ffmpeg decodes rawvideo RGB, `nvvfx.VideoSuperRes` upscales on the GPU,
and an ffmpeg H.264 encoder (fed by a writer thread) writes the MP4. With `--batches-dir` the upscaled frames
are also saved as 21-frame `decoded_*.pt` batches in the TensorRT decoder layout (so post-only reprocess works),
and `--post <postprocess_tensor_video flags>` applies the Studio post effects to each batch in memory before
encoding, reusing the already decoded source frames as the color-correction reference.
"""

from __future__ import annotations

import argparse
import math
import queue
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

QUALITIES = ("BICUBIC", "LOW", "MEDIUM", "HIGH", "ULTRA")
MAX_SCALE = 4.0
# VSR writes garbage (sheared rows) when the output width is not a multiple of 8; height is free.
WIDTH_ALIGN = 8


def _ffmpeg() -> str:
    try:
        from seedvr_studio.media import _tool
        return _tool("ffmpeg")
    except Exception:
        return "ffmpeg"


def even(value: float) -> int:
    return max(2, int(round(value / 2)) * 2)


def align_width(value: int) -> int:
    return -(-value // WIDTH_ALIGN) * WIDTH_ALIGN


def plan_passes(src_w: int, src_h: int, dst_w: int, dst_h: int) -> list[tuple[int, int]]:
    """VSR runs up to 4x per pass; larger factors chain passes (each even-sized).

    Returns the requested sizes; callers align widths with `align_width` before configuring VSR."""
    scale = max(dst_w / src_w, dst_h / src_h)
    if scale <= MAX_SCALE:
        return [(dst_w, dst_h)]
    passes: list[tuple[int, int]] = []
    w, h = src_w, src_h
    while max(dst_w / w, dst_h / h) > MAX_SCALE:
        w, h = even(w * MAX_SCALE), even(h * MAX_SCALE)
        passes.append((w, h))
    passes.append((dst_w, dst_h))
    return passes


def read_exact(stream, size: int) -> bytes:
    """Pipes may return short reads; collect exactly `size` bytes or whatever remains at EOF."""
    parts: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        parts.append(chunk)
        remaining -= len(chunk)
    return b"".join(parts)


def frame_count(source: Path, fps: float) -> int:
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets,nb_frames,duration",
                            "-of", "default=nw=1", str(source)], capture_output=True, text=True)
    values: dict[str, str] = {}
    for line in probe.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value.strip()
    for key in ("nb_read_packets", "nb_frames"):
        if values.get(key, "").isdigit() and int(values[key]) > 0:
            return int(values[key])
    try:
        return max(1, int(round(float(values.get("duration", "0")) * fps)))
    except ValueError:
        return 0


class FrameWriter:
    """Feeds uint8 HWC frames to the ffmpeg encoder from a thread so x264 runs while the GPU works on the next batch."""

    def __init__(self, stdin) -> None:
        self.stdin = stdin
        self.error: BaseException | None = None
        self.queue: queue.Queue = queue.Queue(maxsize=3)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            frames = self.queue.get()
            if frames is None:
                return
            if self.error is not None:
                continue
            try:
                self.stdin.write(frames.tobytes())
            except (BrokenPipeError, OSError) as exc:
                self.error = exc

    def put(self, frames: torch.Tensor) -> None:
        """`frames` (T, 3, H, W) or (3, H, W) on any device, in [0, 1]."""
        if self.error is not None:
            raise RuntimeError(f"ffmpeg encoder stopped: {self.error}")
        if frames.dim() == 3:
            frames = frames.unsqueeze(0)
        self.queue.put((frames.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy())

    def close(self) -> None:
        self.queue.put(None)
        self.thread.join()
        self.stdin.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, help="MP4 to write")
    parser.add_argument("--batches-dir", type=Path, help="Also save decoded_NNN.pt batches here (needed for post-only reprocess)")
    parser.add_argument("--batch-frames", type=int, default=21)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--src-width", type=int, required=True)
    parser.add_argument("--src-height", type=int, required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--quality", choices=QUALITIES, default="ULTRA")
    parser.add_argument("--frames", type=int, default=0, help="Total frames (for progress); probed when 0")
    parser.add_argument("--post", nargs=argparse.REMAINDER, help="postprocess_tensor_video.py effect flags; must come last")
    args = parser.parse_args()
    if not args.output and not args.batches_dir:
        raise SystemExit("Give --output and/or --batches-dir")
    post = None
    if args.post:
        import postprocess_tensor_video as postprocess
        post = postprocess.build_parser().parse_args(args.post)
        if not postprocess.has_effects(post):
            post = None
        elif not args.batches_dir:
            raise SystemExit("--post needs --batches-dir")

    import nvvfx

    if args.width != align_width(args.width):
        print(f"Output width {args.width} is not a multiple of {WIDTH_ALIGN}; using {align_width(args.width)}", flush=True)
        args.width = align_width(args.width)
    total = args.frames or frame_count(args.source, args.fps)
    passes = plan_passes(args.src_width, args.src_height, args.width, args.height)
    print(f"RTX Video Super Resolution {args.quality}: {args.src_width}x{args.src_height} -> {args.width}x{args.height} in {len(passes)} pass(es) {passes}"
          + (" + post effects" if post else ""), flush=True)
    quality = getattr(nvvfx.effects.QualityLevel, args.quality)
    effects = []
    for out_w, out_h in passes:
        effect = nvvfx.VideoSuperRes(quality)
        effect.output_width, effect.output_height = align_width(out_w), out_h
        effect.load()
        effects.append(effect)

    decode = subprocess.Popen([_ffmpeg(), "-v", "error", "-i", str(args.source), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                              stdout=subprocess.PIPE, bufsize=0)
    assert decode.stdout is not None
    frame_bytes = args.src_width * args.src_height * 3
    encode = writer = None
    temp = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_name(args.output.stem + "_noaudio.mp4")
        encode = subprocess.Popen([_ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{args.width}x{args.height}", "-r", f"{args.fps:.9g}",
                                   "-i", "pipe:0", "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temp)],
                                  stdin=subprocess.PIPE, bufsize=0)
        assert encode.stdin is not None
        writer = FrameWriter(encode.stdin)
    if args.batches_dir:
        args.batches_dir.mkdir(parents=True, exist_ok=True)
    saver = ThreadPoolExecutor(max_workers=1)  # torch.save of a ~250 MB batch runs while the GPU continues
    save_future = None
    batches_written = 0
    pending: list[torch.Tensor] = []
    pending_source: list[torch.Tensor] = []
    post_cache: dict = {}

    def flush_batch(final: bool = False) -> None:
        nonlocal batches_written, pending, pending_source, save_future
        if not pending or (not final and len(pending) < args.batch_frames):
            return
        frames = torch.stack(pending[: args.batch_frames], dim=1).unsqueeze(0)  # (1, 3, T, H, W) in [0, 1], on the GPU
        sources = pending_source[: args.batch_frames]
        pending, pending_source = pending[args.batch_frames:], pending_source[args.batch_frames:]
        real = frames.shape[2]
        if real < args.batch_frames:  # pad like the TensorRT decoder so the post stage sees uniform batches
            frames = torch.cat([frames, frames[:, :, -1:].expand(-1, -1, args.batch_frames - real, -1, -1)], dim=2)
        frame_start = batches_written * args.batch_frames
        batches_written += 1
        raw = (frames * 2.0 - 1.0).to(torch.float16).cpu()
        if save_future is not None:
            save_future.result()  # keep at most one batch in flight
        save_future = saver.submit(torch.save, {"video": raw, "original_frames": real, "source": "rtx_vsr"},
                                   args.batches_dir / f"decoded_{batches_written:03d}.pt")
        if post is not None:
            reference = None
            if post.color_correction != "none":
                # Same frames ffmpeg would decode for --source, already in memory: upscale them as the color reference.
                src = torch.stack(sources).float().div_(127.5).sub_(1.0)
                reference = F.interpolate(src, size=(args.height, args.width), mode="bicubic", align_corners=False).clamp_(-1, 1)
                if reference.shape[0] < frames.shape[2]:
                    reference = torch.cat([reference, reference[-1:].expand(frames.shape[2] - reference.shape[0], -1, -1, -1)])
            frames = postprocess.apply_effects(post, frames, frame_start, post_cache, real, reference)
        if writer is not None:
            writer.put(frames[0, :, :real].permute(1, 0, 2, 3))

    done = 0
    try:
        while True:
            chunk = read_exact(decode.stdout, frame_bytes)
            if not chunk or len(chunk) < frame_bytes:
                break
            source_frame = torch.frombuffer(bytearray(chunk), dtype=torch.uint8).reshape(args.src_height, args.src_width, 3).permute(2, 0, 1).cuda()
            frame = source_frame.float().div_(255).contiguous()
            for effect in effects:
                frame = torch.from_dlpack(effect.run(frame).image).contiguous()
            if args.batches_dir:
                pending.append(frame.clamp(0, 1))
                if post is not None and post.color_correction != "none":
                    pending_source.append(source_frame)
                flush_batch()
            else:
                writer.put(frame)
            done += 1
            if done % 12 == 0 or done == total:
                print(f"RTX_PROGRESS {done}/{max(total, done)}", flush=True)
        while pending:
            flush_batch(final=True)
        if save_future is not None:
            save_future.result()
    finally:
        decode.stdout.close()
        decode.wait()
        saver.shutdown(wait=True)
        if writer is not None:
            writer.close()
        for effect in effects:
            effect.close()
    print(f"RTX_PROGRESS {done}/{done}", flush=True)
    if done == 0:
        print("No frames decoded from the source", file=sys.stderr)
        return 1
    if encode is not None:
        if encode.wait() or writer.error is not None:
            print(f"ffmpeg encoder failed {writer.error or ''}", file=sys.stderr)
            return 1
        mux = subprocess.run([_ffmpeg(), "-y", "-v", "error", "-i", str(temp), "-i", str(args.source), "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                              "-shortest", str(args.output)], capture_output=True, text=True)
        if mux.returncode:
            temp.replace(args.output)
        else:
            temp.unlink(missing_ok=True)
        print(f"Saved: {args.output} ({done} frames, {args.width}x{args.height} @ {args.fps:g} fps)")
    if args.batches_dir:
        print(f"Wrote {batches_written} batch file(s) with {done} frames to {args.batches_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
