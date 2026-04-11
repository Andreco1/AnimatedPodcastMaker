"""Video renderer — uses ffmpeg for decoding and encoding (no cv2/numpy).

Animations are streamed frame-by-frame via ffmpeg subprocesses opened on
demand (lazy). No frames are pre-loaded into RAM.  At loop end, the ffmpeg
process is restarted automatically so the animation repeats.
"""

import json
import os
import subprocess


IDLE = 0
SPK1 = 1
SPK2 = 2


class RenderJob:
    """Thread-safe progress container polled by the GUI."""

    def __init__(self):
        self._cancel = False
        self.progress = 0.0
        self.status   = "Starting..."
        self.done     = False
        self.error    = None

    def cancel(self):
        self._cancel = True


# ── Public entry point ────────────────────────────────────────────────────────

def render(job, anim_paths, segments, audio1, audio2, output_path,
           fps=24, start_offset=0.0, end_offset=None, crf=18):
    try:
        _render(job, anim_paths, segments, audio1, audio2, output_path,
                fps, start_offset, end_offset, crf)
    except Exception as exc:
        job.error  = str(exc)
        job.status = f"Error: {exc}"
    finally:
        job.done = True


# ── Animation stream (lazy, looping, zero RAM) ────────────────────────────────

class _AnimStream:
    """
    Wraps an animation file as an infinite looping frame stream.

    Frames are decoded on demand via ffmpeg. When the animation ends the
    ffmpeg process is restarted so the animation loops seamlessly.
    stderr is discarded (DEVNULL) to prevent pipe-buffer deadlocks on Windows.
    """

    def __init__(self, path: str, w: int, h: int):
        self.path       = path
        self.w          = w
        self.h          = h
        self.frame_size = w * h * 3
        self._proc: subprocess.Popen | None = None
        self._open()

    def _open(self):
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait()
            except OSError:
                pass
        self._proc = subprocess.Popen(
            [
                "ffmpeg", "-i", self.path,
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{self.w}x{self.h}",
                "-loglevel", "error",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,   # avoid stderr-buffer deadlock on Windows
        )

    def read_frame(self) -> bytes:
        """Return one raw BGR24 frame; restart animation at EOF."""
        buf       = bytearray()
        remaining = self.frame_size
        retries   = 0

        while remaining > 0:
            chunk = self._proc.stdout.read(remaining)
            if chunk:
                buf.extend(chunk)
                remaining -= len(chunk)
            else:
                # EOF — animation finished, loop back
                self._proc.wait()
                retries += 1
                if retries > 3:
                    raise RuntimeError(
                        f"Animation repeatedly produced no data: {self.path}"
                    )
                self._open()
                buf.clear()
                remaining = self.frame_size

        return bytes(buf)

    def close(self):
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait()
            except OSError:
                pass
            self._proc = None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_video_size(path: str) -> tuple[int, int]:
    """Return (width, height) using ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-print_format", "json",
            "-show_streams", "-select_streams", "v:0",
            path,
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}:\n{result.stderr}")
    data   = json.loads(result.stdout)
    stream = data["streams"][0]
    return int(stream["width"]), int(stream["height"])


def _build_ffmpeg_cmd(w, h, fps, audio1, audio2, output_path, s_off, e_off, crf):
    audio_dur = (e_off - s_off) if e_off is not None else None

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "bgr24",
        "-r", str(fps),
        "-i", "pipe:0",
    ]

    audio_index = 1
    audio_maps  = []

    for apath in (audio1, audio2):
        if not apath:
            continue
        if s_off:
            cmd += ["-ss", str(s_off)]
        cmd += ["-i", apath]
        if audio_dur:
            cmd += ["-t", str(audio_dur)]
        audio_maps.append(audio_index)
        audio_index += 1

    cmd += ["-map", "0:v"]

    if len(audio_maps) == 2:
        a, b = audio_maps
        cmd += [
            "-filter_complex",
            f"[{a}:a][{b}:a]amix=inputs=2:normalize=0[a]",
            "-map", "[a]",
        ]
    elif len(audio_maps) == 1:
        cmd += ["-map", f"{audio_maps[0]}:a"]

    cmd += [
        "-vcodec", "libx264",
        "-crf", str(crf),
        "-preset", "fast",
        "-pix_fmt", "yuv420p",
        "-shortest",
        output_path,
    ]
    return cmd


def _safe_remove(path):
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


# ── Internal render ───────────────────────────────────────────────────────────

def _render(job, anim_paths, segments, audio1, audio2, output_path,
            fps, start_offset, end_offset, crf):

    # 1. Canvas size from the first animation
    first_path = next(iter(anim_paths.values()))
    w, h = _get_video_size(first_path)
    w -= w % 2   # h264 requires even dimensions
    h -= h % 2

    # 2. Clip segments to the requested time range
    s_off = start_offset or 0.0
    e_off = end_offset

    active = []
    for seg_s, seg_e, state in segments:
        cs = max(seg_s, s_off)
        ce = min(seg_e, e_off) if e_off is not None else seg_e
        if cs < ce:
            active.append((cs, ce, state))

    if not active:
        raise RuntimeError("No segments fall within the specified time range.")

    total_frames = sum(max(1, round((e - s) * fps)) for s, e, _ in active)
    if total_frames == 0:
        raise RuntimeError("Zero frames to render.")

    # 3. Lazy stream cache — streams are opened only when first needed
    anim_streams: dict[int, _AnimStream] = {}

    def get_stream(sid: int) -> _AnimStream:
        if sid not in anim_streams:
            name = os.path.basename(anim_paths[sid])
            job.status = f"Opening {name}…"
            anim_streams[sid] = _AnimStream(anim_paths[sid], w, h)
        return anim_streams[sid]

    # 4. Spawn encoder ffmpeg
    cmd  = _build_ffmpeg_cmd(w, h, fps, audio1, audio2, output_path, s_off, e_off, crf)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    # 5. Push frames segment by segment
    frame_num = 0
    try:
        for seg_s, seg_e, state in active:
            if job._cancel:
                break

            stream = get_stream(state)
            n_out  = max(1, round((seg_e - seg_s) * fps))

            for _ in range(n_out):
                if job._cancel:
                    break

                frame = stream.read_frame()

                try:
                    proc.stdin.write(frame)
                except BrokenPipeError:
                    stderr = proc.stderr.read().decode(errors="replace")
                    raise RuntimeError(f"FFmpeg encoder died:\n{stderr}")

                frame_num += 1
                job.progress = frame_num / total_frames
                # Update status every second of output
                if frame_num % max(1, fps) == 0:
                    job.status = (
                        f"Rendering… {frame_num}/{total_frames} frames "
                        f"({job.progress * 100:.1f}%)"
                    )

    finally:
        for stream in anim_streams.values():
            stream.close()
        try:
            proc.stdin.close()
        except OSError:
            pass
        proc.wait()

    if job._cancel:
        _safe_remove(output_path)
        job.status = "Cancelled."
        return

    if proc.returncode != 0:
        stderr = proc.stderr.read().decode(errors="replace")
        raise RuntimeError(f"FFmpeg failed (code {proc.returncode}):\n{stderr}")

    job.progress = 1.0
    job.status   = "Done!"
