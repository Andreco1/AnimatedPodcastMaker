"""Video renderer: reads animation frames and pipes them through ffmpeg."""

import os
import subprocess
import cv2
import numpy as np


# State IDs
IDLE = 0
SPK1 = 1
SPK2 = 2


class RenderJob:
    """Thread-safe progress container polled by the GUI."""

    def __init__(self):
        self._cancel = False
        self.progress = 0.0   # 0.0 – 1.0
        self.status = "Starting..."
        self.done = False
        self.error = None

    def cancel(self):
        self._cancel = True


# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────

def render(job, anim_paths, segments, audio1, audio2, output_path,
           fps=24, start_offset=0.0, end_offset=None, crf=18):
    """
    Render the podcast video.

    anim_paths  : dict {0: idle_path, 1: spk1_path, 2: spk2_path}
    segments    : list of (start, end, state)  — from build_timeline()
    audio1/2    : paths to the two audio WAV files
    output_path : where to write the MP4
    start_offset / end_offset : clip to this time range (preview mode)
    """
    try:
        _render(job, anim_paths, segments, audio1, audio2, output_path,
                fps, start_offset, end_offset, crf)
    except Exception as exc:
        job.error = str(exc)
        job.status = f"Error: {exc}"
    finally:
        job.done = True


# ──────────────────────────────────────────────────────────────────────────────
# Internal implementation
# ──────────────────────────────────────────────────────────────────────────────

def _render(job, anim_paths, segments, audio1, audio2, output_path,
            fps, start_offset, end_offset, crf):

    # 1. Load animation frames into memory
    job.status = "Loading animations..."
    anim_frames = {}
    for sid, path in anim_paths.items():
        if job._cancel:
            return
        job.status = f"Loading {os.path.basename(path)}..."
        frames = _load_frames(path)
        if not frames:
            raise RuntimeError(f"Could not read frames from: {path}")
        anim_frames[sid] = frames

    # 2. Auto color-match idle image to video if idle source is a still image
    idle_path = anim_paths.get(IDLE, "")
    if _is_image(idle_path):
        job.status = "Matching idle image colors to video..."
        ref_frames = anim_frames.get(SPK1) or anim_frames.get(SPK2)
        if ref_frames:
            anim_frames[IDLE] = _match_colors(anim_frames[IDLE], ref_frames)

    # 3. Clip segments to the requested range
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

    # 4. Derive frame dimensions from first animation
    sample = next(iter(anim_frames.values()))[0]
    h, w = sample.shape[:2]

    total_frames = sum(max(1, round((e - s) * fps)) for s, e, _ in active)
    if total_frames == 0:
        raise RuntimeError("Zero frames to render.")

    # 5. Build ffmpeg command
    cmd = _build_ffmpeg_cmd(w, h, fps, audio1, audio2, output_path, s_off, e_off, crf)

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None

    # 6. Push frames
    frame_num = 0
    try:
        for seg_s, seg_e, state in active:
            if job._cancel:
                break

            frames = anim_frames[state]
            n_anim = len(frames)
            n_out = max(1, round((seg_e - seg_s) * fps))
            anim_pos = 0  # always restart animation at segment boundary

            for _ in range(n_out):
                if job._cancel:
                    break
                frame = frames[anim_pos % n_anim]
                anim_pos += 1
                try:
                    proc.stdin.write(frame.tobytes())
                except BrokenPipeError:
                    stderr = proc.stderr.read().decode(errors="replace")
                    raise RuntimeError(f"FFmpeg died unexpectedly:\n{stderr}")

                frame_num += 1
                job.progress = frame_num / total_frames
                if frame_num % fps == 0:
                    pct = job.progress * 100
                    job.status = (
                        f"Rendering… {frame_num}/{total_frames} frames "
                        f"({pct:.1f}%)"
                    )
    finally:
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
    job.status = "Done!"


def _build_ffmpeg_cmd(w, h, fps, audio1, audio2, output_path, s_off, e_off, crf):
    audio_dur = (e_off - s_off) if (e_off is not None) else None

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "bgr24",
        "-r", str(fps),
        "-i", "pipe:0",
    ]

    audio_index = 1
    audio_maps = []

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


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}


def _is_image(path):
    return os.path.splitext(path)[1].lower() in _IMAGE_EXTS


def _match_colors(source_frames, reference_frames):
    """
    Adjust source_frames so each BGR channel's mean and std match
    those of reference_frames (color transfer / histogram normalisation).
    """
    # Sample up to 60 reference frames to estimate color statistics
    sample = np.stack(reference_frames[:60]).astype(np.float32)
    ref_mean = sample.mean(axis=(0, 1, 2))   # shape (3,) — but we want per-channel
    ref_mean = sample.reshape(-1, 3).mean(axis=0)
    ref_std  = sample.reshape(-1, 3).std(axis=0) + 1e-6

    src_stack = np.stack(source_frames).astype(np.float32)
    src_mean  = src_stack.reshape(-1, 3).mean(axis=0)
    src_std   = src_stack.reshape(-1, 3).std(axis=0) + 1e-6

    corrected = []
    for frame in source_frames:
        f = frame.astype(np.float32)
        for c in range(3):
            f[..., c] = (f[..., c] - src_mean[c]) / src_std[c] * ref_std[c] + ref_mean[c]
        corrected.append(np.clip(f, 0, 255).astype(np.uint8))
    return corrected


def _load_frames(path):
    if _is_image(path):
        frame = cv2.imread(path, cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Could not read image: {path}")
        return [frame]
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames


def _safe_remove(path):
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError:
        pass
