"""Voice activity detection for podcast audio tracks."""

import numpy as np
import librosa
from scipy.ndimage import uniform_filter1d


def detect_speech(
    audio_path,
    threshold_db=-35.0,
    min_speech_s=0.15,
    min_silence_s=0.30,
):
    """
    Detect speech segments in an audio file using RMS energy.

    Returns:
        total_duration (float): seconds
        frame_times (np.ndarray): time of each analysis frame in seconds
        is_speaking (np.ndarray[bool]): True where speech is detected
    """
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    total_duration = len(y) / sr

    hop_length = int(0.01 * sr)   # 10 ms hop
    frame_length = int(0.02 * sr) # 20 ms frame

    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    db = librosa.amplitude_to_db(rms + 1e-10)

    # Smooth over 50 ms to reduce jitter
    smooth_frames = max(1, int(0.05 / 0.01))
    db = uniform_filter1d(db, size=smooth_frames)

    raw = db > threshold_db

    # Remove bursts shorter than min_speech_s
    raw = _filter_short(raw, True,  max(1, int(min_speech_s  / 0.01)))
    # Fill silences shorter than min_silence_s
    raw = _filter_short(raw, False, max(1, int(min_silence_s / 0.01)))

    frame_times = librosa.frames_to_time(
        np.arange(len(raw)), sr=sr, hop_length=hop_length
    )
    return float(total_duration), frame_times, raw


def auto_threshold(*audio_paths: str) -> float:
    """
    Compute an optimal speech threshold (dB) from one or more audio files
    using Otsu's method on the combined RMS energy histogram.
    """
    all_db: list[np.ndarray] = []
    for path in audio_paths:
        y, sr = librosa.load(path, sr=None, mono=True)
        hop_length = int(0.01 * sr)
        frame_length = int(0.02 * sr)
        rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
        all_db.append(librosa.amplitude_to_db(rms + 1e-10))

    db = np.concatenate(all_db)
    return float(_otsu_db(db))


def _otsu_db(db: np.ndarray) -> float:
    """Find the threshold that maximises inter-class variance (Otsu's method)."""
    lo, hi = db.min(), db.max()
    if hi == lo:
        return float(lo)

    # Quantise to 512 bins
    bins = 512
    counts, edges = np.histogram(db, bins=bins)
    total = counts.sum()
    centres = (edges[:-1] + edges[1:]) / 2

    total_sum = float(np.dot(counts, centres))
    weight_lo = sum_lo = 0.0
    best_var = -1.0
    best_t = float(lo)

    for i, cnt in enumerate(counts):
        weight_lo += cnt
        if weight_lo == 0:
            continue
        weight_hi = total - weight_lo
        if weight_hi == 0:
            break
        sum_lo += cnt * centres[i]
        mean_lo = sum_lo / weight_lo
        mean_hi = (total_sum - sum_lo) / weight_hi
        var = weight_lo * weight_hi * (mean_lo - mean_hi) ** 2
        if var > best_var:
            best_var = var
            best_t = float(centres[i])

    return best_t


def _filter_short(arr, value, min_frames):
    """Flip segments of `value` that are shorter than `min_frames`."""
    out = arr.copy()
    i = 0
    while i < len(arr):
        if arr[i] == value:
            j = i + 1
            while j < len(arr) and arr[j] == value:
                j += 1
            if j - i < min_frames:
                out[i:j] = not value
            i = j
        else:
            i += 1
    return out


def build_timeline(times1, speaking1, times2, speaking2, total_duration, priority=1):
    """
    Merge two per-speaker speech arrays into a single segment list.

    priority: which speaker wins when both are talking (1 or 2)

    Returns list of (start, end, state):
        state 0 = idle, 1 = speaker 1 talking, 2 = speaker 2 talking
    """
    dt = 0.01
    t = np.arange(0, total_duration + dt, dt)

    s1 = np.interp(t, times1, speaking1.astype(float)) > 0.5
    s2 = np.interp(t, times2, speaking2.astype(float)) > 0.5

    if priority == 1:
        state = np.where(s1, 1, np.where(s2, 2, 0))
    else:
        state = np.where(s2, 2, np.where(s1, 1, 0))

    segments = []
    if len(state) == 0:
        return segments

    cur = int(state[0])
    cur_start = float(t[0])

    for i in range(1, len(state)):
        if int(state[i]) != cur:
            segments.append((cur_start, float(t[i]), cur))
            cur = int(state[i])
            cur_start = float(t[i])

    segments.append((cur_start, float(total_duration), cur))
    return segments
