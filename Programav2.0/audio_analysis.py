"""Voice activity detection — pure Python (no numpy/scipy/librosa)."""

import math
import struct
import wave


# ── WAV loader ────────────────────────────────────────────────────────────────

def _load_wav_mono(path: str) -> tuple[list[float], int]:
    """Load a WAV file and return (mono float samples in [-1,1], sample_rate)."""
    with wave.open(path, "rb") as wf:
        nch   = wf.getnchannels()
        sw    = wf.getsampwidth()
        sr    = wf.getframerate()
        nf    = wf.getnframes()
        raw   = wf.readframes(nf)

    n_total = nf * nch
    if sw == 1:
        # 8-bit unsigned
        samples_raw = struct.unpack(f"{n_total}B", raw)
        samples = [(s - 128) / 128.0 for s in samples_raw]
    elif sw == 2:
        samples_raw = struct.unpack(f"<{n_total}h", raw)
        samples = [s / 32768.0 for s in samples_raw]
    elif sw == 3:
        # 24-bit — unpack manually
        samples = []
        for i in range(n_total):
            b0, b1, b2 = raw[i*3], raw[i*3+1], raw[i*3+2]
            val = (b2 << 16) | (b1 << 8) | b0
            if val >= 0x800000:
                val -= 0x1000000
            samples.append(val / 8388608.0)
    elif sw == 4:
        samples_raw = struct.unpack(f"<{n_total}i", raw)
        samples = [s / 2147483648.0 for s in samples_raw]
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")

    if nch == 1:
        return samples, sr

    # Mix down to mono by averaging channels
    mono = [
        sum(samples[i * nch:(i + 1) * nch]) / nch
        for i in range(nf)
    ]
    return mono, sr


# ── DSP helpers ───────────────────────────────────────────────────────────────

def _rms_frames(samples: list[float], frame_length: int, hop: int) -> list[float]:
    """Compute per-frame RMS amplitude."""
    result = []
    n = len(samples)
    i = 0
    while i < n:
        chunk = samples[i: i + frame_length]
        rms = math.sqrt(sum(s * s for s in chunk) / len(chunk)) if chunk else 0.0
        result.append(rms)
        i += hop
    return result


def _to_db(rms_list: list[float]) -> list[float]:
    return [20.0 * math.log10(max(r, 1e-10)) for r in rms_list]


def _moving_avg(data: list[float], size: int) -> list[float]:
    """Box-filter (uniform) smoothing."""
    if size <= 1:
        return data[:]
    half = size // 2
    n = len(data)
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(sum(data[lo:hi]) / (hi - lo))
    return out


def _frames_to_time(n: int, sr: int, hop: int) -> list[float]:
    return [i * hop / sr for i in range(n)]


def _filter_short(arr: list[bool], value: bool, min_frames: int) -> list[bool]:
    """Remove runs of `value` shorter than min_frames (flip them)."""
    out = list(arr)
    i = 0
    while i < len(arr):
        if arr[i] == value:
            j = i + 1
            while j < len(arr) and arr[j] == value:
                j += 1
            if j - i < min_frames:
                for k in range(i, j):
                    out[k] = not value
            i = j
        else:
            i += 1
    return out


# ── Public API ────────────────────────────────────────────────────────────────

def detect_speech(
    audio_path: str,
    threshold_db: float = -35.0,
    min_speech_s: float = 0.15,
    min_silence_s: float = 0.30,
) -> tuple[float, list[float], list[bool]]:
    """
    Detect speech segments in an audio file using RMS energy.

    Returns:
        total_duration (float)   : length in seconds
        frame_times (list[float]): time of each frame in seconds
        is_speaking (list[bool]) : True where speech detected
    """
    samples, sr = _load_wav_mono(audio_path)
    total_duration = len(samples) / sr

    hop   = max(1, int(0.01 * sr))   # 10 ms hop
    flen  = max(1, int(0.02 * sr))   # 20 ms frame

    rms  = _rms_frames(samples, flen, hop)
    db   = _to_db(rms)
    db   = _moving_avg(db, max(1, int(0.05 / 0.01)))  # 50 ms smooth

    raw  = [v > threshold_db for v in db]
    raw  = _filter_short(raw, True,  max(1, int(min_speech_s  / 0.01)))
    raw  = _filter_short(raw, False, max(1, int(min_silence_s / 0.01)))

    times = _frames_to_time(len(raw), sr, hop)
    return float(total_duration), times, raw


def auto_threshold(*audio_paths: str) -> float:
    """Estimate optimal speech threshold (dB) via Otsu's method."""
    all_db: list[float] = []
    for path in audio_paths:
        samples, sr = _load_wav_mono(path)
        hop  = max(1, int(0.01 * sr))
        flen = max(1, int(0.02 * sr))
        rms  = _rms_frames(samples, flen, hop)
        all_db.extend(_to_db(rms))
    return _otsu_db(all_db)


def _otsu_db(db: list[float]) -> float:
    """Otsu's threshold on dB values."""
    if not db:
        return -35.0
    lo, hi = min(db), max(db)
    if hi == lo:
        return lo

    bins   = 512
    step   = (hi - lo) / bins
    counts = [0] * bins
    centres = [lo + (i + 0.5) * step for i in range(bins)]

    for v in db:
        idx = min(int((v - lo) / step), bins - 1)
        counts[idx] += 1

    total      = len(db)
    total_sum  = sum(c * centres[i] for i, c in enumerate(counts))
    weight_lo  = 0.0
    sum_lo     = 0.0
    best_var   = -1.0
    best_t     = lo

    for i, cnt in enumerate(counts):
        weight_lo += cnt
        if weight_lo == 0:
            continue
        weight_hi = total - weight_lo
        if weight_hi == 0:
            break
        sum_lo   += cnt * centres[i]
        mean_lo   = sum_lo / weight_lo
        mean_hi   = (total_sum - sum_lo) / weight_hi
        var = weight_lo * weight_hi * (mean_lo - mean_hi) ** 2
        if var > best_var:
            best_var = var
            best_t   = centres[i]

    return best_t


def build_timeline(
    times1: list[float], speaking1: list[bool],
    times2: list[float], speaking2: list[bool],
    total_duration: float,
    priority: int = 1,
) -> list[tuple[float, float, int]]:
    """
    Merge two per-speaker speech arrays into a segment list.

    Returns list of (start, end, state):
        state 0 = idle, 1 = speaker 1 talking, 2 = speaker 2 talking
    """
    dt = 0.01
    n  = int(total_duration / dt) + 1
    t  = [i * dt for i in range(n)]

    def interp_bool(times: list[float], speaking: list[bool],
                    tgrid: list[float]) -> list[bool]:
        result = []
        ns = len(times)
        for tv in tgrid:
            if tv <= times[0]:
                result.append(speaking[0])
                continue
            if tv >= times[-1]:
                result.append(speaking[-1])
                continue
            lo2, hi2 = 0, ns - 1
            while lo2 < hi2 - 1:
                mid = (lo2 + hi2) // 2
                if times[mid] <= tv:
                    lo2 = mid
                else:
                    hi2 = mid
            t0, t1 = times[lo2], times[hi2]
            v0 = 1.0 if speaking[lo2] else 0.0
            v1 = 1.0 if speaking[hi2] else 0.0
            frac = (tv - t0) / (t1 - t0) if t1 != t0 else 0.0
            result.append((v0 + frac * (v1 - v0)) > 0.5)
        return result

    s1 = interp_bool(times1, speaking1, t)
    s2 = interp_bool(times2, speaking2, t)

    def get_state(a: bool, b: bool) -> int:
        if priority == 1:
            return 1 if a else (2 if b else 0)
        else:
            return 2 if b else (1 if a else 0)

    state = [get_state(a, b) for a, b in zip(s1, s2)]

    if not state:
        return []

    segments: list[tuple[float, float, int]] = []
    cur       = state[0]
    cur_start = t[0]

    for i in range(1, len(state)):
        if state[i] != cur:
            segments.append((cur_start, t[i], cur))
            cur       = state[i]
            cur_start = t[i]

    segments.append((cur_start, float(total_duration), cur))
    return segments
