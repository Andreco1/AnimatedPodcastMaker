#!/usr/bin/env python3
"""
Podcast Animator
================
Genera un video combinando dos pistas de audio de podcast con animaciones
de personajes que se activan según el volumen de cada micrófono.

Dependencias:
    pip install numpy librosa moviepy Pillow tkinter

Para instalar ffmpeg (requerido por moviepy):
    - Windows: https://ffmpeg.org/download.html  (agregar al PATH)
    - macOS:   brew install ffmpeg
    - Linux:   sudo apt install ffmpeg
"""

import os
import sys
import json
import random
import tempfile
import threading
import time
import wave
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

# ── Verificar dependencias ──────────────────────────────────────────────────
MISSING = []
try:
    import numpy as np
except ImportError:
    MISSING.append("numpy")
try:
    import librosa
except ImportError:
    MISSING.append("librosa")
try:
    from moviepy.editor import (
        VideoFileClip, VideoClip, ImageSequenceClip, AudioFileClip,
        CompositeVideoClip, ImageClip, concatenate_videoclips
    )
    import moviepy.editor as mpy
except ImportError:
    MISSING.append("moviepy")
try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    MISSING.append("Pillow")

if MISSING:
    print(f"[ERROR] Faltan dependencias: {', '.join(MISSING)}")
    print(f"  Instálalas con: pip install {' '.join(MISSING)}")
    sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════
#  LÓGICA DE PROCESAMIENTO
# ═══════════════════════════════════════════════════════════════════════════

def load_audio_rms(audio_path: str, frame_rate: float = 30.0) -> np.ndarray:
    """
    Carga un archivo de audio y devuelve el RMS (volumen) por frame de video.
    Retorna un array de floats en [0, 1].
    """
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    hop_length = int(sr / frame_rate)
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    # Normalizar a [0, 1]
    max_rms = rms.max()
    if max_rms > 0:
        rms = rms / max_rms
    return rms


def _smooth_1d(arr: np.ndarray, window: int = 15) -> np.ndarray:
    """Simple moving-average smoothing (no scipy required)."""
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="same")


def remove_crosstalk(
    y1: np.ndarray,
    y2: np.ndarray,
    sr: int,
    threshold: float = 0.12,
    oversubtract: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reduce el crosstalk entre dos micrófonos grabados en la misma sala.

    Algoritmo mejorado:
      1. Detecta frames donde SOLO habla uno de los dos (RMS estricto).
      2. Estima H12 y H21 por mínimos cuadrados por bin de frecuencia
         (más robusto que la mediana de ratios).
      3. Aplica un filtro de Wiener en magnitud: la ganancia en cada bin/frame
         es G = S² / (S² + (H·bleed)²), que atenúa suavemente donde el bleed
         domina y preserva la señal donde la voz propia domina.
      4. Pasa de limpieza iterativo: la salida limpia de cada canal se usa
         para re-estimar el bleed del otro.

    Args:
        y1, y2       : arrays mono normalizados (float)
        sr           : sample rate común
        threshold    : umbral RMS normalizado para detectar habla (0-1)
        oversubtract : agresividad del filtro (1.0 = conservador, 2.0 = agresivo)
    Returns:
        (clean_y1, clean_y2)
    """
    n_fft = 2048
    hop   = n_fft // 4

    S1 = librosa.stft(y1, n_fft=n_fft, hop_length=hop)
    S2 = librosa.stft(y2, n_fft=n_fft, hop_length=hop)
    n_frames = min(S1.shape[1], S2.shape[1])
    S1, S2 = S1[:, :n_frames], S2[:, :n_frames]

    rms1 = librosa.feature.rms(y=y1, hop_length=hop)[0][:n_frames]
    rms2 = librosa.feature.rms(y=y2, hop_length=hop)[0][:n_frames]
    r1n  = rms1 / (rms1.max() + 1e-9)
    r2n  = rms2 / (rms2.max() + 1e-9)

    mag1, mag2 = np.abs(S1), np.abs(S2)

    # Frames "solo" con umbral estricto para estimación limpia
    only1 = (r1n > threshold) & (r2n < threshold * 0.3)
    only2 = (r2n > threshold) & (r1n < threshold * 0.3)

    # ── Estimación de H por mínimos cuadrados ────────────────────────────────
    # H12[f]: cuánto de mic1 se cuela en mic2 en la frecuencia f
    # H = Σ(|S_bleed| · |S_source|) / Σ(|S_source|²)  (solución LS sin bias de ratio)
    def ls_transfer(src_frames, dst_frames):
        num = np.sum(dst_frames * src_frames, axis=1)
        den = np.sum(src_frames ** 2, axis=1)
        H = num / (den + 1e-9)
        # Limitar a [0, 1]: el bleed nunca puede ser mayor que la fuente
        return np.clip(H, 0.0, 1.0)

    if only1.sum() >= 10:
        H12 = ls_transfer(mag1[:, only1], mag2[:, only1])
    else:
        H12 = np.zeros(S1.shape[0])

    if only2.sum() >= 10:
        H21 = ls_transfer(mag2[:, only2], mag1[:, only2])
    else:
        H21 = np.zeros(S1.shape[0])

    # Suavizar en frecuencia (ventana más amplia que antes)
    H12 = _smooth_1d(H12, window=31)[:, np.newaxis]
    H21 = _smooth_1d(H21, window=31)[:, np.newaxis]

    # ── Filtro de Wiener iterativo (2 pasadas) ───────────────────────────────
    # Ganancia de Wiener: G = signal² / (signal² + oversubtract·noise²)
    # donde noise = H · mag_otro_canal
    # Preserva la señal en bins donde la voz propia domina el bleed.
    def wiener_gain(signal_mag, bleed_est):
        sig2   = signal_mag ** 2
        noise2 = (oversubtract * bleed_est) ** 2
        return sig2 / (sig2 + noise2 + 1e-18)

    # Pasada 1
    bleed_in1 = H21 * mag2          # bleed estimado de char2 en mic1
    bleed_in2 = H12 * mag1          # bleed estimado de char1 en mic2
    G1 = wiener_gain(mag1, bleed_in1)
    G2 = wiener_gain(mag2, bleed_in2)
    clean_mag1 = mag1 * G1
    clean_mag2 = mag2 * G2

    # Pasada 2: re-estimar el bleed usando las magnitudes ya limpias
    bleed_in1b = H21 * clean_mag2
    bleed_in2b = H12 * clean_mag1
    G1b = wiener_gain(clean_mag1, bleed_in1b)
    G2b = wiener_gain(clean_mag2, bleed_in2b)
    clean_mag1 = clean_mag1 * G1b
    clean_mag2 = clean_mag2 * G2b

    # Reconstruir con la fase original (no alterada)
    S1_clean = clean_mag1 * np.exp(1j * np.angle(S1))
    S2_clean = clean_mag2 * np.exp(1j * np.angle(S2))

    y1_clean = librosa.istft(S1_clean, hop_length=hop, length=len(y1))
    y2_clean = librosa.istft(S2_clean, hop_length=hop, length=len(y2))
    return y1_clean, y2_clean


def _save_wav_temp(y: np.ndarray, sr: int) -> str:
    """Guarda un array float como WAV 16-bit en un archivo temporal. Retorna la ruta."""
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.close()
    data = np.clip(y, -1.0, 1.0)
    data_int = (data * 32767).astype(np.int16)
    with wave.open(tmp.name, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(data_int.tobytes())
    return tmp.name


def detect_speaking_segments(rms: np.ndarray, threshold: float) -> list[dict]:
    """
    Detecta segmentos donde el personaje habla (rms > threshold).
    Retorna lista de dicts con {start_frame, end_frame, animation_id (1-4)}.
    """
    segments = []
    speaking = False
    start = 0

    for i, val in enumerate(rms):
        if not speaking and val > threshold:
            speaking = True
            start = i
        elif speaking and val <= threshold:
            speaking = False
            segments.append({
                "start_frame": start,
                "end_frame": i,
                "animation_id": random.randint(1, 4)
            })

    # Cerrar segmento si el audio termina mientras habla
    if speaking:
        segments.append({
            "start_frame": start,
            "end_frame": len(rms) - 1,
            "animation_id": random.randint(1, 4)
        })

    return segments


def load_animation(source: str, anim_id: int, fps: float) -> VideoFileClip | ImageSequenceClip | None:
    """
    Carga una animación.
    source puede ser:
      - Ruta a un archivo de video (mp4, webm, etc.)
      - Ruta a una carpeta con frames (e.g. anim_1/, anim_2/)
      - Ruta a un archivo de video que contiene "_1", "_2", etc. en el nombre
    Busca la animación número anim_id.
    """
    path = Path(source)

    # Si source es un directorio, buscar sub-carpeta anim_{id} o frames directos
    if path.is_dir():
        # Buscar carpeta nombrada con el id
        for subdir in [path / f"anim_{anim_id}", path / str(anim_id), path / f"{anim_id}"]:
            if subdir.is_dir():
                frames = sorted(subdir.glob("*.png")) + sorted(subdir.glob("*.jpg"))
                if frames:
                    return ImageSequenceClip([str(f) for f in frames], fps=fps)
        # Buscar archivo de video con el id
        for ext in ["mp4", "webm", "mov", "avi"]:
            for pattern in [f"*_{anim_id}.{ext}", f"*{anim_id}*.{ext}", f"anim_{anim_id}.{ext}"]:
                matches = list(path.glob(pattern))
                if matches:
                    return VideoFileClip(str(matches[0]))

    # Si source es un archivo de video directamente
    elif path.is_file():
        return VideoFileClip(str(path))

    return None


def load_idle_image(source: str, character: str) -> Image.Image | None:
    """
    Carga la imagen idle (pose estática) de un personaje.
    Acepta:
      - Ruta directa a un archivo de imagen (png, jpg, jpeg, webp, bmp)
      - Carpeta con archivos idle.png/jpg o idle_{character}.png/jpg
    """
    path = Path(source)

    # Si es un archivo de imagen directamente, usarlo tal cual
    if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        return Image.open(path).convert("RGBA")

    search_dirs = [path] if path.is_dir() else [path.parent]
    for d in search_dirs:
        for name in [f"idle_{character}", "idle", "pose", "static"]:
            for ext in [".png", ".jpg", ".jpeg"]:
                f = d / (name + ext)
                if f.exists():
                    return Image.open(f).convert("RGBA")

    return None


_VIDEO_EXTS  = {".mp4", ".webm", ".mov", ".avi"}
_IMAGE_EXTS  = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def load_idle_clip(source: str, frame_size: tuple[int, int]) -> object:
    """
    Carga el clip de idle de un personaje. Soporta:
      - Archivo de video (.mp4, .mov, ...)  → VideoFileClip con loop natural
      - Archivo de imagen (.png, .jpg, ...) → ImageClip estático (frame invariante)
      - Carpeta → busca idle.mp4 / idle.png (en ese orden)
    Siempre retorna un objeto con .get_frame(t) y .duration.
    """
    path = Path(source)

    def _from_image(p):
        arr = np.array(Image.open(p).convert("RGB").resize(frame_size, Image.LANCZOS))
        return ImageClip(arr).set_duration(1e9)  # "infinito" para imágenes estáticas

    def _from_video(p):
        return VideoFileClip(str(p)).resize(frame_size)

    # Archivo directo
    if path.is_file():
        if path.suffix.lower() in _VIDEO_EXTS:
            return _from_video(path)
        if path.suffix.lower() in _IMAGE_EXTS:
            return _from_image(path)

    # Carpeta: buscar idle.mp4, luego idle.png (y variantes)
    if path.is_dir():
        for name in ["idle", "idle_char1", "idle_char2", "pose", "static"]:
            for ext in _VIDEO_EXTS:
                f = path / (name + ext)
                if f.exists():
                    return _from_video(f)
        for name in ["idle", "idle_char1", "idle_char2", "pose", "static"]:
            for ext in [".png", ".jpg", ".jpeg"]:
                f = path / (name + ext)
                if f.exists():
                    return _from_image(f)

    return None  # caller usará placeholder


def load_animation_clips(source: str, frame_size: tuple[int, int], fps: float) -> list:
    """
    Carga la lista de clips de animación para un personaje.
    Soporta:
      - Carpeta con anim_1.mp4, anim_2.mp4, ...
      - Carpeta con sub-carpetas anim_1/, anim_2/, ... (frames PNG/JPG)
      - Archivo de video único → lista de un elemento
    Retorna lista de VideoFileClip / ImageSequenceClip (ya redimensionados).
    """
    path = Path(source)
    clips = []

    if path.is_dir():
        # Buscar videos numerados anim_1.mp4 ... anim_9.mp4
        for i in range(1, 10):
            for ext in _VIDEO_EXTS:
                for pattern in [f"anim_{i}{ext}", f"{i}{ext}"]:
                    f = path / pattern
                    if f.exists():
                        clips.append(VideoFileClip(str(f)).resize(frame_size))
                        break
                else:
                    continue
                break

        # Si no hay videos, buscar carpetas de frames
        if not clips:
            for i in range(1, 10):
                for subname in [f"anim_{i}", str(i)]:
                    sub = path / subname
                    if sub.is_dir():
                        frames = sorted(sub.glob("*.png")) + sorted(sub.glob("*.jpg"))
                        if frames:
                            clips.append(
                                ImageSequenceClip([str(f) for f in frames], fps=fps).resize(frame_size)
                            )
                        break

    elif path.is_file() and path.suffix.lower() in _VIDEO_EXTS:
        clips.append(VideoFileClip(str(path)).resize(frame_size))

    return clips


def create_placeholder_image(width: int, height: int, color: tuple, label: str) -> Image.Image:
    """Crea una imagen de placeholder cuando no se encuentra recurso."""
    img = Image.new("RGBA", (width, height), color + (200,))
    draw = ImageDraw.Draw(img)
    draw.text((width // 2, height // 2), label, fill=(255, 255, 255, 255), anchor="mm")
    return img


def build_character_track(
    rms: np.ndarray,
    threshold: float,
    anim_source: str,
    idle_source: str,
    character_name: str,
    fps: float,
    frame_size: tuple[int, int],
    total_duration: float,
) -> list:
    """
    Construye la lista de clips para un personaje a lo largo del tiempo.
    Retorna una lista de (clip, start_time_seconds).

    Optimizaciones:
      - Cada animación se carga UNA SOLA VEZ y se reutiliza (cache por anim_id).
      - El loop de animaciones usa .loop(duration=d) en lugar de duplicar datos en RAM.
      - El array numpy del idle se comparte entre todos los clips de silencio.
    """
    segments = detect_speaking_segments(rms, threshold)
    total_frames = int(total_duration * fps)
    clips_with_times = []

    # Cargar imagen idle una sola vez y convertir a array numpy reutilizable
    idle_img = load_idle_image(idle_source, character_name)
    if idle_img is None:
        color = (80, 120, 200) if character_name == "char1" else (200, 80, 120)
        idle_img = create_placeholder_image(*frame_size, color, f"{character_name}\n(idle)")
    idle_img = idle_img.resize(frame_size, Image.LANCZOS)
    idle_arr = np.array(idle_img)  # reutilizado sin realocar

    # Cache de animaciones: cada anim_id se carga y redimensiona UNA sola vez
    anim_cache: dict[int, VideoFileClip | ImageSequenceClip | None] = {}

    def get_cached_anim(anim_id: int):
        if anim_id not in anim_cache:
            clip = load_animation(anim_source, anim_id, fps)
            if clip is not None:
                clip = clip.resize(frame_size)
            anim_cache[anim_id] = clip
        return anim_cache[anim_id]

    # Construir mapa frame_index -> animation_id
    anim_map: dict[int, int] = {}
    for seg in segments:
        for fi in range(seg["start_frame"], seg["end_frame"] + 1):
            anim_map[fi] = seg["animation_id"]

    # Agrupar frames consecutivos del mismo estado y construir clips
    i = 0
    while i < total_frames:
        anim_id = anim_map.get(i)

        if anim_id is None:
            # Silencio: avanzar hasta el próximo segmento de habla
            j = i
            while j < total_frames and anim_map.get(j) is None:
                j += 1
            duration = (j - i) / fps
            # ImageClip comparte idle_arr sin copiar datos extra
            clips_with_times.append((ImageClip(idle_arr).set_duration(duration), i / fps))
            i = j
        else:
            # Habla: avanzar hasta fin del segmento de este animation_id
            j = i
            while j < total_frames and anim_map.get(j) == anim_id:
                j += 1
            duration = (j - i) / fps

            base_clip = get_cached_anim(anim_id)
            if base_clip is not None:
                # .loop() usa time-remapping en lugar de duplicar frames en RAM
                if base_clip.duration < duration:
                    anim_clip = base_clip.loop(duration=duration)
                else:
                    anim_clip = base_clip.subclip(0, duration)
            else:
                color = (100, 180, 255) if character_name == "char1" else (255, 150, 100)
                ph = create_placeholder_image(*frame_size, color, f"{character_name}\nanim {anim_id}")
                anim_clip = ImageClip(np.array(ph)).set_duration(duration)

            clips_with_times.append((anim_clip, i / fps))
            i = j

    return clips_with_times


def build_single_track(
    rms1: np.ndarray,
    rms2: np.ndarray,
    threshold1: float,
    threshold2: float,
    anim_source1: str,
    anim_source2: str,
    idle_source1: str,
    idle_source2: str,
    fps: float,
    frame_size: tuple[int, int],
    total_duration: float,
) -> list:
    """
    Un solo video activo a la vez (frame completo):
      • char1 habla              → animación de char1
      • char2 habla (char1 no)   → animación de char2
      • ambos hablan             → animación de char1 (prioridad)
      • ninguno habla            → idle del último que habló (o char1 al inicio)

    Retorna lista de clips en orden cronológico (para concatenate_videoclips).
    """
    segs1 = detect_speaking_segments(rms1, threshold1)
    segs2 = detect_speaking_segments(rms2, threshold2)
    total_frames = int(total_duration * fps)

    anim_map1: dict[int, int] = {}
    for s in segs1:
        for fi in range(s["start_frame"], s["end_frame"] + 1):
            anim_map1[fi] = s["animation_id"]

    anim_map2: dict[int, int] = {}
    for s in segs2:
        for fi in range(s["start_frame"], s["end_frame"] + 1):
            anim_map2[fi] = s["animation_id"]

    # Cargar idles una sola vez
    idle_img1 = load_idle_image(idle_source1, "char1")
    if idle_img1 is None:
        idle_img1 = create_placeholder_image(*frame_size, (80, 120, 200), "char1\n(idle)")
    idle_arr1 = np.array(idle_img1.resize(frame_size, Image.LANCZOS))

    idle_img2 = load_idle_image(idle_source2, "char2")
    if idle_img2 is None:
        idle_img2 = create_placeholder_image(*frame_size, (200, 80, 120), "char2\n(idle)")
    idle_arr2 = np.array(idle_img2.resize(frame_size, Image.LANCZOS))

    cache1: dict[int, object] = {}
    cache2: dict[int, object] = {}

    def get_anim(cache, source, anim_id):
        if anim_id not in cache:
            clip = load_animation(source, anim_id, fps)
            cache[anim_id] = clip.resize(frame_size) if clip is not None else None
        return cache[anim_id]

    def make_clip(base, idle_arr, duration):
        if base is not None:
            return base.loop(duration=duration) if base.duration < duration else base.subclip(0, duration)
        return ImageClip(idle_arr).set_duration(duration)

    def ph_clip(character, anim_id, duration):
        color = (100, 180, 255) if character == "char1" else (255, 150, 100)
        arr = np.array(create_placeholder_image(*frame_size, color, f"{character}\nanim {anim_id}"))
        return ImageClip(arr).set_duration(duration)

    # Fronteras de todos los cambios de estado
    events = sorted(
        {0, total_frames} |
        {f for s in segs1 for f in (s["start_frame"], s["end_frame"] + 1)} |
        {f for s in segs2 for f in (s["start_frame"], s["end_frame"] + 1)}
    )

    result: list = []
    last_speaker: int = 1  # quién fue el último en hablar (1 o 2)

    for k in range(len(events) - 1):
        sf, ef = events[k], events[k + 1]
        if sf >= ef:
            continue
        duration = (ef - sf) / fps
        mid_f    = (sf + ef) // 2

        a1 = anim_map1.get(mid_f)
        a2 = anim_map2.get(mid_f)

        if a1 is not None:
            # char1 habla (prioridad sobre char2)
            last_speaker = 1
            base = get_anim(cache1, anim_source1, a1)
            clip = make_clip(base, idle_arr1, duration) if base is not None \
                   else ph_clip("char1", a1, duration)

        elif a2 is not None:
            # solo char2 habla
            last_speaker = 2
            base = get_anim(cache2, anim_source2, a2)
            clip = make_clip(base, idle_arr2, duration) if base is not None \
                   else ph_clip("char2", a2, duration)

        else:
            # silencio: idle del último que habló
            idle_arr = idle_arr1 if last_speaker == 1 else idle_arr2
            clip = ImageClip(idle_arr).set_duration(duration)

        result.append(clip)

    return result


def generate_video(config: dict, progress_callback=None, log_callback=None) -> str:
    """
    Función principal: procesa los audios y genera el video de salida.
    config = {
        "audio1": str,             # ruta audio personaje 1
        "audio2": str,             # ruta audio personaje 2
        "anim_source1": str,       # carpeta/video animaciones personaje 1
        "anim_source2": str,       # carpeta/video animaciones personaje 2
        "idle_source1": str,       # carpeta/imagen idle personaje 1
        "idle_source2": str,       # carpeta/imagen idle personaje 2
        "threshold1": float,       # threshold personaje 1 (0-1)
        "threshold2": float,       # threshold personaje 2 (0-1)
        "fps": float,
        "frame_width": int,
        "frame_height": int,
        "output_path": str,
        "background": str,         # ruta imagen de fondo (opcional, ignorado en modo make_frame)
        "remove_crosstalk": bool,  # True → limpiar bleed entre micrófonos
    }
    """
    def log(msg):
        if log_callback:
            log_callback(msg)
        print(msg)

    def prog(val, msg=""):
        if progress_callback:
            progress_callback(val, msg)

    fps    = config.get("fps", 30.0)
    out_w  = config.get("frame_width", 1280)
    out_h  = config.get("frame_height", 720)
    output = config.get("output_path", "output_podcast.mp4")

    temp_files: list[str] = []

    # ── 1. Eliminación de crosstalk (opcional) ──────────────────────────────
    if config.get("remove_crosstalk", False):
        log("🎙️ Analizando y eliminando crosstalk entre micrófonos...")
        prog(3, "Eliminando crosstalk")
        y1_raw, sr1 = librosa.load(config["audio1"], sr=None, mono=True)
        y2_raw, sr2 = librosa.load(config["audio2"], sr=None, mono=True)
        # Normalizar sample rate si difieren
        if sr1 != sr2:
            y2_raw = librosa.resample(y2_raw, orig_sr=sr2, target_sr=sr1)
            sr2 = sr1
        y1_clean, y2_clean = remove_crosstalk(
            y1_raw, y2_raw, sr1,
            threshold=config.get("threshold1", 0.10),
        )
        audio1_path = _save_wav_temp(y1_clean, sr1)
        audio2_path = _save_wav_temp(y2_clean, sr2)
        temp_files.extend([audio1_path, audio2_path])
        log("   ✓ Crosstalk reducido.")
    else:
        audio1_path = config["audio1"]
        audio2_path = config["audio2"]

    # ── 2. Cargar RMS (para detección de habla) ─────────────────────────────
    log("⏳ Cargando audio del personaje 1...")
    prog(8, "Cargando audio 1")
    rms1 = load_audio_rms(audio1_path, fps)

    log("⏳ Cargando audio del personaje 2...")
    prog(15, "Cargando audio 2")
    rms2 = load_audio_rms(audio2_path, fps)

    total_frames = max(len(rms1), len(rms2))
    total_duration = total_frames / fps
    log(f"ℹ️  Duración total: {total_duration:.1f}s ({total_frames} frames @ {fps}fps)")

    if len(rms1) < total_frames:
        rms1 = np.pad(rms1, (0, total_frames - len(rms1)))
    if len(rms2) < total_frames:
        rms2 = np.pad(rms2, (0, total_frames - len(rms2)))

    # ── 3. Construir clips de personajes ────────────────────────────────────
    th1 = config.get("threshold1", 0.1)
    th2 = config.get("threshold2", 0.1)
    src1_anim  = config["anim_source1"]
    src2_anim  = config["anim_source2"]
    src1_idle  = config.get("idle_source1", src1_anim)
    src2_idle  = config.get("idle_source2", src2_anim)

    # ── Un solo personaje visible a la vez, frame completo ───────────────────
    log("🎭 Cargando clips de personajes...")
    prog(20, "Cargando clips")

    frame_size = (out_w, out_h)
    _black = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    def _black_clip():
        return ImageClip(_black).set_duration(1e9)

    # Idle clips — primero intenta el path de idle explícito;
    # si falla, intenta el path de animaciones; si falla, pantalla negra.
    def _load_idle_with_fallback(idle_src, anim_src, label):
        clip = load_idle_clip(idle_src, frame_size)
        if clip is None and idle_src != anim_src:
            clip = load_idle_clip(anim_src, frame_size)
        if clip is None:
            log(f"⚠️  No se encontró idle para {label}, usando pantalla negra.")
            clip = _black_clip()
        return clip

    idle1 = _load_idle_with_fallback(src1_idle, src1_anim, "personaje 1")
    idle2 = _load_idle_with_fallback(src2_idle, src2_anim, "personaje 2")

    # Listas de animaciones para selección aleatoria
    anims1 = load_animation_clips(src1_anim, frame_size, fps)
    anims2 = load_animation_clips(src2_anim, frame_size, fps)
    if not anims1:
        log("⚠️  No se encontraron animaciones para personaje 1, usando idle.")
        anims1 = [idle1]
    if not anims2:
        log("⚠️  No se encontraron animaciones para personaje 2, usando idle.")
        anims2 = [idle2]

    # ── Array de estados por frame (igual que el archivo de referencia) ───────
    log("🎭 Construyendo estados por frame...")
    prog(35, "Calculando estados")

    switch_interval  = int(fps)           # cambiar animación aleatoria cada ~1 s
    total_frames_n   = int(total_duration * fps)
    current_anim1    = random.choice(anims1)
    current_anim2    = random.choice(anims2)
    anim1_start      = 0
    anim2_start      = 0
    idle_start       = 0
    prev_mode        = None

    # states[i] = (clip, start_frame)
    states: list[tuple] = []

    for i in range(total_frames_n):
        v1 = float(rms1[i]) if i < len(rms1) else 0.0
        v2 = float(rms2[i]) if i < len(rms2) else 0.0

        if v1 > th1 and v2 <= th2:
            if i % switch_interval == 0:
                current_anim1 = random.choice(anims1)
                anim1_start   = i
            elif prev_mode != "char1":
                anim1_start   = i
            states.append((current_anim1, anim1_start))
            prev_mode = "char1"

        elif v2 > th2:
            if i % switch_interval == 0:
                current_anim2 = random.choice(anims2)
                anim2_start   = i
            elif prev_mode != "char2":
                anim2_start   = i
            states.append((current_anim2, anim2_start))
            prev_mode = "char2"

        else:
            if prev_mode != "idle":
                idle_start = i
            idle_clip = idle2 if prev_mode == "char2" else idle1
            states.append((idle_clip, idle_start))
            prev_mode = "idle"

    # ── make_frame: genera cada frame a partir del estado pre-calculado ───────
    def make_frame(t):
        idx = int(t * fps)
        if idx >= len(states):
            return _black
        clip, start_f = states[idx]
        elapsed = (idx - start_f) / fps
        local_t = elapsed % clip.duration
        frame   = clip.get_frame(local_t)
        return frame[:, :, :3] if frame.ndim == 3 and frame.shape[2] == 4 else frame

    log("🎬 Generando video frame a frame...")
    prog(55, "Generando video")
    final_video = VideoClip(make_frame, duration=total_duration)

    # ── Audio ────────────────────────────────────────────────────────────────
    log("🔊 Agregando audio...")
    prog(80, "Mezclando audio")
    audio1 = AudioFileClip(audio1_path)
    audio2 = AudioFileClip(audio2_path)
    final_video = final_video.set_audio(mpy.CompositeAudioClip([audio1, audio2]))

    # ── Exportar ─────────────────────────────────────────────────────────────
    log(f"💾 Exportando a {output} ...")
    prog(85, "Exportando video")
    final_video.write_videofile(
        output,
        fps=fps,
        codec="libx264",
        audio_codec="aac",
        threads=4,
        preset="ultrafast",
        logger=None,
    )

    # ── Limpieza ──────────────────────────────────────────────────────────────
    try:
        final_video.close()
        audio1.close()
        audio2.close()
    except Exception:
        pass

    for tf in temp_files:
        try:
            os.unlink(tf)
        except Exception:
            pass

    prog(100, "¡Listo!")
    log(f"✅ Video generado: {output}")
    return output


# ═══════════════════════════════════════════════════════════════════════════
#  INTERFAZ GRÁFICA
# ═══════════════════════════════════════════════════════════════════════════

class PodcastAnimatorApp(tk.Tk):
    CONFIG_FILE = Path.home() / ".podcast_animator_config.json"

    def __init__(self):
        super().__init__()
        self.title("🎙️ Podcast Animator")
        self.resizable(True, True)
        self.minsize(700, 800)

        # Variables
        self.audio1_var       = tk.StringVar()
        self.audio2_var       = tk.StringVar()
        self.anim_source1_var = tk.StringVar()
        self.anim_source2_var = tk.StringVar()
        self.idle_source1_var = tk.StringVar()
        self.idle_source2_var = tk.StringVar()
        self.threshold1_var   = tk.DoubleVar(value=0.10)
        self.threshold2_var   = tk.DoubleVar(value=0.10)
        self.fps_var          = tk.DoubleVar(value=30.0)
        self.width_var        = tk.IntVar(value=1280)
        self.height_var       = tk.IntVar(value=720)
        self.output_var            = tk.StringVar(value="output_podcast.mp4")
        self.background_var        = tk.StringVar()
        self.remove_crosstalk_var  = tk.BooleanVar(value=False)

        self._build_ui()
        self._load_config()

    # ── UI ──────────────────────────────────────────────────────────────────

    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}
        style = ttk.Style(self)
        style.theme_use("clam")

        # Notebook (pestañas)
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=10, pady=10)

        tab_chars  = ttk.Frame(nb)
        tab_video  = ttk.Frame(nb)
        tab_output = ttk.Frame(nb)
        nb.add(tab_chars,  text="  🎭 Personajes  ")
        nb.add(tab_video,  text="  🎬 Video  ")
        nb.add(tab_output, text="  📂 Salida  ")

        # ── Pestaña Personajes ──
        for idx, (char_label, audio_var, anim_var, idle_var, thresh_var) in enumerate([
            ("Personaje 1", self.audio1_var, self.anim_source1_var, self.idle_source1_var, self.threshold1_var),
            ("Personaje 2", self.audio2_var, self.anim_source2_var, self.idle_source2_var, self.threshold2_var),
        ]):
            frame = ttk.LabelFrame(tab_chars, text=f"  {char_label}  ", padding=10)
            frame.pack(fill="x", padx=12, pady=8)

            # Audio
            ttk.Label(frame, text="Audio (.wav / .mp3 / .flac):").grid(row=0, column=0, sticky="w", **pad)
            ttk.Entry(frame, textvariable=audio_var, width=48).grid(row=0, column=1, sticky="ew", **pad)
            ttk.Button(frame, text="📂", width=3,
                       command=lambda v=audio_var: self._browse_file(v, audio=True)
                       ).grid(row=0, column=2, **pad)

            # Animaciones
            ttk.Label(frame, text="Animaciones (carpeta o video):").grid(row=1, column=0, sticky="w", **pad)
            ttk.Entry(frame, textvariable=anim_var, width=48).grid(row=1, column=1, sticky="ew", **pad)
            ttk.Button(frame, text="📂", width=3,
                       command=lambda v=anim_var: self._browse_dir_or_file(v)
                       ).grid(row=1, column=2, **pad)

            # Idle
            ttk.Label(frame, text="Imagen idle (carpeta, imagen o video):").grid(row=2, column=0, sticky="w", **pad)
            ttk.Entry(frame, textvariable=idle_var, width=48).grid(row=2, column=1, sticky="ew", **pad)
            ttk.Button(frame, text="📂", width=3,
                       command=lambda v=idle_var: self._browse_idle(v)
                       ).grid(row=2, column=2, **pad)

            # Threshold
            thresh_row = ttk.Frame(frame)
            thresh_row.grid(row=3, column=0, columnspan=3, sticky="ew", **pad)
            ttk.Label(thresh_row, text="Threshold de activación:").pack(side="left")
            ttk.Scale(thresh_row, from_=0.01, to=0.5, variable=thresh_var,
                      orient="horizontal", length=260).pack(side="left", padx=6)
            ttk.Label(thresh_row, textvariable=tk.StringVar()).pack(side="left")
            # Mostrar valor en tiempo real
            val_label = ttk.Label(thresh_row, text=f"{thresh_var.get():.2f}")
            val_label.pack(side="left")
            thresh_var.trace_add("write", lambda *a, lbl=val_label, v=thresh_var:
                                 lbl.config(text=f"{v.get():.2f}"))

            frame.columnconfigure(1, weight=1)

        # Botón para intercambiar personajes
        ttk.Button(tab_chars, text="🔄 Intercambiar personaje 1 ↔ 2",
                   command=self._swap_characters).pack(pady=(0, 4))

        # Ayuda sobre estructura de animaciones
        help_txt = (
            "ℹ️  Estructura de archivos:\n"
            "  Animaciones → carpeta con anim_1.mp4, anim_2.mp4 ...  (se eligen al azar cada ~1 s)\n"
            "              → o carpeta con sub-carpetas anim_1/, anim_2/ ... (frames PNG/JPG)\n"
            "              → o un archivo de video único\n"
            "  Idle        → idle.mp4 / idle.png dentro de la carpeta, o un archivo directo\n"
            "  Modo overlay: un personaje visible a la vez; idle = idle del último que habló"
        )
        ttk.Label(tab_chars, text=help_txt, foreground="#555",
                  justify="left", wraplength=620).pack(padx=14, pady=6, anchor="w")

        # ── Pestaña Video ──
        vf = ttk.LabelFrame(tab_video, text="  Configuración de video  ", padding=12)
        vf.pack(fill="x", padx=12, pady=12)

        ttk.Label(vf, text="FPS:").grid(row=0, column=0, sticky="w", **pad)
        ttk.Spinbox(vf, from_=12, to=60, textvariable=self.fps_var, width=8).grid(row=0, column=1, sticky="w", **pad)

        ttk.Label(vf, text="Resolución (ancho x alto):").grid(row=1, column=0, sticky="w", **pad)
        res_f = ttk.Frame(vf)
        res_f.grid(row=1, column=1, sticky="w")
        ttk.Spinbox(res_f, from_=320, to=3840, textvariable=self.width_var, width=7).pack(side="left")
        ttk.Label(res_f, text=" × ").pack(side="left")
        ttk.Spinbox(res_f, from_=240, to=2160, textvariable=self.height_var, width=7).pack(side="left")

        ttk.Label(vf, text="Imagen de fondo (opcional):").grid(row=2, column=0, sticky="w", **pad)
        ttk.Entry(vf, textvariable=self.background_var, width=44).grid(row=2, column=1, sticky="ew", **pad)
        ttk.Button(vf, text="📂", width=3,
                   command=lambda: self._browse_file(self.background_var, audio=False)
                   ).grid(row=2, column=2, **pad)

        # Procesamiento de audio
        af = ttk.LabelFrame(tab_video, text="  Procesamiento de audio  ", padding=12)
        af.pack(fill="x", padx=12, pady=(0, 12))
        ttk.Checkbutton(
            af,
            text="Eliminar crosstalk / eco entre micrófonos\n"
                 "    (usa las ondas de ambos canales para detectar y restar el bleed)",
            variable=self.remove_crosstalk_var,
            onvalue=True, offvalue=False,
        ).pack(anchor="w")

        vf.columnconfigure(1, weight=1)

        # ── Pestaña Salida ──
        of = ttk.LabelFrame(tab_output, text="  Archivo de salida  ", padding=12)
        of.pack(fill="x", padx=12, pady=12)

        ttk.Label(of, text="Guardar como:").grid(row=0, column=0, sticky="w", **pad)
        ttk.Entry(of, textvariable=self.output_var, width=50).grid(row=0, column=1, sticky="ew", **pad)
        ttk.Button(of, text="📂", width=3,
                   command=self._browse_output).grid(row=0, column=2, **pad)
        of.columnconfigure(1, weight=1)

        # ── Botones y log ──
        btn_frame = ttk.Frame(self)
        btn_frame.pack(fill="x", padx=12, pady=6)
        ttk.Button(btn_frame, text="💾 Guardar configuración", command=self._save_config).pack(side="left", padx=4)
        self.gen_btn = ttk.Button(btn_frame, text="▶  Generar video", command=self._start_generation,
                                  style="Accent.TButton")
        self.gen_btn.pack(side="right", padx=4, ipadx=8)

        # Progreso
        prog_frame = ttk.Frame(self)
        prog_frame.pack(fill="x", padx=12)
        self.progress_var = tk.DoubleVar(value=0)
        self.prog_bar = ttk.Progressbar(prog_frame, variable=self.progress_var, maximum=100)
        self.prog_bar.pack(fill="x")
        self.prog_label = ttk.Label(prog_frame, text="")
        self.prog_label.pack(side="left", anchor="w")
        self.timer_label = ttk.Label(prog_frame, text="", foreground="#888")
        self.timer_label.pack(side="right", anchor="e", padx=4)

        # Log
        log_frame = ttk.LabelFrame(self, text="  Log  ", padding=6)
        log_frame.pack(fill="both", expand=True, padx=12, pady=8)
        self.log_text = tk.Text(log_frame, height=10, state="disabled",
                                font=("Courier", 10), bg="#1e1e1e", fg="#d4d4d4",
                                insertbackground="white", relief="flat")
        scrollbar = ttk.Scrollbar(log_frame, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.log_text.pack(fill="both", expand=True)

    # ── Helpers de UI ───────────────────────────────────────────────────────

    def _swap_characters(self):
        """Intercambia todos los ajustes de Personaje 1 y Personaje 2."""
        for var_a, var_b in [
            (self.audio1_var,       self.audio2_var),
            (self.anim_source1_var, self.anim_source2_var),
            (self.idle_source1_var, self.idle_source2_var),
            (self.threshold1_var,   self.threshold2_var),
        ]:
            a, b = var_a.get(), var_b.get()
            var_a.set(b)
            var_b.set(a)

    def _browse_file(self, var: tk.StringVar, audio: bool = True):
        if audio:
            filetypes = [("Audio", "*.wav *.mp3 *.flac *.ogg *.aac *.m4a"), ("Todos", "*.*")]
        else:
            filetypes = [("Imagen", "*.png *.jpg *.jpeg *.webp *.bmp"), ("Todos", "*.*")]
        path = filedialog.askopenfilename(filetypes=filetypes)
        if path:
            var.set(path)

    def _browse_dir_or_file(self, var: tk.StringVar):
        """Para animaciones: carpeta o archivo de video."""
        choice = messagebox.askquestion(
            "Tipo de recurso",
            "¿Seleccionar una CARPETA?\n\n(No = seleccionar un archivo de video)"
        )
        if choice == "yes":
            path = filedialog.askdirectory()
        else:
            path = filedialog.askopenfilename(
                filetypes=[("Video", "*.mp4 *.webm *.mov *.avi"), ("Todos", "*.*")]
            )
        if path:
            var.set(path)

    def _browse_idle(self, var: tk.StringVar):
        """Para idle: carpeta, archivo de video o archivo de imagen."""
        win = tk.Toplevel(self)
        win.title("Tipo de recurso idle")
        win.resizable(False, False)
        win.grab_set()
        chosen = tk.StringVar(value="")

        ttk.Label(win, text="¿Qué tipo de recurso idle quieres seleccionar?",
                  padding=(12, 10)).pack()

        def pick(kind):
            win.destroy()
            chosen.set(kind)

        btn_frame = ttk.Frame(win, padding=(12, 6, 12, 12))
        btn_frame.pack()
        ttk.Button(btn_frame, text="📁  Carpeta",       width=20, command=lambda: pick("dir")).pack(pady=3)
        ttk.Button(btn_frame, text="🖼️  Imagen (png/jpg)", width=20, command=lambda: pick("image")).pack(pady=3)
        ttk.Button(btn_frame, text="🎬  Video",          width=20, command=lambda: pick("video")).pack(pady=3)
        ttk.Button(btn_frame, text="Cancelar",           width=20, command=lambda: pick("")).pack(pady=3)

        self.wait_window(win)

        kind = chosen.get()
        if kind == "dir":
            path = filedialog.askdirectory()
        elif kind == "image":
            path = filedialog.askopenfilename(
                filetypes=[("Imagen", "*.png *.jpg *.jpeg *.webp *.bmp"), ("Todos", "*.*")]
            )
        elif kind == "video":
            path = filedialog.askopenfilename(
                filetypes=[("Video", "*.mp4 *.webm *.mov *.avi"), ("Todos", "*.*")]
            )
        else:
            return
        if path:
            var.set(path)

    def _browse_output(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".mp4",
            filetypes=[("MP4", "*.mp4"), ("Todos", "*.*")]
        )
        if path:
            self.output_var.set(path)

    def _log(self, msg: str):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _update_progress(self, val: float, msg: str = ""):
        self.progress_var.set(val)
        self.prog_label.config(text=msg)
        self.update_idletasks()

    def _start_timer(self):
        self._timer_start = time.time()
        self._timer_id    = None
        self._tick_timer()

    def _tick_timer(self):
        elapsed = int(time.time() - self._timer_start)
        h, rem  = divmod(elapsed, 3600)
        m, s    = divmod(rem, 60)
        if h:
            txt = f"⏱ {h}h {m:02d}m {s:02d}s"
        elif m:
            txt = f"⏱ {m}m {s:02d}s"
        else:
            txt = f"⏱ {s}s"
        self.timer_label.config(text=txt)
        self._timer_id = self.after(1000, self._tick_timer)

    def _stop_timer(self):
        if self._timer_id is not None:
            self.after_cancel(self._timer_id)
            self._timer_id = None

    # ── Configuración ───────────────────────────────────────────────────────

    def _build_config(self) -> dict:
        return {
            "audio1":            self.audio1_var.get(),
            "audio2":            self.audio2_var.get(),
            "anim_source1":      self.anim_source1_var.get(),
            "anim_source2":      self.anim_source2_var.get(),
            "idle_source1":      self.idle_source1_var.get() or self.anim_source1_var.get(),
            "idle_source2":      self.idle_source2_var.get() or self.anim_source2_var.get(),
            "threshold1":        self.threshold1_var.get(),
            "threshold2":        self.threshold2_var.get(),
            "fps":               self.fps_var.get(),
            "frame_width":       self.width_var.get(),
            "frame_height":      self.height_var.get(),
            "output_path":       self.output_var.get(),
            "background":        self.background_var.get(),
            "remove_crosstalk":  self.remove_crosstalk_var.get(),
        }

    def _save_config(self):
        try:
            with open(self.CONFIG_FILE, "w") as f:
                json.dump(self._build_config(), f, indent=2)
            self._log(f"✅ Configuración guardada en {self.CONFIG_FILE}")
        except Exception as e:
            self._log(f"❌ Error guardando config: {e}")

    def _load_config(self):
        if not self.CONFIG_FILE.exists():
            return
        try:
            with open(self.CONFIG_FILE) as f:
                cfg = json.load(f)
            self.audio1_var.set(cfg.get("audio1", ""))
            self.audio2_var.set(cfg.get("audio2", ""))
            self.anim_source1_var.set(cfg.get("anim_source1", ""))
            self.anim_source2_var.set(cfg.get("anim_source2", ""))
            self.idle_source1_var.set(cfg.get("idle_source1", ""))
            self.idle_source2_var.set(cfg.get("idle_source2", ""))
            self.threshold1_var.set(cfg.get("threshold1", 0.10))
            self.threshold2_var.set(cfg.get("threshold2", 0.10))
            self.fps_var.set(cfg.get("fps", 30.0))
            self.width_var.set(cfg.get("frame_width", 1280))
            self.height_var.set(cfg.get("frame_height", 720))
            self.output_var.set(cfg.get("output_path", "output_podcast.mp4"))
            self.background_var.set(cfg.get("background", ""))
            self.remove_crosstalk_var.set(cfg.get("remove_crosstalk", False))
            self._log("📂 Configuración previa cargada.")
        except Exception as e:
            self._log(f"⚠️  No se pudo cargar config previa: {e}")

    # ── Generación ──────────────────────────────────────────────────────────

    def _validate(self, cfg: dict) -> list[str]:
        errors = []
        if not cfg["audio1"] or not Path(cfg["audio1"]).is_file():
            errors.append("Audio del Personaje 1 no encontrado.")
        if not cfg["audio2"] or not Path(cfg["audio2"]).is_file():
            errors.append("Audio del Personaje 2 no encontrado.")
        if not cfg["anim_source1"]:
            errors.append("Fuente de animaciones del Personaje 1 no especificada.")
        if not cfg["anim_source2"]:
            errors.append("Fuente de animaciones del Personaje 2 no especificada.")
        return errors

    def _start_generation(self):
        cfg = self._build_config()
        errors = self._validate(cfg)
        if errors:
            messagebox.showerror("Campos requeridos", "\n".join(errors))
            return

        self.gen_btn.config(state="disabled")
        self._update_progress(0, "Iniciando...")
        self.timer_label.config(text="")
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
        self._start_timer()

        def run():
            try:
                generate_video(cfg,
                               progress_callback=lambda v, m: self.after(0, self._update_progress, v, m),
                               log_callback=lambda m: self.after(0, self._log, m))
                self.after(0, lambda: messagebox.showinfo(
                    "¡Listo!", f"Video generado exitosamente:\n{cfg['output_path']}"))
            except Exception as e:
                self.after(0, self._log, f"❌ Error: {e}")
                self.after(0, lambda: messagebox.showerror("Error", str(e)))
            finally:
                self.after(0, self._stop_timer)
                self.after(0, lambda: self.gen_btn.config(state="normal"))

        threading.Thread(target=run, daemon=True).start()


# ═══════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = PodcastAnimatorApp()
    app.mainloop()
