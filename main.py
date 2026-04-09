#!/usr/bin/env python3
"""Podcast Animator — PyQt6 GUI for animating podcast videos from speaker audio."""

import json
import os
import platform
import shutil
import subprocess
import threading
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal, QObject
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication, QWidget, QMainWindow, QScrollArea,
    QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QSlider, QProgressBar,
    QFileDialog, QMessageBox, QComboBox, QFrame, QGroupBox,
)

from audio_analysis import build_timeline, detect_speech
from renderer import RenderJob, render as do_render

# ── paths ─────────────────────────────────────────────────────────────────────
_HERE    = os.path.dirname(os.path.abspath(__file__))
_CONTENT = os.path.join(_HERE, "Content")
CONFIG_FILE = os.path.join(_HERE, ".animator_config.json")


def _local(name):
    for base in (_CONTENT, _HERE):
        p = os.path.join(base, name)
        if os.path.exists(p):
            return p
    return ""


# ── worker signals ─────────────────────────────────────────────────────────────
class WorkerSignals(QObject):
    progress = pyqtSignal(float, str)   # (0-1, status text)
    finished = pyqtSignal(bool, str)    # (success, output_path or error)


# ─────────────────────────────────────────────────────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Podcast Animator")
        self.setMinimumSize(680, 760)
        self.resize(740, 860)

        self._job: RenderJob | None = None
        self._signals = WorkerSignals()
        self._threshold_sliders: dict[int, QSlider] = {}
        self._threshold_lbls: dict[int, QLabel] = {}
        self._auto_btns: dict[int, QPushButton] = {}
        self._signals.progress.connect(self._on_progress)
        self._signals.finished.connect(self._on_finished)

        # ── state dicts (field_key -> current value) ──────────────────────────
        self._values: dict[str, Any] = {
            "audio1":      _local("audio2.wav"),   # Mou
            "audio2":      _local("audio1.wav"),   # Cogo
            "talking1":    _local("MouAnimacion.mp4"),
            "talking2":    _local("CogoAnimacion.mp4"),
            "idle":        _local("idle.mp4"),
            "output":      os.path.join(_HERE, "output.mp4"),
            "spk1_name":   "Mou",
            "spk2_name":   "Cogo",
            "threshold1":  -35.0,
            "threshold2":  -35.0,
            "min_speech":  0.15,
            "min_silence": 0.30,
            "fps":         24,
            "crf":         18,
            "priority":    "Speaker 1",
            "prev_start":  "0:00",
            "prev_end":    "0:30",
        }
        self._load_config()

        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)

        body = QWidget()
        scroll.setWidget(body)
        self._layout = QVBoxLayout(body)
        self._layout.setSpacing(8)
        self._layout.setContentsMargins(16, 16, 16, 16)

        self._fields: dict[str, QLineEdit] = {}
        self._build_ui()

        self._apply_dark_style()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        lay = self._layout

        # Title
        title = QLabel("Podcast Animator")
        title.setFont(_ui_font(22, bold=True))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(title)
        lay.addSpacing(8)

        # ── Files ─────────────────────────────────────────────────────────────
        lay.addWidget(self._section_label("Files"))

        cols = QHBoxLayout()
        cols.setSpacing(8)
        cols.addWidget(self._speaker_card(1))
        cols.addWidget(self._speaker_card(2))
        lay.addLayout(cols)

        idle_box = self._group("Shared Idle Animation")
        self._add_file_row(idle_box.layout(), "Idle", "idle", _VIDEO_OR_IMAGE_FILTER)
        lay.addWidget(idle_box)

        # ── Voice Detection ───────────────────────────────────────────────────
        lay.addWidget(self._section_label("Voice Detection"))
        vad = self._group()
        self._add_slider_row(vad.layout(), "Min speech",  "min_speech",  0.05, 2.0, " s", decimals=2)
        self._add_slider_row(vad.layout(), "Min silence", "min_silence", 0.05, 3.0, " s", decimals=2)

        prio_row = QHBoxLayout()
        prio_row.addWidget(QLabel("If both speak simultaneously"))
        self._priority_combo = QComboBox()
        self._priority_combo.addItems(["Speaker 1", "Speaker 2"])
        self._priority_combo.setCurrentText(str(self._values["priority"]))
        self._priority_combo.currentTextChanged.connect(
            lambda v: self._values.update({"priority": v}))
        prio_row.addWidget(self._priority_combo)
        prio_row.addStretch()
        vad.layout().addLayout(prio_row)
        lay.addWidget(vad)

        # ── Output ────────────────────────────────────────────────────────────
        lay.addWidget(self._section_label("Output"))
        out = self._group()
        self._add_file_row(out.layout(), "File", "output", _VIDEO_FILTER, save=True)

        opts = QHBoxLayout()
        opts.addWidget(QLabel("FPS"))
        fps_edit = QLineEdit(str(self._values["fps"]))
        fps_edit.setMaximumWidth(60)
        fps_edit.textChanged.connect(lambda v: self._set_int("fps", v))
        opts.addWidget(fps_edit)
        opts.addSpacing(20)
        opts.addWidget(QLabel("Quality (CRF)"))
        crf_edit = QLineEdit(str(self._values["crf"]))
        crf_edit.setMaximumWidth(60)
        crf_edit.textChanged.connect(lambda v: self._set_int("crf", v))
        opts.addWidget(crf_edit)
        note = QLabel("  0 = lossless · 51 = worst")
        note.setStyleSheet("color: #888;")
        opts.addWidget(note)
        opts.addStretch()
        out.layout().addLayout(opts)
        lay.addWidget(out)

        # ── Preview ───────────────────────────────────────────────────────────
        lay.addWidget(self._section_label("Preview"))
        prev = self._group()

        rng = QHBoxLayout()
        rng.addWidget(QLabel("Range"))
        self._prev_start = QLineEdit(str(self._values["prev_start"]))
        self._prev_start.setMaximumWidth(80)
        rng.addWidget(self._prev_start)
        rng.addWidget(QLabel("→"))
        self._prev_end = QLineEdit(str(self._values["prev_end"]))
        self._prev_end.setMaximumWidth(80)
        rng.addWidget(self._prev_end)
        hint = QLabel("  M:SS or seconds")
        hint.setStyleSheet("color: #888;")
        rng.addWidget(hint)
        rng.addStretch()
        prev.layout().addLayout(rng)

        prev_btn = QPushButton("Generate Preview")
        prev_btn.clicked.connect(self._on_preview)
        prev.layout().addWidget(prev_btn)
        lay.addWidget(prev)

        # ── Render ────────────────────────────────────────────────────────────
        lay.addWidget(self._section_label("Render"))
        act = self._group()

        btn_row = QHBoxLayout()
        self._render_btn = QPushButton("▶  Render Full Video")
        self._render_btn.setFont(_ui_font(13, bold=True))
        self._render_btn.setMinimumHeight(40)
        self._render_btn.clicked.connect(self._on_render)
        btn_row.addWidget(self._render_btn)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setMaximumWidth(90)
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.setStyleSheet("background-color: #8B0000; color: white;")
        self._cancel_btn.clicked.connect(self._on_cancel)
        btn_row.addWidget(self._cancel_btn)
        act.layout().addLayout(btn_row)

        self._progress = QProgressBar()
        self._progress.setRange(0, 1000)
        self._progress.setValue(0)
        self._progress.setMinimumHeight(16)
        act.layout().addWidget(self._progress)

        self._status_lbl = QLabel("Ready.")
        self._status_lbl.setStyleSheet("color: #888;")
        act.layout().addWidget(self._status_lbl)

        lay.addWidget(act)
        lay.addStretch()

    # ── widget helpers ────────────────────────────────────────────────────────

    def _section_label(self, text):
        lbl = QLabel(text)
        lbl.setFont(_ui_font(13, bold=True))
        return lbl

    def _group(self, title=None):
        box = QGroupBox(title or "")
        box.setLayout(QVBoxLayout())
        box.layout().setSpacing(6)
        return box

    def _speaker_card(self, n):
        key_name = f"spk{n}_name"
        box = self._group(f"Speaker {n}")
        name_edit = QLineEdit(str(self._values[key_name]))
        name_edit.setPlaceholderText("Name")
        name_edit.textChanged.connect(lambda v, k=key_name: self._values.update({k: v}))
        box.layout().addWidget(name_edit)
        self._add_file_row(box.layout(), "Audio",   f"audio{n}",   _AUDIO_FILTER)
        self._add_file_row(box.layout(), "Talking", f"talking{n}", _VIDEO_FILTER)

        # Per-speaker threshold
        slider, lbl = self._add_slider_row(
            box.layout(), "Threshold", f"threshold{n}", -60, -5, " dB", decimals=0)
        self._threshold_sliders[n] = slider
        self._threshold_lbls[n] = lbl

        auto_btn = QPushButton("Auto-detect threshold")
        auto_btn.clicked.connect(lambda _checked=False, spk=n: self._on_auto_threshold(spk))
        self._auto_btns[n] = auto_btn
        box.layout().addWidget(auto_btn)

        return box

    def _add_file_row(self, layout, label, key, filt, save=False):
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setMinimumWidth(55)
        row.addWidget(lbl)

        edit = QLineEdit(str(self._values.get(key, "")))
        edit.setPlaceholderText("Select file…")
        edit.textChanged.connect(lambda v, k=key: self._values.update({k: v}))
        self._fields[key] = edit
        row.addWidget(edit)

        btn = QPushButton("…")
        btn.setMaximumWidth(36)

        def browse(_checked=False, e=edit, s=save, f=filt):  # noqa: FBT001
            if s:
                path, _ = QFileDialog.getSaveFileName(self, "Save as", e.text(), f)
            else:
                path, _ = QFileDialog.getOpenFileName(self, "Open", e.text(), f)
            if path:
                e.setText(path)

        btn.clicked.connect(browse)
        row.addWidget(btn)
        layout.addLayout(row)

    def _add_slider_row(self, layout, label, key, lo, hi, suffix, decimals=0):
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setMinimumWidth(110)
        row.addWidget(lbl)

        val = float(str(self._values[key]))
        steps = 1000
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, steps)
        slider.setValue(int((val - lo) / (hi - lo) * steps))

        val_lbl = QLabel(f"{val:.{decimals}f}{suffix}")
        val_lbl.setMinimumWidth(70)
        val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        def on_change(v, k=key, l=lo, h=hi, vl=val_lbl, d=decimals, su=suffix):
            real = l + (h - l) * v / steps
            self._values[k] = real
            vl.setText(f"{real:.{d}f}{su}")

        slider.valueChanged.connect(on_change)
        row.addWidget(slider)
        row.addWidget(val_lbl)
        layout.addLayout(row)
        return slider, val_lbl

    def _set_int(self, key, text):
        try:
            self._values[key] = int(text)
        except ValueError:
            pass

    # ── dark style ────────────────────────────────────────────────────────────

    def _apply_dark_style(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #1e1e1e; color: #ddd; }
            QGroupBox {
                border: 1px solid #3a3a3a;
                border-radius: 6px;
                margin-top: 6px;
                padding: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
                color: #aaa;
                font-weight: bold;
            }
            QLineEdit {
                background: #2d2d2d;
                border: 1px solid #444;
                border-radius: 4px;
                padding: 4px 6px;
                color: #ddd;
            }
            QPushButton {
                background: #3a6ea5;
                border: none;
                border-radius: 5px;
                padding: 6px 14px;
                color: white;
                font-size: 13px;
            }
            QPushButton:hover  { background: #4a80bb; }
            QPushButton:pressed{ background: #2a5a8a; }
            QPushButton:disabled { background: #333; color: #666; }
            QSlider::groove:horizontal {
                height: 4px;
                background: #444;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                width: 14px; height: 14px;
                margin: -5px 0;
                background: #4a80bb;
                border-radius: 7px;
            }
            QProgressBar {
                background: #2d2d2d;
                border: 1px solid #444;
                border-radius: 4px;
                text-align: center;
                color: #ddd;
            }
            QProgressBar::chunk { background: #3a6ea5; border-radius: 3px; }
            QComboBox {
                background: #2d2d2d;
                border: 1px solid #444;
                border-radius: 4px;
                padding: 4px 8px;
                color: #ddd;
            }
            QScrollArea { border: none; }
            QLabel { color: #ccc; }
        """)

    # ── config persistence ────────────────────────────────────────────────────

    def _save_config(self):
        try:
            with open(CONFIG_FILE, "w") as f:
                json.dump(self._values, f, indent=2)
        except OSError:
            pass

    def _load_config(self):
        if not os.path.exists(CONFIG_FILE):
            return
        try:
            with open(CONFIG_FILE) as f:
                data = json.load(f)
            for k, v in data.items():
                if k in self._values:
                    self._values[k] = v
        except (OSError, json.JSONDecodeError):
            pass

    # ── validation ────────────────────────────────────────────────────────────

    def _validate(self):
        checks = [
            ("audio1",   "Speaker 1 audio"),
            ("audio2",   "Speaker 2 audio"),
            ("talking1", "Speaker 1 talking animation"),
            ("talking2", "Speaker 2 talking animation"),
            ("idle",     "Idle animation"),
        ]
        for key, name in checks:
            p = str(self._values.get(key, "")).strip()
            if not p:
                return f"{name} is required."
            if not os.path.exists(p):
                return f"{name} not found:\n{p}"
        if not str(self._values.get("output", "")).strip():
            return "Output file path is required."
        return None

    # ── actions ───────────────────────────────────────────────────────────────

    def _on_auto_threshold(self, spk: int):
        key = f"audio{spk}"
        path = str(self._values.get(key, "")).strip()
        if not path or not os.path.exists(path):
            QMessageBox.warning(self, "Missing audio",
                                f"Set Speaker {spk} audio file first.")
            return

        btn = self._auto_btns[spk]
        btn.setEnabled(False)
        btn.setText("Analysing…")

        def worker():
            from audio_analysis import auto_threshold
            t = auto_threshold(path)
            self._signals.progress.emit(-1.0, f"__threshold{spk}__{t:.1f}")

        threading.Thread(target=worker, daemon=True).start()

    def _on_preview(self):
        try:
            start = _parse_time(self._prev_start.text())
            end   = _parse_time(self._prev_end.text())
        except ValueError:
            QMessageBox.critical(self, "Invalid time", "Use M:SS or plain seconds.")
            return
        if start >= end:
            QMessageBox.critical(self, "Invalid range", "End must be after start.")
            return
        base, ext = os.path.splitext(str(self._values["output"]))
        self._start(start_offset=start, end_offset=end,
                    output_path=base + "_preview" + (ext or ".mp4"))

    def _on_render(self):
        self._start(output_path=str(self._values["output"]).strip())

    def _on_cancel(self):
        if self._job:
            self._job.cancel()
        self._status_lbl.setText("Cancelling…")

    def _start(self, start_offset=None, end_offset=None, output_path=None):
        err = self._validate()
        if err:
            QMessageBox.critical(self, "Missing input", err)
            return

        # Sync field widgets → _values (file fields)
        for key, edit in self._fields.items():
            self._values[key] = edit.text()

        self._save_config()
        self._render_btn.setEnabled(False)
        self._cancel_btn.setEnabled(True)
        self._progress.setValue(0)
        self._status_lbl.setText("Analysing audio…")

        priority = 1 if self._values["priority"] == "Speaker 1" else 2
        v = self._values  # local ref

        sig = self._signals

        def worker():
            job = RenderJob()
            self._job = job
            try:
                thresh1 = float(str(v["threshold1"]))
                thresh2 = float(str(v["threshold2"]))
                min_speech = float(str(v["min_speech"]))
                min_silence = float(str(v["min_silence"]))
                n1, n2 = v['spk1_name'], v['spk2_name']
                f1, f2 = os.path.basename(str(v["audio1"])), os.path.basename(str(v["audio2"]))
                sig.progress.emit(0.0, f"Analysing {n1} ({f1}) @ {thresh1:.0f} dB…")
                dur1, t1, s1 = detect_speech(
                    str(v["audio1"]),
                    threshold_db=thresh1,
                    min_speech_s=min_speech,
                    min_silence_s=min_silence,
                )
                sig.progress.emit(0.05, f"Analysing {n2} ({f2}) @ {thresh2:.0f} dB…")
                dur2, t2, s2 = detect_speech(
                    str(v["audio2"]),
                    threshold_db=thresh2,
                    min_speech_s=min_speech,
                    min_silence_s=min_silence,
                )
                sig.progress.emit(0.1, "Building timeline…")
                segs = build_timeline(t1, s1, t2, s2, max(dur1, dur2), priority=priority)

                anim_paths = {
                    0: str(v["idle"]),
                    1: str(v["talking1"]),
                    2: str(v["talking2"]),
                }

                # Wrap job.status updates into signal emissions
                import time
                def poll():
                    while not job.done:
                        sig.progress.emit(job.progress, job.status)
                        time.sleep(0.15)
                poll_thread = threading.Thread(target=poll, daemon=True)
                poll_thread.start()

                do_render(
                    job, anim_paths, segs,
                    str(v["audio1"]), str(v["audio2"]),
                    output_path,
                    fps=int(v["fps"]),
                    start_offset=start_offset or 0.0,
                    end_offset=end_offset,
                    crf=int(v["crf"]),
                )
            except Exception as exc:
                job.error = str(exc)
                job.done = True

            if job.error:
                sig.finished.emit(False, job.error)
            elif job._cancel:
                sig.finished.emit(False, "")
            else:
                sig.finished.emit(True, output_path)

        threading.Thread(target=worker, daemon=True).start()

    # ── signal handlers ───────────────────────────────────────────────────────

    def _on_progress(self, value: float, status: str):
        # Per-speaker threshold signals from auto-detect workers
        for spk in (1, 2):
            tag = f"__threshold{spk}__"
            if status.startswith(tag):
                t = float(status.removeprefix(tag))
                lo, hi, steps = -60, -5, 1000
                self._threshold_sliders[spk].setValue(int((t - lo) / (hi - lo) * steps))
                self._threshold_lbls[spk].setText(f"{t:.0f} dB")
                self._values[f"threshold{spk}"] = t
                self._auto_btns[spk].setEnabled(True)
                self._auto_btns[spk].setText("Auto-detect threshold")
                self._status_lbl.setText(
                    f"Speaker {spk} threshold set to {t:.0f} dB")
                return
        self._progress.setValue(int(value * 1000))
        self._status_lbl.setText(status)

    def _on_finished(self, success: bool, payload: str):
        self._render_btn.setEnabled(True)
        self._cancel_btn.setEnabled(False)
        self._progress.setValue(1000 if success else 0)

        if not success:
            if payload:  # has error message
                QMessageBox.critical(self, "Render failed", payload)
            else:
                self._status_lbl.setText("Cancelled.")
        else:
            reply = QMessageBox.question(
                self, "Done!",
                "Video saved successfully.\n\nReveal in file manager?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                _reveal_in_file_manager(payload)


# ── helpers ───────────────────────────────────────────────────────────────────

def _reveal_in_file_manager(path: str) -> None:
    system = platform.system()
    if system == "Darwin":
        subprocess.run(["open", "-R", path], check=False)
    elif system == "Windows":
        subprocess.run(["explorer", f"/select,{path}"], check=False)
    else:
        subprocess.run(["xdg-open", os.path.dirname(path)], check=False)


def _ui_font(size: int, bold: bool = False) -> "QFont":
    font = QFont()
    font.setFamilies(["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans", "sans-serif"])
    font.setPointSize(size)
    if bold:
        font.setWeight(QFont.Weight.Bold)
    return font


_AUDIO_FILTER          = "Audio files (*.wav *.mp3 *.aac *.m4a);;All files (*)"
_VIDEO_FILTER          = "Video files (*.mp4 *.mov *.mkv);;All files (*)"
_VIDEO_OR_IMAGE_FILTER = "Video/Image (*.mp4 *.mov *.mkv *.png *.jpg *.jpeg *.bmp *.webp);;All files (*)"


def _parse_time(s: str) -> float:
    s = s.strip()
    if ":" in s:
        m, sec = s.split(":", 1)
        return int(m) * 60 + float(sec)
    return float(s)


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    if not shutil.which("ffmpeg"):
        _sys = platform.system()
        hints = {
            "Darwin":  "brew install ffmpeg",
            "Windows": "winget install ffmpeg  (or download from https://ffmpeg.org/download.html)",
            "Linux":   "sudo apt install ffmpeg  (or your distro's equivalent)",
        }.get(_sys, "https://ffmpeg.org/download.html")
        QMessageBox.critical(
            None, "ffmpeg not found",
            f"ffmpeg is required but was not found in PATH.\n\nInstall it:\n  {hints}",
        )
        sys.exit(1)

    win = MainWindow()
    win.show()
    sys.exit(app.exec())
