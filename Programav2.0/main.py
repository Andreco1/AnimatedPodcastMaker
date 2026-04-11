#!/usr/bin/env python3
"""Podcast Animator — tkinter GUI for animating podcast videos from speaker audio."""

import json
import os
import platform
import queue
import shutil
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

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


# ── main window ───────────────────────────────────────────────────────────────
class MainWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("Podcast Animator")
        root.minsize(680, 760)
        root.geometry("740x860")

        self._job: RenderJob | None = None
        self._msg_queue: queue.Queue = queue.Queue()
        self._threshold_sliders: dict[int, ttk.Scale] = {}
        self._threshold_lbls:   dict[int, ttk.Label] = {}
        self._threshold_vars:   dict[int, tk.DoubleVar] = {}
        self._auto_btns:        dict[int, ttk.Button] = {}

        self._values: dict[str, Any] = {
            "audio1":      _local("audio2.wav"),
            "audio2":      _local("audio1.wav"),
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

        self._apply_dark_style()
        self._fields: dict[str, ttk.Entry] = {}
        self._build_ui()

        # Start polling the thread-safe queue instead of Qt signals
        self.root.after(100, self._poll_queue)

    # ── dark style ────────────────────────────────────────────────────────────

    def _apply_dark_style(self):
        style = ttk.Style()
        style.theme_use("clam")

        bg, fg = "#1e1e1e", "#dddddd"
        entry_bg, btn_bg, border = "#2d2d2d", "#3a6ea5", "#3a3a3a"

        self.root.configure(bg=bg)
        style.configure(".", background=bg, foreground=fg,
                        bordercolor=border, troughcolor="#444",
                        fieldbackground=entry_bg, font=("Segoe UI", 10))
        style.configure("TFrame",     background=bg)
        style.configure("TLabel",     background=bg, foreground=fg)
        style.configure("TLabelframe", background=bg, bordercolor=border, relief="groove")
        style.configure("TLabelframe.Label", background=bg, foreground="#aaa",
                        font=("Segoe UI", 10, "bold"))
        style.configure("TEntry", fieldbackground=entry_bg, foreground=fg,
                        insertcolor=fg, bordercolor="#444")
        style.configure("TButton", background=btn_bg, foreground="white",
                        relief="flat", padding=(6, 4))
        style.map("TButton",
                  background=[("active", "#4a80bb"), ("pressed", "#2a5a8a"),
                               ("disabled", "#333333")],
                  foreground=[("disabled", "#666666")])
        style.configure("Cancel.TButton", background="#8B0000", foreground="white")
        style.map("Cancel.TButton", background=[("active", "#a00000")])
        style.configure("TScale", background=bg, troughcolor="#444",
                        sliderthickness=14, sliderrelief="flat")
        style.configure("TProgressbar", background=btn_bg, troughcolor="#2d2d2d",
                        bordercolor="#444", lightcolor=btn_bg, darkcolor=btn_bg)
        style.configure("TCombobox", fieldbackground=entry_bg, foreground=fg,
                        selectbackground=btn_bg)
        style.map("TCombobox", fieldbackground=[("readonly", entry_bg)],
                  foreground=[("readonly", fg)])

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        root = self.root
        pad = {"padx": 16, "pady": 4}

        # Scrollable canvas
        outer = tk.Frame(root, bg="#1e1e1e")
        outer.pack(fill="both", expand=True)
        canvas = tk.Canvas(outer, bg="#1e1e1e", highlightthickness=0)
        vscroll = ttk.Scrollbar(outer, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=vscroll.set)
        vscroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        body = ttk.Frame(canvas)
        body_id = canvas.create_window((0, 0), window=body, anchor="nw")

        body.bind("<Configure>",
                  lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>",
                    lambda e: canvas.itemconfig(body_id, width=e.width))
        canvas.bind_all("<MouseWheel>",
                        lambda e: canvas.yview_scroll(int(-1*(e.delta/120)), "units"))

        # Title
        ttk.Label(body, text="Podcast Animator",
                  font=("Segoe UI", 18, "bold")).pack(pady=(16, 8))

        # ── Files ─────────────────────────────────────────────────────────────
        self._section_label(body, "Files")

        spk_frame = ttk.Frame(body)
        spk_frame.pack(fill="x", **pad)
        spk_frame.columnconfigure(0, weight=1)
        spk_frame.columnconfigure(1, weight=1)
        self._speaker_card(spk_frame, 1).grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self._speaker_card(spk_frame, 2).grid(row=0, column=1, sticky="nsew", padx=(4, 0))

        idle_box = ttk.LabelFrame(body, text="Shared Idle Animation")
        idle_box.pack(fill="x", **pad)
        self._add_file_row(idle_box, "Idle", "idle", _VIDEO_OR_IMAGE_FILTER)

        # ── Voice Detection ───────────────────────────────────────────────────
        self._section_label(body, "Voice Detection")
        vad = ttk.LabelFrame(body, text="")
        vad.pack(fill="x", **pad)
        self._add_slider_row(vad, "Min speech",  "min_speech",  0.05, 2.0, " s", decimals=2)
        self._add_slider_row(vad, "Min silence", "min_silence", 0.05, 3.0, " s", decimals=2)

        prio_row = ttk.Frame(vad)
        prio_row.pack(fill="x", pady=2)
        ttk.Label(prio_row, text="If both speak simultaneously").pack(side="left")
        self._priority_var = tk.StringVar(value=str(self._values["priority"]))
        combo = ttk.Combobox(prio_row, textvariable=self._priority_var,
                             values=["Speaker 1", "Speaker 2"], state="readonly", width=12)
        combo.pack(side="left", padx=4)
        self._priority_var.trace_add("write",
            lambda *_: self._values.update({"priority": self._priority_var.get()}))

        # ── Output ────────────────────────────────────────────────────────────
        self._section_label(body, "Output")
        out = ttk.LabelFrame(body, text="")
        out.pack(fill="x", **pad)
        self._add_file_row(out, "File", "output", _VIDEO_FILTER, save=True)

        opts = ttk.Frame(out)
        opts.pack(fill="x", pady=2)
        ttk.Label(opts, text="FPS").pack(side="left")
        self._fps_var = tk.StringVar(value=str(self._values["fps"]))
        ttk.Entry(opts, textvariable=self._fps_var, width=6).pack(side="left", padx=4)
        self._fps_var.trace_add("write",
            lambda *_: self._set_int("fps", self._fps_var.get()))
        ttk.Label(opts, text="  Quality (CRF)").pack(side="left")
        self._crf_var = tk.StringVar(value=str(self._values["crf"]))
        ttk.Entry(opts, textvariable=self._crf_var, width=6).pack(side="left", padx=4)
        self._crf_var.trace_add("write",
            lambda *_: self._set_int("crf", self._crf_var.get()))
        ttk.Label(opts, text="  0 = lossless · 51 = worst",
                  foreground="#888").pack(side="left")

        # ── Preview ───────────────────────────────────────────────────────────
        self._section_label(body, "Preview")
        prev = ttk.LabelFrame(body, text="")
        prev.pack(fill="x", **pad)

        rng = ttk.Frame(prev)
        rng.pack(fill="x", pady=2)
        ttk.Label(rng, text="Range").pack(side="left")
        self._prev_start_var = tk.StringVar(value=str(self._values["prev_start"]))
        ttk.Entry(rng, textvariable=self._prev_start_var, width=8).pack(side="left", padx=4)
        ttk.Label(rng, text="→").pack(side="left")
        self._prev_end_var = tk.StringVar(value=str(self._values["prev_end"]))
        ttk.Entry(rng, textvariable=self._prev_end_var, width=8).pack(side="left", padx=4)
        ttk.Label(rng, text="  M:SS or seconds", foreground="#888").pack(side="left")

        ttk.Button(prev, text="Generate Preview",
                   command=self._on_preview).pack(anchor="w", pady=4)

        # ── Render ────────────────────────────────────────────────────────────
        self._section_label(body, "Render")
        act = ttk.LabelFrame(body, text="")
        act.pack(fill="x", padx=16, pady=(4, 16))

        btn_row = ttk.Frame(act)
        btn_row.pack(fill="x", pady=4)
        self._render_btn = ttk.Button(btn_row, text="▶  Render Full Video",
                                      command=self._on_render)
        self._render_btn.pack(side="left", fill="x", expand=True)
        self._cancel_btn = ttk.Button(btn_row, text="Cancel", style="Cancel.TButton",
                                      command=self._on_cancel, state="disabled", width=10)
        self._cancel_btn.pack(side="left", padx=(4, 0))

        self._progress_var = tk.IntVar(value=0)
        self._progress = ttk.Progressbar(act, variable=self._progress_var, maximum=1000)
        self._progress.pack(fill="x", pady=4)

        self._status_var = tk.StringVar(value="Ready.")
        ttk.Label(act, textvariable=self._status_var,
                  foreground="#888").pack(anchor="w")

    # ── widget helpers ────────────────────────────────────────────────────────

    def _section_label(self, parent, text):
        ttk.Label(parent, text=text,
                  font=("Segoe UI", 11, "bold")).pack(anchor="w", padx=16, pady=(8, 2))

    def _speaker_card(self, parent, n):
        key_name = f"spk{n}_name"
        box = ttk.LabelFrame(parent, text=f"Speaker {n}")

        name_var = tk.StringVar(value=str(self._values[key_name]))
        ttk.Entry(box, textvariable=name_var).pack(fill="x", padx=4, pady=2)
        name_var.trace_add("write",
            lambda *_, k=key_name, v=name_var: self._values.update({k: v.get()}))

        self._add_file_row(box, "Audio",   f"audio{n}",   _AUDIO_FILTER)
        self._add_file_row(box, "Talking", f"talking{n}", _VIDEO_FILTER)

        slider, lbl, var = self._add_slider_row(
            box, "Threshold", f"threshold{n}", -60, -5, " dB", decimals=0)
        self._threshold_sliders[n] = slider
        self._threshold_lbls[n]    = lbl
        self._threshold_vars[n]    = var

        btn = ttk.Button(box, text="Auto-detect threshold",
                         command=lambda spk=n: self._on_auto_threshold(spk))
        btn.pack(fill="x", padx=4, pady=2)
        self._auto_btns[n] = btn

        return box

    def _add_file_row(self, parent, label, key, filt, save=False):
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=4, pady=2)
        ttk.Label(row, text=label, width=8).pack(side="left")

        var = tk.StringVar(value=str(self._values.get(key, "")))
        entry = ttk.Entry(row, textvariable=var)
        entry.pack(side="left", fill="x", expand=True, padx=(0, 4))
        var.trace_add("write", lambda *_, k=key, v=var: self._values.update({k: v.get()}))
        self._fields[key] = entry

        def browse(v=var, s=save, f=filt):
            if s:
                path = filedialog.asksaveasfilename(
                    initialfile=v.get(), filetypes=_parse_filter(f))
            else:
                path = filedialog.askopenfilename(
                    initialfile=v.get(), filetypes=_parse_filter(f))
            if path:
                v.set(path)

        ttk.Button(row, text="…", command=browse, width=3).pack(side="left")

    def _add_slider_row(self, parent, label, key, lo, hi, suffix, decimals=0):
        row = ttk.Frame(parent)
        row.pack(fill="x", padx=4, pady=2)
        ttk.Label(row, text=label, width=13).pack(side="left")

        val = float(str(self._values[key]))
        var = tk.DoubleVar(value=val)

        val_lbl = ttk.Label(row, text=f"{val:.{decimals}f}{suffix}", width=8, anchor="e")

        def on_change(v, k=key, vl=val_lbl, d=decimals, su=suffix):
            real = float(v)
            self._values[k] = real
            vl.configure(text=f"{real:.{d}f}{su}")

        slider = ttk.Scale(row, from_=lo, to=hi, orient="horizontal",
                           variable=var, command=on_change)
        slider.pack(side="left", fill="x", expand=True)
        val_lbl.pack(side="left")
        return slider, val_lbl, var

    def _set_int(self, key, text):
        try:
            self._values[key] = int(text)
        except ValueError:
            pass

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
            messagebox.showwarning("Missing audio",
                                   f"Set Speaker {spk} audio file first.")
            return
        btn = self._auto_btns[spk]
        btn.configure(state="disabled", text="Analysing…")

        def worker():
            from audio_analysis import auto_threshold
            t = auto_threshold(path)
            self._msg_queue.put(("threshold", spk, t))

        threading.Thread(target=worker, daemon=True).start()

    def _on_preview(self):
        try:
            start = _parse_time(self._prev_start_var.get())
            end   = _parse_time(self._prev_end_var.get())
        except ValueError:
            messagebox.showerror("Invalid time", "Use M:SS or plain seconds.")
            return
        if start >= end:
            messagebox.showerror("Invalid range", "End must be after start.")
            return
        base, ext = os.path.splitext(str(self._values["output"]))
        self._start(start_offset=start, end_offset=end,
                    output_path=base + "_preview" + (ext or ".mp4"))

    def _on_render(self):
        self._start(output_path=str(self._values["output"]).strip())

    def _on_cancel(self):
        if self._job:
            self._job.cancel()
        self._status_var.set("Cancelling…")

    def _start(self, start_offset=None, end_offset=None, output_path=None):
        err = self._validate()
        if err:
            messagebox.showerror("Missing input", err)
            return

        for key, entry in self._fields.items():
            self._values[key] = entry.get()

        self._save_config()
        self._render_btn.configure(state="disabled")
        self._cancel_btn.configure(state="normal")
        self._progress_var.set(0)
        self._status_var.set("Analysing audio…")

        priority = 1 if self._values["priority"] == "Speaker 1" else 2
        v = self._values
        q = self._msg_queue

        def worker():
            job = RenderJob()
            self._job = job
            try:
                thresh1     = float(str(v["threshold1"]))
                thresh2     = float(str(v["threshold2"]))
                min_speech  = float(str(v["min_speech"]))
                min_silence = float(str(v["min_silence"]))
                n1, n2 = v["spk1_name"], v["spk2_name"]
                f1 = os.path.basename(str(v["audio1"]))
                f2 = os.path.basename(str(v["audio2"]))

                q.put(("progress", 0.0, f"Analysing {n1} ({f1}) @ {thresh1:.0f} dB…"))
                dur1, t1, s1 = detect_speech(
                    str(v["audio1"]), threshold_db=thresh1,
                    min_speech_s=min_speech, min_silence_s=min_silence)

                q.put(("progress", 0.05, f"Analysing {n2} ({f2}) @ {thresh2:.0f} dB…"))
                dur2, t2, s2 = detect_speech(
                    str(v["audio2"]), threshold_db=thresh2,
                    min_speech_s=min_speech, min_silence_s=min_silence)

                q.put(("progress", 0.1, "Building timeline…"))
                segs = build_timeline(t1, s1, t2, s2, max(dur1, dur2), priority=priority)

                anim_paths = {0: str(v["idle"]), 1: str(v["talking1"]), 2: str(v["talking2"])}

                import time
                def poll():
                    while not job.done:
                        q.put(("progress", job.progress, job.status))
                        time.sleep(0.15)
                threading.Thread(target=poll, daemon=True).start()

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
                job.done  = True

            if job.error:
                q.put(("finished", False, job.error))
            elif job._cancel:
                q.put(("finished", False, ""))
            else:
                q.put(("finished", True, output_path))

        threading.Thread(target=worker, daemon=True).start()

    # ── queue polling (replaces Qt signals) ───────────────────────────────────

    def _poll_queue(self):
        try:
            while True:
                msg = self._msg_queue.get_nowait()
                kind = msg[0]
                if kind == "progress":
                    _, value, status = msg
                    self._progress_var.set(int(value * 1000))
                    self._status_var.set(status)
                elif kind == "threshold":
                    _, spk, t = msg
                    self._threshold_vars[spk].set(t)
                    self._threshold_lbls[spk].configure(text=f"{t:.0f} dB")
                    self._values[f"threshold{spk}"] = t
                    self._auto_btns[spk].configure(state="normal",
                                                   text="Auto-detect threshold")
                    self._status_var.set(f"Speaker {spk} threshold set to {t:.0f} dB")
                elif kind == "finished":
                    _, success, payload = msg
                    self._on_finished(success, payload)
        except queue.Empty:
            pass
        finally:
            self.root.after(100, self._poll_queue)

    def _on_finished(self, success: bool, payload: str):
        self._render_btn.configure(state="normal")
        self._cancel_btn.configure(state="disabled")
        self._progress_var.set(1000 if success else 0)

        if not success:
            if payload:
                messagebox.showerror("Render failed", payload)
            else:
                self._status_var.set("Cancelled.")
        else:
            if messagebox.askyesno("Done!",
                                   "Video saved successfully.\n\nReveal in file manager?"):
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


_AUDIO_FILTER          = "Audio files (*.wav *.mp3 *.aac *.m4a);;All files (*)"
_VIDEO_FILTER          = "Video files (*.mp4 *.mov *.mkv);;All files (*)"
_VIDEO_OR_IMAGE_FILTER = "Video/Image (*.mp4 *.mov *.mkv *.png *.jpg *.jpeg *.bmp *.webp);;All files (*)"


def _parse_filter(qt_filter: str):
    """Convert Qt-style filter string to tkinter filetypes list."""
    result = []
    for part in qt_filter.split(";;"):
        part = part.strip()
        if not part:
            continue
        if "(" in part:
            name     = part[: part.index("(")].strip()
            exts_str = part[part.index("(")+1 : part.index(")")].strip()
            result.append((name, "*" if exts_str == "*" else " ".join(exts_str.split())))
        else:
            result.append((part, "*"))
    return result


def _parse_time(s: str) -> float:
    s = s.strip()
    if ":" in s:
        m, sec = s.split(":", 1)
        return int(m) * 60 + float(sec)
    return float(s)


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if not shutil.which("ffmpeg"):
        _sys = platform.system()
        hints = {
            "Darwin":  "brew install ffmpeg",
            "Windows": "winget install ffmpeg  (o descarga desde https://ffmpeg.org/download.html)",
            "Linux":   "sudo apt install ffmpeg  (o el equivalente de tu distro)",
        }.get(_sys, "https://ffmpeg.org/download.html")
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "ffmpeg no encontrado",
            f"ffmpeg es necesario pero no se encontró en el PATH.\n\nInstálalo:\n  {hints}",
        )
        sys.exit(1)

    root = tk.Tk()
    MainWindow(root)
    root.mainloop()
