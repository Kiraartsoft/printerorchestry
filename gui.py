#!/usr/bin/env python3
"""Окно для midi2steppers: MP3/MIDI -> прослушать -> gcode. Запуск: python gui.py"""
import json, os, tempfile, threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import midi2steppers as core

SR = 22050
CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "printer.json")


def synth(segments, square):
    """segments: [(секунды, [частоты Гц])] -> сигнал. Фаза непрерывна, без щелчков."""
    phase, parts = {}, []
    for t, freqs in segments:
        n = int(round(t * SR))
        y = np.zeros(n)
        for i, f in enumerate(freqs):
            if f:
                p = phase.get(i, 0) + 2 * np.pi * f * np.arange(n) / SR
                y += np.sign(np.sin(p)) * 0.5 if square else np.sin(p)
                phase[i] = (phase.get(i, 0) + 2 * np.pi * f * n / SR) % (2 * np.pi)
        parts.append(y)
    y = np.concatenate(parts)
    return (0.6 * y / max(np.abs(y).max(), 1e-9)).astype(np.float32)


def mp3_to_midi(path, onset, min_ms):
    try:
        from basic_pitch.inference import predict
    except ImportError:
        raise RuntimeError('Нужен basic-pitch: запустите python install.py')
    _, midi, _ = predict(path, onset_threshold=onset, minimum_note_length=min_ms)
    out = os.path.splitext(path)[0] + "_from_audio.mid"
    midi.write(out)
    return out


class App(ttk.Frame):
    def __init__(self, root):
        super().__init__(root, padding=10)
        self.grid(sticky="nsew")
        self.midi = self.rec = self.preview = None
        cfg = dict(core.DEFAULTS)
        if os.path.exists(CONFIG):
            with open(CONFIG) as fh:
                cfg.update(json.load(fh))
        self.cfg_vars = {}

        box = self.section("1. Принтер", 0)
        labels = {"firmware": "Прошивка", "steps_per_mm": "Steps/mm X Y Z",
                  "min_pos": "Мин. позиция X Y Z", "max_pos": "Макс. позиция X Y Z",
                  "max_feed": "Макс. скорость, мм/с", "accel": "Ускорение, мм/с²",
                  "jerk_xy": "Jerk XY", "jerk_z": "Jerk Z"}
        for row, (key, text) in enumerate(labels.items()):
            val = cfg[key]
            var = tk.StringVar(value=" ".join(map(str, val)) if isinstance(val, list) else str(val))
            self.cfg_vars[key] = var
            ttk.Label(box, text=text).grid(row=row, column=0, sticky="w")
            if key == "firmware":
                ttk.Combobox(box, textvariable=var, values=["repetier", "marlin"],
                             state="readonly", width=18).grid(row=row, column=1)
            else:
                ttk.Entry(box, textvariable=var, width=21).grid(row=row, column=1)

        box = self.section("2. Калибровка (один раз)", 1)
        self.button(box, "Сохранить тестовый gcode…", self.save_test, 0, 0)
        self.button(box, "Загрузить запись теста (WAV/MP3)…", self.pick_rec, 0, 1)
        self.rec_label = ttk.Label(box, text="без записи: настройки по умолчанию")
        self.rec_label.grid(row=1, column=0, columnspan=2)

        box = self.section("3. Музыка", 2)
        self.button(box, "Открыть MIDI или MP3…", self.open_music, 0, 0)
        self.music_label = ttk.Label(box, text="файл не выбран")
        self.music_label.grid(row=0, column=1, columnspan=2)
        self.onset = tk.DoubleVar(value=0.5)
        self.min_ms = tk.DoubleVar(value=120)
        for row, (text, var, lo, hi) in enumerate(
                [("Порог нот (выше = меньше нот)", self.onset, 0.2, 0.9),
                 ("Мин. длина ноты, мс", self.min_ms, 40, 300)], 1):
            ttk.Label(box, text=text).grid(row=row, column=0, sticky="w")
            tk.Scale(box, variable=var, from_=lo, to=hi, resolution=(hi - lo) / 70,
                     orient="horizontal", length=200).grid(row=row, column=1, columnspan=2)
        self.button(box, "▶ MIDI", self.play_midi, 3, 0)
        self.button(box, "▶ Как на принтере", self.play_printer, 3, 1)
        self.button(box, "■ Стоп", self.stop, 3, 2)

        box = self.section("4. Gcode", 3)
        ttk.Label(box, text="Транспонирование (пусто = авто)").grid(row=0, column=0)
        self.shift = tk.StringVar()
        ttk.Entry(box, textvariable=self.shift, width=6).grid(row=0, column=1)
        self.button(box, "Конвертировать и сохранить…", self.convert, 0, 2)

        self.status = ttk.Label(self, text="Готово", wraplength=520)
        self.status.grid(row=4, sticky="w", pady=6)

    def section(self, title, row):
        f = ttk.LabelFrame(self, text=title, padding=6)
        f.grid(row=row, sticky="ew", pady=3)
        return f

    def button(self, parent, text, cmd, row, col):
        ttk.Button(parent, text=text, command=self.safe(cmd)).grid(row=row, column=col, padx=3, pady=3)

    def safe(self, fn):
        def run():
            try:
                fn()
            except (Exception, SystemExit) as e:
                messagebox.showerror("Ошибка", str(e))
        return run

    def background(self, message, work, done):
        """Долгие задачи в отдельном потоке, чтобы окно не зависало."""
        self.status["text"] = message
        result = {}

        def worker():
            try:
                result["ok"] = work()
            except (Exception, SystemExit) as e:
                result["err"] = str(e)

        t = threading.Thread(target=worker, daemon=True)
        t.start()

        def poll():
            if t.is_alive():
                self.after(100, poll)
            elif "err" in result:
                self.status["text"] = "Ошибка"
                messagebox.showerror("Ошибка", result["err"])
            else:
                self.status["text"] = "Готово"
                self.safe(lambda: done(result["ok"]))()
        poll()

    def config(self):
        cfg = {}
        for key, var in self.cfg_vars.items():
            default, text = core.DEFAULTS[key], var.get().replace(",", ".")
            if isinstance(default, list):
                cfg[key] = [float(v) for v in text.split()]
                if len(cfg[key]) != 3:
                    raise ValueError(f"{key}: нужно три числа через пробел")
            else:
                cfg[key] = text if key == "firmware" else float(text)
        with open(CONFIG, "w") as fh:
            json.dump(cfg, fh, indent=2)
        return cfg

    def save_test(self):
        path = filedialog.asksaveasfilename(initialfile="axis_test.gcode", defaultextension=".gcode")
        if path:
            core.make_test(self.config(), path)
            self.status["text"] = "Тест сохранён. Начните запись до старта печати и пишите до конца."

    def pick_rec(self):
        path = filedialog.askopenfilename(filetypes=[("Звук", "*.wav *.mp3")])
        if path:
            def done(tab):
                self.rec = tab
                self.rec_label["text"] = "запись: " + os.path.basename(path) + "  (средняя X/Y/Z: " + \
                    " / ".join(f"{v:.0f}" for v in tab.mean(axis=1)) + " дБ)"
            self.background("Анализирую запись…", lambda: core.analyze(path), done)

    def set_midi(self, path):
        core.read_midi(path)                    # проверка, что читается
        self.midi = path
        self.music_label["text"] = os.path.basename(path)

    def open_music(self):
        path = filedialog.askopenfilename(filetypes=[("MIDI и звук", "*.mid *.midi *.mp3 *.wav")])
        if not path:
            return
        if path.lower().endswith((".mid", ".midi")):
            self.set_midi(path)
        else:
            onset, ms = self.onset.get(), self.min_ms.get()
            self.background("Распознаю ноты, это может занять минуту…",
                            lambda: mp3_to_midi(path, onset, ms), self.set_midi)

    def need_midi(self):
        if not self.midi:
            raise ValueError("Сначала откройте MIDI или MP3")

    def play(self, segments, square):
        import sounddevice
        sounddevice.play(synth(segments, square), SR)

    def stop(self):
        import sounddevice
        sounddevice.stop()

    def play_midi(self):
        self.need_midi()
        self.play([(t, [core.freq(n) for n in notes]) for t, notes in core.read_midi(self.midi)], False)

    def run_convert(self, out):
        text = self.shift.get().strip()
        return core.convert(self.config(), self.midi, out, self.rec, int(text) if text else None)

    def play_printer(self):
        self.need_midi()
        with tempfile.TemporaryDirectory() as d:
            log, _ = self.run_convert(os.path.join(d, "preview.gcode"))
        self.play(log, True)

    def convert(self):
        self.need_midi()
        name = os.path.splitext(os.path.basename(self.midi))[0] + ".gcode"
        path = filedialog.asksaveasfilename(initialfile=name, defaultextension=".gcode")
        if path:
            self.status["text"] = self.run_convert(path)[1]


if __name__ == "__main__":
    root = tk.Tk()
    root.title("MIDI → steppers")
    App(root)
    root.mainloop()
