#!/usr/bin/env python3
"""MIDI -> gcode: играет музыку на шаговиках 3D принтера.

pip install mido numpy soundfile
python midi2steppers.py config                 # создать printer.json
python midi2steppers.py test                   # axis_test.gcode, записать его в WAV
python midi2steppers.py convert song.mid --rec test.wav -o song.gcode
"""
import argparse, itertools, json, os
import numpy as np

DEFAULTS = {
    "firmware": "repetier",           # repetier | marlin
    "steps_per_mm": [80, 80, 400],
    "min_pos": [10, 10, 20],          # безопасная зона, мм (X, Y, Z)
    "max_pos": [140, 140, 60],
    "max_feed": [200, 200, 65],       # мм/с
    "accel": [1000, 1000, 500],
    "jerk_xy": 40, "jerk_z": 3,
}
TEST_NOTES = range(62, 92)            # D4..G6
NOTE_LEN, GAP, PAUSE = 0.4, 0.1, 2.0
AXES = "XYZ"


def freq(n):
    return 440 * 2 ** ((n - 69) / 12)


class Writer:
    def __init__(self, cfg, title):
        self.spm, self.lo, self.hi, self.vmax = (np.array(cfg[k], float) for k in
                                                ("steps_per_mm", "min_pos", "max_pos", "max_feed"))
        self.pos, self.dir = self.lo.copy(), np.ones(3)
        self.log = []                  # (длительность, частоты) для прослушивания
        x, y, z = cfg["accel"]
        if cfg["firmware"] == "marlin":
            setup = [f"M201 X{x} Y{y} Z{z}", f"M204 T{min(x, y)}",
                     f"M205 X{cfg['jerk_xy']} Y{cfg['jerk_xy']} Z{cfg['jerk_z']}"]
        else:
            setup = [f"M202 X{x} Y{y} Z{z}", f"M207 X{cfg['jerk_xy']} Z{cfg['jerk_z']}"]
        lx, ly, lz = self.lo
        self.out = [f"; {title}", *setup, "G21", "G90", "G28 ; стол должен быть пустым",
                    f"G1 Z{lz:g} F1500", f"G1 X{lx:g} Y{ly:g} F3000", "M400"]

    def seg(self, t, freqs):
        """freqs: частота шагов для X, Y, Z (0 = молчит)."""
        f = np.array(freqs, float)
        if not f.any():
            self.log.append((t, f))
            self.out.append(f"G4 P{round(t * 1000)}")
            return
        v = f / self.spm
        if (v > self.vmax).any():
            raise SystemExit(f"Слишком быстро для оси: {f} Гц, проверьте max_feed")
        length = v * t
        if (length > self.hi - self.lo).any():      # не влезает в ход: делим пополам
            self.seg(t / 2, f)
            self.seg(t / 2, f)
            return
        self.log.append((t, f))
        for i in np.nonzero(length)[0]:
            if not self.lo[i] <= self.pos[i] + self.dir[i] * length[i] <= self.hi[i]:
                self.dir[i] *= -1
            # если не влезает и в обратную сторону, прижимаемся к границе
            self.pos[i] = np.clip(self.pos[i] + self.dir[i] * length[i], self.lo[i], self.hi[i])
        words = " ".join(f"{AXES[i]}{self.pos[i]:.4f}" for i in np.nonzero(length)[0])
        self.out.append(f"G1 {words} F{np.linalg.norm(v) * 60:.2f}")

    def save(self, path):
        with open(path, "w") as fh:
            fh.write("\n".join(self.out + ["M400", "M84"]) + "\n")


def make_test(cfg, path):
    w = Writer(cfg, "axis test")
    for axis in range(3):
        w.out.append(f"G4 P{int(PAUSE * 1000)}")
        for n in TEST_NOTES:
            f = [0, 0, 0]
            f[axis] = freq(n)
            w.seg(NOTE_LEN, f)
            w.out.append(f"G4 P{int(GAP * 1000)}")
    w.save(path)


def analyze(wav):
    """Возвращает таблицу 3 x len(TEST_NOTES): громкость в дБ (A-взвешенная)."""
    import soundfile                       # читает WAV и MP3
    x, sr = soundfile.read(wav)
    if x.ndim > 1:
        x = x.mean(axis=1)
    x /= np.abs(x).max()
    nfft = 1 << 15
    F = np.fft.rfftfreq(nfft, 1 / sr)
    q = np.maximum(F, 1) ** 2
    A = (12194 ** 2 * q ** 2 / ((q + 20.6 ** 2) * np.sqrt((q + 107.7 ** 2) * (q + 737.9 ** 2))
                                * (q + 12194 ** 2))) ** 2
    win = int((NOTE_LEN - 0.04) * sr)

    def power(t):
        a = int(t * sr)
        if a < 0 or a + win > len(x):
            return None
        return np.abs(np.fft.rfft(x[a:a + win] * np.hanning(win), nfft)) ** 2

    def mask(n):
        m = np.zeros(len(F), bool)
        for h in range(1, 9):
            m |= np.abs(F / (h * freq(n)) - 1) < 0.012
        return m

    block = PAUSE + len(TEST_NOTES) * (NOTE_LEN + GAP)
    notes = [(ax, i, mask(n), PAUSE + ax * block + i * (NOTE_LEN + GAP))
             for ax in range(3) for i, n in enumerate(TEST_NOTES)]
    band = (F > 200) & (F < 6000)

    def fit(off):
        score = 0
        for _, _, m, t in notes:
            p = power(t + off + 0.02)
            if p is not None:
                score += np.log((p * A)[m].sum() / ((p * A)[band].sum() + 1e-12) + 1e-9) + 20
        return score

    last = max(len(x) / sr - 3 * block + 4, 4)
    coarse = max(np.arange(-4, last, 0.1), key=fit)
    off = max(np.arange(coarse - 0.1, coarse + 0.1, 0.01), key=fit)
    noise = np.median([power(t) for t in np.arange(0, len(x) / sr - NOTE_LEN, 0.1)], axis=0)
    tab = np.full((3, len(TEST_NOTES)), np.nan)
    for ax, i, m, t in notes:
        p = power(t + off + 0.02)
        if p is not None:
            tab[ax, i] = 10 * np.log10((np.maximum(p - noise, 0) * A)[m].sum() + 1e-9)
    if np.isnan(tab).any():
        print("ВНИМАНИЕ: запись обрезана, часть нот не измерена")
    tab = np.where(np.isnan(tab), np.nanmin(tab), tab)
    print(f"Начало теста в записи: {off:.2f} с")
    for ax in range(3):
        print(f"  {AXES[ax]}: средняя громкость {tab[ax].mean():.1f} дБ")
    return tab


def read_midi(path, gap=0.03):
    import mido
    t, tempo, on, notes = 0.0, 500000, {}, []
    mid = mido.MidiFile(path)
    for msg in mido.merge_tracks(mid.tracks):
        t += mido.tick2second(msg.time, mid.ticks_per_beat, tempo)
        if msg.type == "set_tempo":
            tempo = msg.tempo
        if msg.type not in ("note_on", "note_off") or msg.channel == 9:   # без ударных
            continue
        key = (msg.channel, msg.note)
        if key in on:
            a = on.pop(key)
            notes.append((a, t - min(gap, (t - a) / 4), msg.note))
        if msg.type == "note_on" and msg.velocity > 0:
            on[key] = t
    if not notes:
        raise SystemExit("В MIDI нет нот")
    times = sorted({round(v, 4) for n in notes for v in n[:2]} | {0})
    segs = []
    for a, b in zip(times, times[1:]):
        if b - a >= 0.004:
            mid_t = (a + b) / 2
            segs.append((b - a, sorted({n for s, e, n in notes if s <= mid_t < e}, reverse=True)))
    return segs


def fold(n):
    """Переносит ноту по октавам в проверенный диапазон; индекс в таблице."""
    while n < TEST_NOTES.start:
        n += 12
    while n >= TEST_NOTES.stop:
        n -= 12
    return n - TEST_NOTES.start


def choose(segs, tab):
    """Подбирает транспонирование и ось мелодии по взвешенной громкости."""
    total = sum(t for t, n in segs if n)

    def score(shift, ax):
        db, dur = [], []
        for t, n in segs:
            if n:
                top = n[0] + shift
                db.append(tab[ax, fold(top)] - (15 if top not in TEST_NOTES else 0))
                dur.append(t)
        db, dur = np.array(db), np.array(dur)
        order = np.argsort(db)
        p10 = db[order][np.searchsorted(np.cumsum(dur[order]), 0.1 * total)]
        # средняя громкость + самые тихие 10 %, чтобы ноты не проваливались
        return 0.5 * np.average(db, weights=dur) + 0.5 * p10 - 0.1 * abs(shift - 12)

    return max(((s, a) for s in range(0, 25) for a in range(3)), key=lambda p: score(*p))


def convert(cfg, midi, out, tab=None, shift=None):
    segs = read_midi(midi)
    if tab is None:
        tab = np.zeros((3, len(TEST_NOTES)))
        shift, lead = (12 if shift is None else shift), 1
    elif shift is None:
        shift, lead = choose(segs, tab)
    else:
        lead = int(np.argmax(tab.mean(axis=1)))
    others = [a for a in (0, 2, 1) if a != lead]     # X, Z, (Y)
    w = Writer(cfg, f"{os.path.basename(midi)}, shift {shift:+d}, melody {AXES[lead]}")
    dropped = 0.0
    for t, n in segs:
        f = [0, 0, 0]
        if n:
            f[lead] = freq(TEST_NOTES.start + fold(n[0] + shift))
            rest = [n[1], n[-1]] if len(n) > 2 else n[1:]
            dropped += t if len(n) > 3 else 0
            if rest:
                axes = max(itertools.permutations(others, len(rest)),
                           key=lambda p: sum(tab[a, fold(m + shift)] for a, m in zip(p, rest)))
                for a, m in zip(axes, rest):
                    f[a] = freq(TEST_NOTES.start + fold(m + shift))
        w.seg(t, f)
    w.save(out)
    msg = (f"{out}: {sum(t for t, _ in segs):.1f} с, транспонирование {shift:+d}, "
           f"мелодия на {AXES[lead]}")
    if dropped:
        msg += f"\nАккорды больше 3 нот: {dropped:.1f} с, средние голоса отброшены"
    print(msg)
    return w.log, msg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["config", "test", "convert"])
    ap.add_argument("midi", nargs="?")
    ap.add_argument("-c", "--config", default="printer.json")
    ap.add_argument("-o", "--output")
    ap.add_argument("--rec", help="WAV запись axis_test.gcode")
    ap.add_argument("--shift", type=int, help="транспонирование в полутонах вручную")
    a = ap.parse_args()
    cfg = dict(DEFAULTS)
    if os.path.exists(a.config):
        with open(a.config) as fh:
            cfg.update(json.load(fh))
    if a.cmd == "config":
        if os.path.exists(a.config):
            raise SystemExit(f"{a.config} уже есть")
        with open(a.config, "w") as fh:
            json.dump(DEFAULTS, fh, indent=2)
    elif a.cmd == "test":
        make_test(cfg, a.output or "axis_test.gcode")
    else:
        if not a.midi:
            ap.error("нужен MIDI файл")
        out = a.output or os.path.splitext(a.midi)[0] + ".gcode"
        convert(cfg, a.midi, out, analyze(a.rec) if a.rec else None, a.shift)


if __name__ == "__main__":
    main()
