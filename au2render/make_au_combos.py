"""
Make AU sequences (single AUs and combinations) with a rise - hold - fall time course.

    python make_au_combos.py --out my_seqs smile=6:3+12:4 worry=1+4:3 jaw_drop=26
    python make_au_combos.py --out my_seqs --frames 60 --ramp 15 surprise=1+2+5:3+25:3+26
    python make_au_combos.py --out my_seqs --like examples/au_seqs/AU01.csv AU06_12=6+12

Spec: name=AU[:level]+AU[:level]...  (level 0..5, default --level). Without --like the time course is a
trapezoid: 0 at the first and last frame, linear over --ramp frames up to the level, held in between
(the examples were made with --frames 40 --ramp 11.7 --level 4). With --like, the time course is copied
from an existing sequence (its per-frame maximum over all AUs, scaled to 0..1).
Writes <out>/<name>.csv (au_io.py format; --format npy / pt for a (T, 12) array in DISFA order).
"""
import argparse
import os

import numpy as np

from au_io import DISFA_AUS, load_au, save_au_csv


def parse(spec, default_level):
    name, rhs = spec.split("=", 1)
    levels = {}
    for item in rhs.split("+"):
        au, _, lv = item.partition(":")
        au = int(au)
        if au not in DISFA_AUS:
            raise SystemExit(f"{spec}: AU{au} is not one of {DISFA_AUS}")
        levels[au] = float(lv) if lv else default_level
    return name.strip(), levels


def trapezoid(frames, ramp):
    t = np.arange(frames, dtype=np.float32)
    return np.clip(np.minimum(t, frames - 1 - t) / ramp, 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--like", default=None, help="copy the time course of this sequence (.csv / .pt / .npy)")
    p.add_argument("--frames", type=int, default=40)
    p.add_argument("--ramp", type=float, default=11.7, help="frames from 0 to full level")
    p.add_argument("--level", type=float, default=4.0, help="default AU level (0..5)")
    p.add_argument("--format", default="csv", choices=["csv", "npy", "pt"])
    p.add_argument("specs", nargs="+", help="name=AU[:level]+AU[:level]...")
    a = p.parse_args()

    if a.like:
        curve = load_au(a.like).max(1)
        assert curve.max() > 0, f"{a.like} is all zero"
        curve = curve / curve.max()
        print(f"time course from {a.like}: {len(curve)} frames")
    else:
        curve = trapezoid(a.frames, a.ramp)

    os.makedirs(a.out, exist_ok=True)
    for spec in a.specs:
        name, levels = parse(spec, a.level)
        seq = np.zeros((len(curve), 12), np.float32)
        for au, lv in levels.items():
            seq[:, DISFA_AUS.index(au)] = curve * lv
        path = os.path.join(a.out, f"{name}.{a.format}")
        if a.format == "csv":
            save_au_csv(path, seq)
        elif a.format == "npy":
            np.save(path, seq)
        else:
            import torch
            torch.save(torch.from_numpy(seq), path)
        print(f"  {name}: " + " + ".join(f"AU{au}({lv:g})" for au, lv in levels.items()) + f" -> {path}")


if __name__ == "__main__":
    main()
