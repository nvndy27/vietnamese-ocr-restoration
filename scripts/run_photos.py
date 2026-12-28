"""Real blurry photos of Vietnamese pages, scored with order-free word F1.

Expects a folder with photos and a photos.json that maps each file name to its transcript:

    {"page1.jpg": "Toàn bộ chữ trên trang ...", ...}

    python scripts/run_photos.py data/photos

scripts/get_photos.py fetches the 12 benchmark photos used in the README. Your own
photos work the same way.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vor import metrics, ocr
from vor.pages import ROOT
from vor.restore import PEAK_LIMIT, nafnet_with_peak, restore

TILE, OVERLAP = 768, 64


def deblur_tiled(img):
    """NAFNet on overlapping tiles with a linear blend, so multi-megapixel photos fit in memory.

    Returns the plain result, the guarded one (diverged tiles keep the input), and how many
    tiles diverged.
    """
    h, w = img.shape[:2]
    step = TILE - OVERLAP
    ys = sorted({min(y, max(0, h - TILE)) for y in range(0, h, step)})
    xs = sorted({min(x, max(0, w - TILE)) for x in range(0, w, step)})
    plain, guarded = np.zeros((h, w, 3), np.float32), np.zeros((h, w, 3), np.float32)
    weight, bad = np.zeros((h, w, 1), np.float32), 0
    for y in ys:
        for x in xs:
            part = img[y:y + TILE, x:x + TILE]
            ph, pw = part.shape[:2]
            ry = np.minimum(np.arange(ph) + 1, np.arange(ph)[::-1] + 1)
            rx = np.minimum(np.arange(pw) + 1, np.arange(pw)[::-1] + 1)
            m = np.minimum(np.minimum(ry[:, None], rx[None]), OVERLAP)[..., None].astype(np.float32)
            out, peak = nafnet_with_peak(part, "nafnet_deblur")
            bad += peak > PEAK_LIMIT
            plain[y:y + ph, x:x + pw] += out * m
            guarded[y:y + ph, x:x + pw] += (part if peak > PEAK_LIMIT else out) * m
            weight[y:y + ph, x:x + pw] += m
    done = lambda a: (a / weight + 0.5).astype(np.uint8)
    return done(plain), done(guarded), bad, len(ys) * len(xs)


def load(path, long_side, rotate):
    img = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
    if rotate:
        img = np.ascontiguousarray(np.rot90(img, rotate // 90))
    scale = long_side / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--long-side", type=int, default=1600)
    ap.add_argument("--save", type=Path, help="also write the restored images here")
    args = ap.parse_args()
    truth = json.loads((args.folder / "photos.json").read_text(encoding="utf-8"))
    rows = []
    for name, entry in truth.items():
        entry = entry if isinstance(entry, dict) else {"text": entry}
        t = time.time()
        img = load(args.folder / name, args.long_side, entry.get("rotate", 0))
        plain, guarded, bad, tiles = deblur_tiled(img)
        versions = {"none": img, "classic_deblur": restore(img, "classic_deblur"),
                    "nafnet_deblur": plain, "guarded_nafnet_deblur": guarded}
        for method, out in versions.items():
            if args.save:
                args.save.mkdir(parents=True, exist_ok=True)
                Image.fromarray(out).save(args.save / f"{Path(name).stem}.{method}.png")
            for engine, read in ocr.PAGE.items():
                s = metrics.word_f1(entry["text"], read(out))
                rows.append({"photo": name, "method": method, "ocr": engine,
                             "diverged_tiles": f"{bad}/{tiles}",
                             **{k: round(v, 4) for k, v in s.items()}})
        print(f"{name}: {time.time() - t:.0f} s, diverged {bad}/{tiles}", *(
            f"{r['ocr']}/{r['method']}={r['f1']:.3f}" for r in rows[-8:]), flush=True)
        with open(ROOT / "results" / "photos.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
