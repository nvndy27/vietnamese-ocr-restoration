"""Damages every page, restores it, reads it with both OCR engines, stores one row per line.

    python scripts/run_synthetic.py              # everything
    python scripts/run_synthetic.py --shard 0/2  # split the pages over two processes
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vor import metrics, ocr
from vor.degrade import CONDITIONS, degrade
from vor.pages import ROOT, crop, load_pages, page_image
from vor.restore import MODELS, nafnet_with_peak, restore

FIELDS = ["page", "line", "condition", "method", "ocr", "psnr", "peak", "edits", "diacritic", "other",
          "ref_len", "ref", "hyp"]


def methods_for(condition):
    if condition == "clean":
        return ["none", "nafnet_denoise", "nafnet_deblur"]
    kind = "denoise" if CONDITIONS[condition][0] == "noise" else "deblur"
    return ["none", f"classic_{kind}", f"nafnet_{kind}"]


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    k, n = map(int, args.shard.split("/"))
    out = ROOT / "results" / ("synthetic.csv" if n == 1 else f"synthetic.part{k}.csv")
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for i, page in enumerate(load_pages()):
            if i % n != k:
                continue
            t, clean = time.time(), page_image(page)
            for c, condition in enumerate(["clean", *CONDITIONS]):
                rng = np.random.default_rng([i, c])
                bad = clean if condition == "clean" else degrade(clean, condition, rng)
                for method in methods_for(condition):
                    peak = ""
                    if method in MODELS:
                        img, peak = nafnet_with_peak(bad, method)
                    else:
                        img = restore(bad, method)
                    p = round(psnr(img, clean), 2)
                    for j, line in enumerate(page["lines"]):
                        piece = crop(img, line["box"])
                        for engine, read in ocr.LINE.items():
                            hyp = metrics.normalize(read(piece))
                            s = metrics.score(line["text"], hyp)
                            w.writerow({"page": page["id"], "line": j, "condition": condition,
                                        "method": method, "ocr": engine, "psnr": p, "peak": peak and round(peak, 3), **s,
                                        "ref": metrics.normalize(line["text"]), "hyp": hyp})
            f.flush()
            print(f"{page['id']} done in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
