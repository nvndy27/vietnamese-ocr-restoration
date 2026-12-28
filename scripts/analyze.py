"""Turns results/*.csv into results/summary.csv, results/photos_summary.csv and figures/*.png."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vor.degrade import CONDITIONS, degrade
from vor.pages import ROOT, crop, load_pages, page_image
from vor.restore import PEAK_LIMIT

RES, FIG = ROOT / "results", ROOT / "figures"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
STYLE = {"none": ("#257de0", "o", "No restoration"), "classic": ("#00b894", "s", "Classical filter"),
         "nafnet": ("#f47230", "D", "NAFNet"),
         "guarded": ("#6a4ce2", "^", "NAFNet with divergence check")}
ENGINES = {"tesseract": "Tesseract", "easyocr": "EasyOCR"}
UNITS = {"noise": "Noise (σ, grey levels)", "motion": "Motion blur (length, px)",
         "defocus": "Out of focus (radius, px)"}
BOOT = 5000


def read_rows():
    files = [RES / "synthetic.csv"] if (RES / "synthetic.csv").exists() else sorted(RES.glob("synthetic.part*.csv"))
    rows = []
    for f in files:
        with open(f, encoding="utf-8") as h:
            rows += list(csv.DictReader(h))
    # The guarded variant keeps the input when NAFNet diverges, so its result on a page is
    # exactly the "none" row or the NAFNet row. No extra run is needed.
    key = lambda r: (r["page"], r["line"], r["condition"], r["ocr"])
    plain = {key(r): r for r in rows if r["method"] == "none"}
    for r in [r for r in rows if r["method"] == "nafnet_deblur"]:
        src = r if float(r["peak"]) <= PEAK_LIMIT else plain[key(r)]
        rows.append({**src, "method": "guarded_nafnet_deblur", "peak": r["peak"]})
    return rows


def summarize(rows):
    pages = sorted({r["page"] for r in rows})
    idx = {p: i for i, p in enumerate(pages)}
    cell = defaultdict(lambda: np.zeros((len(pages), 4)))
    psnr = defaultdict(dict)
    for r in rows:
        key = (r["condition"], r["method"], r["ocr"])
        cell[key][idx[r["page"]]] += [int(r["edits"]), int(r["ref_len"]), int(r["diacritic"]), 1]
        psnr[key][r["page"]] = float(r["psnr"])
    # Pages are the independent unit: one page = one font, one damage draw.
    pick = np.random.default_rng(0).integers(0, len(pages), (BOOT, len(pages)))
    out = []
    for (cond, method, eng), a in cell.items():
        base = cell[(cond, "none", eng)]
        cer = lambda m: 100 * m[..., 0].sum(-1) / m[..., 1].sum(-1)
        diff = cer(a[pick]) - cer(base[pick])
        lo, hi = np.percentile(diff, [2.5, 97.5])
        clo, chi = np.percentile(cer(a[pick]), [2.5, 97.5])
        out.append({"condition": cond, "method": method, "ocr": eng, "lines": int(a[:, 3].sum()),
                    "psnr": round(np.mean(list(psnr[(cond, method, eng)].values())), 2),
                    "cer": round(cer(a), 2), "cer_lo": round(clo, 2), "cer_hi": round(chi, 2),
                    "change": round(cer(a) - cer(base), 2), "change_lo": round(lo, 2),
                    "change_hi": round(hi, 2),
                    "edits": int(a[:, 0].sum()), "diacritic_edits": int(a[:, 2].sum()),
                    "diacritic_share": round(100 * a[:, 2].sum() / max(1, a[:, 0].sum()), 1)})
    order = ["clean", *CONDITIONS]
    out.sort(key=lambda r: (r["ocr"], order.index(r["condition"]), r["method"] != "none", r["method"]))
    return out, len(pages)


def save(rows, name):
    with open(RES / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def fig_cer(summary, n_pages):
    get = {(r["condition"], r["method"].split("_")[0], r["ocr"]): r for r in summary
           if r["condition"] != "clean"}
    clean = {r["ocr"]: r["cer"] for r in summary if r["condition"] == "clean" and r["method"] == "none"}
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.6), sharey=True, facecolor=SURFACE)
    for i, eng in enumerate(ENGINES):
        for j, fam in enumerate(UNITS):
            ax = axes[i, j]
            ax.set_facecolor(SURFACE)
            conds = [c for c, (f, _) in CONDITIONS.items() if f == fam]
            x = np.arange(len(conds))
            ax.axhline(clean[eng], color=MUTED, lw=1, ls=(0, (2, 3)))
            for m, (color, mark, label) in STYLE.items():
                if (conds[0], m, eng) not in get:
                    continue  # the check only matters for the deblurring model
                rs = [get[(c, m, eng)] for c in conds]
                y = [r["cer"] for r in rs]
                ax.fill_between(x, [r["cer_lo"] for r in rs], [r["cer_hi"] for r in rs],
                                color=color, alpha=.12, lw=0)
                ax.plot(x, y, color=color, lw=2, marker=mark, ms=8, mec=SURFACE, mew=1.5, label=label)
            ax.set_xticks(x, [str(CONDITIONS[c][1]) for c in conds])
            ax.set_xlim(-.25, 2.25)
            ax.set_ylim(0, 100)
            ax.grid(axis="y", color=GRID, lw=.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, colors=MUTED)
            ax.spines[:].set_visible(False)
            if i == 0:
                ax.set_title(UNITS[fam].split(" (")[0], loc="left", color=INK, fontsize=11, weight="bold")
            else:
                ax.set_xlabel(UNITS[fam].split(" (")[1].rstrip(")"), color=MUTED)
            if j == 0:
                ax.set_ylabel(f"{ENGINES[eng]}\ncharacter error rate, %", color=INK)
    h, l = axes[0, 1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(.055, .955), labelcolor=INK)
    fig.suptitle("Character error rate after damage and restoration (lower is better)", x=.065, y=.985,
                 ha="left", color=INK, fontsize=13, weight="bold")
    fig.text(.065, .012, f"{n_pages * 8} lines on {n_pages} pages per point. Bands: 95% bootstrap interval over pages. "
             "Dotted line: undamaged pages.", color=MUTED, fontsize=8.5)
    fig.tight_layout(rect=(0, .03, 1, .93))
    fig.savefig(FIG / "cer.png", dpi=160)
    plt.close(fig)


def fig_photos():
    with open(RES / "photos.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    names = sorted({r["photo"] for r in rows})
    val = {(r["photo"], r["method"], r["ocr"]): 100 * float(r["f1"]) for r in rows}
    # Several photos show the same page, so resample pages rather than photos.
    source = ["_".join(n.split("_")[:3]) for n in names]
    groups = [np.array([s == g for s in source], float) for g in sorted(set(source))]
    pick = np.random.default_rng(0).integers(0, len(groups), (BOOT, len(groups)))
    count = np.array(groups)[pick].sum(1)  # how often each photo is drawn
    out = []
    for eng in ENGINES:
        base = np.array([val[(n, "none", eng)] for n in names])
        for m in ["none", "classic_deblur", "nafnet_deblur", "guarded_nafnet_deblur"]:
            a = np.array([val[(n, m, eng)] for n in names])
            lo, hi = np.percentile((count @ (a - base)) / count.sum(1), [2.5, 97.5])
            out.append({"ocr": eng, "method": m, "photos": len(names), "pages": len(groups), "mean_f1": round(a.mean(), 1),
                        "change": round((a - base).mean(), 1), "change_lo": round(lo, 1),
                        "change_hi": round(hi, 1), "better": int((a > base + .05).sum()),
                        "worse": int((a < base - .05).sum())})
    save(out, "photos_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.9), sharey=True, facecolor=SURFACE)
    order = sorted(names, key=lambda n: val[(n, "none", "easyocr")])
    for ax, eng in zip(axes, ENGINES):
        ax.set_facecolor(SURFACE)
        for y, n in enumerate(order):
            a, b, c = (val[(n, m, eng)] for m in ("none", "nafnet_deblur", "guarded_nafnet_deblur"))
            ax.plot([min(a, b, c), max(a, b, c)], [y, y], color=GRID, lw=3, zorder=1)
            ax.scatter(a, y, s=64, color=STYLE["none"][0], marker="o", ec=SURFACE, lw=1.5, zorder=2,
                       label="No restoration" if y == 0 else None)
            ax.scatter(b, y, s=58, color=STYLE["nafnet"][0], marker="D", ec=SURFACE, lw=1.5, zorder=3,
                       label="NAFNet" if y == 0 else None)
            ax.scatter(c, y, s=70, color=STYLE["guarded"][0], marker="^", ec=SURFACE, lw=1.5, zorder=4,
                       label="NAFNet with divergence check" if y == 0 else None)
        ax.set_title(ENGINES[eng], loc="left", color=INK, fontsize=11, weight="bold")
        ax.set_yticks(range(len(order)), [f"Photo {i + 1}" for i in range(len(order))])
        ax.set_ylim(-.6, len(order) - .4)
        ax.set_xlim(-3, 100)
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=MUTED)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Word F1, % (higher is better)", color=MUTED)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=3, frameon=False, bbox_to_anchor=(.055, .945), labelcolor=INK)
    fig.suptitle(f"{len(names)} real blurry photos of Vietnamese pages", x=.065, y=.98, ha="left",
                 color=INK, fontsize=13, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, .91))
    fig.savefig(FIG / "photos.png", dpi=160)
    plt.close(fig)
    return out


def fig_examples(rows):
    """One line per damage type, before and after, with what the OCR read."""
    from vor.restore import restore
    pages = {p["id"]: (i, p) for i, p in enumerate(load_pages())}
    hyp = {(r["page"], r["line"], r["condition"], r["method"], r["ocr"]): r for r in rows}
    show = [("noise_50", "p00", 0), ("motion_9", "p00", 0), ("defocus_4", "p00", 0)]
    fig, axes = plt.subplots(len(show), 2, figsize=(11, 1.15 * len(show)), facecolor=SURFACE)
    names = ["clean", *CONDITIONS]
    for (cond, pid, line), ax_row in zip(show, axes):
        i, page = pages[pid]
        bad = degrade(page_image(page), cond, np.random.default_rng([i, names.index(cond)]))
        kind = "denoise" if cond.startswith("noise") else "deblur"
        for ax, method, title in zip(ax_row, ["none", f"nafnet_{kind}"], ["Damaged", "NAFNet"]):
            ax.imshow(crop(restore(bad, method), page["lines"][line]["box"]))
            r = hyp[(pid, str(line), cond, method, "easyocr")]
            ax.set_title(f"{title}, {cond.replace('_', ' ')}", loc="left", fontsize=9, color=INK, weight="bold")
            ax.set_xlabel(f"EasyOCR: {r['hyp'][:75]}", loc="left", fontsize=8, color=MUTED)
            ax.set_xticks([]), ax.set_yticks([])
            ax.spines[:].set_color(GRID)
    fig.tight_layout()
    fig.savefig(FIG / "examples.png", dpi=150)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    rows = read_rows()
    summary, n_pages = summarize(rows)
    save(summary, "summary.csv")
    for r in summary:
        print(f"{r['ocr']:9} {r['condition']:10} {r['method']:16} PSNR {r['psnr']:5.1f}  CER {r['cer']:5.1f}"
              f"  change {r['change']:+6.1f} [{r['change_lo']:+.1f}, {r['change_hi']:+.1f}]"
              f"  diacritic {r['diacritic_share']:.0f}%")
    fig_cer(summary, n_pages)
    fig_examples(rows)
    if (RES / "photos.csv").exists():
        for r in fig_photos():
            print({k: (v if isinstance(v, (str, int)) else float(v)) for k, v in r.items()})


if __name__ == "__main__":
    main()
