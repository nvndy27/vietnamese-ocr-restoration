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
THEMES = {
    "light": dict(ink="#191919", muted="#666666", grid="#ececec", surface="#ffffff",
                  before="#9a9a9a", better="#257de0", worse="#f47230"),
    "dark": dict(ink="#efefef", muted="#9c9c9c", grid="#2a2f37", surface="#0d1117",
                 before="#8b929b", better="#338ced", worse="#e76624"),
}
plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
ENGINES = {"tesseract": "Tesseract", "easyocr": "EasyOCR"}
LABELS = {"clean": "Undamaged", "noise": "Noise, σ {}", "motion": "Motion blur, {} px",
          "defocus": "Out of focus, {} px"}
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
    return out


def save(rows, name):
    with open(RES / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def label(cond):
    fam, _, level = cond.partition("_")
    return LABELS[fam].format(level)


def number(v):
    return f"{v:.1f}"


def before_after_chart(name, title, subtitle, rows, xlabel, lower_is_better, legend, gaps=(), third=None):
    """Two panels (one per OCR engine): a grey dot (before), a coloured dot (after), and the values at the right.

    rows: [(row label, {engine: (before, after, optional third value)}), ...] from top to bottom.
    """
    ys, y = [], 0.0
    for i in range(len(rows)):
        y += 1.55 if i in gaps else 1.0
        ys.append(-y)
    height = 1.75 + 0.36 * (ys[0] - ys[-1] + 1)
    for theme, c in THEMES.items():
        fig, axes = plt.subplots(1, 2, figsize=(11, height), sharey=True, facecolor=c["surface"])
        fig.subplots_adjust(left=.155, right=.985, wspace=.10, top=1 - 1.28 / height, bottom=.62 / height)
        for ax, eng in zip(axes, ENGINES):
            ax.set_facecolor(c["surface"])
            for (_, vals), y in zip(rows, ys):
                before, after, *rest = vals[eng]
                good = (after <= before) if lower_is_better else (after >= before)
                col = c["better"] if good else c["worse"]
                if rest and third:
                    ax.plot([before, rest[0]], [y, y], color=c["grid"], lw=1.6, zorder=1)
                    ax.scatter(rest[0], y, marker="X", s=62, color=c["worse"], ec=c["surface"], lw=1, zorder=4)
                ax.plot([before, after], [y, y], color=col, lw=3.2, alpha=.45, solid_capstyle="butt", zorder=2)
                ax.scatter(before, y, s=48, color=c["before"], zorder=3, ec=c["surface"], lw=1.2)
                ax.scatter(after, y, s=78, color=col, zorder=5, ec=c["surface"], lw=1.2)
                ax.text(114, y, number(before), ha="right", va="center", color=c["muted"], fontsize=10)
                ax.text(118.3, y, "→", ha="center", va="center", color=c["muted"], fontsize=9)
                ax.text(133, y, number(after), ha="right", va="center", color=c["ink"], fontsize=10,
                        weight="bold")
            ax.set_xlim(-2, 134)
            ax.set_ylim(ys[-1] - .7, ys[0] + .7)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.set_yticks(ys, [r[0] for r in rows])
            ax.vlines([0, 25, 50, 75, 100], *ax.get_ylim(), color=c["grid"], lw=1, zorder=0)
            ax.tick_params(length=0, colors=c["muted"], labelsize=9.5, pad=6)
            for t in ax.get_yticklabels():
                t.set_color(c["ink"])
                t.set_fontsize(10.5)
            ax.spines[:].set_visible(False)
            ax.set_xlabel(xlabel, color=c["muted"], fontsize=9.5, x=52 / 136)
            ax.set_title(ENGINES[eng], loc="left", color=c["ink"], fontsize=12, weight="bold", pad=8)
        fig.text(.012, 1 - .30 / height, title, color=c["ink"], fontsize=15, weight="bold", va="center")
        fig.text(.012, 1 - .60 / height, subtitle, color=c["muted"], fontsize=10.5, va="center")
        x = .985
        for text, color, marker in reversed(legend):
            t = fig.text(x, 1 - .60 / height, text, color=c["muted"], fontsize=10, ha="right", va="center")
            box = t.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
            fig.add_artist(plt.Line2D([box.x0 - .011], [1 - .60 / height], marker=marker, color=c[color],
                                      ms=8, ls="", mec=c["surface"]))
            x = box.x0 - .032
        fig.savefig(FIG / f"{name}-{theme}.png", dpi=170, facecolor=c["surface"])
        plt.close(fig)


def fig_cer(summary):
    cer = {(r["condition"], r["method"], r["ocr"]): r["cer"] for r in summary}

    def row(cond, method, extra=None):
        return (label(cond), {e: (cer[(cond, "none", e)], cer[(cond, method, e)],
                                  *([cer[(cond, extra, e)]] if extra else [])) for e in ENGINES})

    rows = [row(c, "nafnet_denoise" if f == "noise" else "guarded_nafnet_deblur")
            for c, (f, _) in CONDITIONS.items()]
    before_after_chart("cer", "Removing motion blur helps both OCR engines; denoising helps only one",
                "Character error rate before → after NAFNet (deblurring uses the check). Lower is better.", rows,
                "Character error rate, %", True,
                [("damaged", "before", "o"), ("NAFNet helps", "better", "o"), ("NAFNet hurts", "worse", "o")],
                gaps=(3, 6))
    rows = [row(c, "guarded_nafnet_deblur", "nafnet_deblur")
            for c in ["clean", "motion_5", "defocus_3", "defocus_4", "defocus_5"]]
    before_after_chart("divergence", "Without a check, deblurring wrecks pages that are nearly sharp",
                "Character error rate before → after deblurring with the check. Lower is better.", rows,
                "Character error rate, %", True,
                [("no restoration", "before", "o"), ("with check (orange if worse)", "better", "o"), ("without check", "worse", "X")],
                third=True)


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

    order = sorted(names, key=lambda n: -val[(n, "none", "easyocr")])
    rows = [(f"Photo {i + 1}", {e: tuple(val[(n, m, e)] for m in ("none", "guarded_nafnet_deblur", "nafnet_deblur"))
                                for e in ENGINES}) for i, n in enumerate(order)]
    before_after_chart("photos", "On real photos, the check turns a loss into a gain",
                "Words read correctly (F1) before → after deblurring with the check. Higher is better.", rows,
                "Word F1, %", False,
                [("original", "before", "o"), ("with check (orange if worse)", "better", "o"), ("without check", "worse", "X")],
                third=True)
    return out


def fig_examples(rows):
    """One line per damage type, before and after, with what the OCR read."""
    from vor.restore import restore
    pages = {p["id"]: (i, p) for i, p in enumerate(load_pages())}
    hyp = {(r["page"], r["line"], r["condition"], r["method"], r["ocr"]): r for r in rows}
    show = [("noise_50", "p00", 0), ("motion_9", "p00", 0), ("defocus_4", "p00", 0)]
    INK, MUTED, GRID, SURFACE = (THEMES["light"][k] for k in ("ink", "muted", "grid", "surface"))
    fig, axes = plt.subplots(len(show), 2, figsize=(11, 1.15 * len(show)), facecolor=SURFACE)
    names = ["clean", *CONDITIONS]
    for (cond, pid, line), ax_row in zip(show, axes):
        i, page = pages[pid]
        bad = degrade(page_image(page), cond, np.random.default_rng([i, names.index(cond)]))
        kind = "denoise" if cond.startswith("noise") else "deblur"
        for ax, method, title in zip(ax_row, ["none", f"nafnet_{kind}"], ["Damaged", "After NAFNet, no check"]):
            ax.imshow(crop(restore(bad, method), page["lines"][line]["box"]))
            r = hyp[(pid, str(line), cond, method, "easyocr")]
            ax.set_title(f"{title}: {label(cond).lower()}" if method == "none" else title, loc="left", fontsize=9, color=INK, weight="bold")
            ax.set_xlabel(f"EasyOCR: {r['hyp'][:75]}", loc="left", fontsize=8, color=MUTED)
            ax.set_xticks([]), ax.set_yticks([])
            ax.spines[:].set_color(GRID)
    fig.tight_layout()
    fig.savefig(FIG / "examples.png", dpi=150)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    rows = read_rows()
    summary = summarize(rows)
    save(summary, "summary.csv")
    for r in summary:
        print(f"{r['ocr']:9} {r['condition']:10} {r['method']:16} PSNR {r['psnr']:5.1f}  CER {r['cer']:5.1f}"
              f"  change {r['change']:+6.1f} [{r['change_lo']:+.1f}, {r['change_hi']:+.1f}]"
              f"  diacritic {r['diacritic_share']:.0f}%")
    fig_cer(summary)
    fig_examples(rows)
    if (RES / "photos.csv").exists():
        for r in fig_photos():
            print({k: (v if isinstance(v, (str, int)) else float(v)) for k, v in r.items()})


if __name__ == "__main__":
    main()
