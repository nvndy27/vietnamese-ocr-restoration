"""Builds data/pages.json from UD_Vietnamese-VTB (CC BY-SA 4.0).

    git clone --depth 1 https://github.com/UniversalDependencies/UD_Vietnamese-VTB
    python scripts/make_pages.py UD_Vietnamese-VTB
"""
import json
import random
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vor.pages import PAGES, ROOT

FAMILIES = ["Liberation Serif", "Liberation Sans", "DejaVu Sans", "DejaVu Serif",
            "Source Sans 3", "Montserrat", "Lora", "Inter"]
N_PAGES, LINES_PER_PAGE = 20, 8
WIDTH, HEIGHT = 768, 448


def font_file(family):
    out = subprocess.run(["fc-match", "-f", "%{family}|%{file}", f"{family}:style=Regular:lang=vi"],
                         capture_output=True, text=True, check=True).stdout
    name, path = out.split("|")
    assert family in name, f"{family} is not installed (got {name})"
    return path


def detokenize(text):
    """The treebank puts spaces around punctuation: 'gia vị , hàng' -> 'gia vị, hàng'."""
    text = re.sub(r"\s+([.,;:!?)%])", r"\1", text)
    return re.sub(r"\(\s+", "(", text)


def render(path, size, lines, seed):
    """Dark grey text on slightly tinted paper, plus one box per line."""
    rng = np.random.default_rng(seed)
    paper, ink = int(rng.integers(225, 250)), int(rng.integers(10, 60))
    tint = tuple(int(np.clip(paper + t, 0, 255)) for t in rng.integers(-6, 7, 3))
    img = Image.new("RGB", (WIDTH, HEIGHT), tint)
    draw, font = ImageDraw.Draw(img), ImageFont.truetype(path, size)
    step, out = HEIGHT // LINES_PER_PAGE, []
    for i, text in enumerate(lines):
        mid = step * i + step // 2
        draw.text((24, mid), text, font=font, fill=(ink,) * 3, anchor="lm")
        x1 = draw.textbbox((24, mid), text, font=font, anchor="lm")[2]
        out.append({"text": text, "box": [8, step * i, min(WIDTH, int(x1) + 16), step * (i + 1)]})
    return img, out


def main(corpus):
    ok = re.compile(r"[\w\s.,;:!?()%/-]+")
    found = set()
    for f in sorted(Path(corpus).glob("*.conllu")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.startswith("# text = "):
                t = detokenize(unicodedata.normalize("NFC", line[9:]).strip())
                if ok.fullmatch(t) and "_" not in t and len(t) >= 20:
                    found.add(t)
    rng = random.Random(2026)
    pool = sorted(found)
    rng.shuffle(pool)
    pages, k = [], 0
    for p in range(N_PAGES):
        path, size = font_file(FAMILIES[p % len(FAMILIES)]), rng.choice([26, 28, 30, 32])
        font, lines = ImageFont.truetype(path, size), []
        while len(lines) < LINES_PER_PAGE:
            # Keep as many leading words of a sentence as fit on one line.
            out, target = "", WIDTH - 60
            for w in pool[k].split():
                if font.getlength((out + " " + w).strip()) > target:
                    break
                out = (out + " " + w).strip()
            k += 1
            if len(out) >= 20:
                lines.append(out)
        img, lines = render(path, size, lines, p)
        PAGES.mkdir(parents=True, exist_ok=True)
        img.save(PAGES / f"p{p:02d}.png")
        pages.append({"id": f"p{p:02d}", "font": FAMILIES[p % len(FAMILIES)], "size": size,
                      "lines": lines})
    dst = ROOT / "data" / "pages.json"
    dst.write_text(json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8")
    text = [l["text"] for p in pages for l in p["lines"]]
    print(f"{len(pages)} pages, {len(text)} lines, {sum(map(len, text))} characters -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1])
