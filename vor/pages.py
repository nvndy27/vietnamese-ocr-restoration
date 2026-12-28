"""The clean test pages stored in data/ (built once by scripts/make_pages.py)."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PAGES = ROOT / "data" / "pages"


def load_pages():
    """[{"id", "font", "size", "lines": [{"text", "box": [x0, y0, x1, y1]}]}, ...]"""
    return json.loads((ROOT / "data" / "pages.json").read_text(encoding="utf-8"))


def page_image(page):
    return np.asarray(Image.open(PAGES / f"{page['id']}.png").convert("RGB"))


def crop(img, box):
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]
