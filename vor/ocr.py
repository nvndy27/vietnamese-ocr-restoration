"""Two independent OCR engines with Vietnamese support."""
import os
import warnings
from pathlib import Path

import cv2
import numpy as np
import pytesseract

warnings.filterwarnings("ignore", module="torch")
os.environ.setdefault("OMP_THREAD_LIMIT", "1")
WEIGHTS = Path(__file__).resolve().parent.parent / "weights"
_reader = {}


def tesseract_line(img):
    return pytesseract.image_to_string(img, lang="vie", config="--psm 7").strip()


def tesseract_page(img):
    return pytesseract.image_to_string(img, lang="vie", config="--psm 3").strip()


def _easyocr(detector):
    if detector not in _reader:
        import easyocr
        _reader[detector] = easyocr.Reader(
            ["vi"], gpu=False, detector=detector, verbose=False,
            model_storage_directory=str(WEIGHTS), user_network_directory=str(WEIGHTS))
    return _reader[detector]


def easyocr_line(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    out = _easyocr(False).recognize(gray, horizontal_list=[[0, w, 0, h]], free_list=[], detail=0)
    return " ".join(out).strip()


def easyocr_page(img):
    out = _easyocr(True).readtext(np.ascontiguousarray(img), detail=0)
    return " ".join(out).strip()


LINE = {"tesseract": tesseract_line, "easyocr": easyocr_line}
PAGE = {"tesseract": tesseract_page, "easyocr": easyocr_page}
