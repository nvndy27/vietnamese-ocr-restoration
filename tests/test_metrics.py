import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vor.degrade import disk_kernel, motion_kernel
from vor.metrics import normalize, score, strip_diacritics, word_f1


def test_strip():
    assert strip_diacritics("Đường phở Nguyễn Trãi") == "Duong pho Nguyen Trai"


def test_exact_and_unicode_forms():
    assert score("tiếng Việt", "tie\u0302\u0301ng  Vie\u0323\u0302t")["edits"] == 0


def test_diacritic_only():
    s = score("phở bò", "pho bo")
    assert (s["edits"], s["diacritic"], s["other"]) == (2, 2, 0)
    assert score("đi", "di")["diacritic"] == 1


def test_other_errors():
    s = score("Hà Nội", "Hà Nộl")
    assert (s["edits"], s["diacritic"], s["other"]) == (1, 0, 1)
    assert score("abc", "")["edits"] == 3
    assert score("abc", "xabc")["edits"] == 1


def test_case_counts():
    assert score("An", "an")["edits"] == 1 and score("An", "an")["diacritic"] == 0


def test_word_f1_ignores_order():
    assert word_f1("một hai ba", "ba, MỘT hai!")["f1"] == 1.0
    assert word_f1("một hai", "mot hai")["recall"] == 0.5


def test_kernels_sum_to_one():
    for k in [disk_kernel(3), motion_kernel(9, 30)]:
        assert np.isclose(k.sum(), 1) and (k >= 0).all()


def test_normalize():
    assert normalize("  a \n b ") == "a b"
