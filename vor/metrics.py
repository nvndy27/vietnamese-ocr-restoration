"""Character error rate with a separate count of diacritic-only mistakes."""
import re
import unicodedata
from collections import Counter

_NOT_MARKS = {"đ": "d", "Đ": "D"}


def normalize(text: str) -> str:
    """NFC, one space between words. Case, punctuation and diacritics are kept."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def strip_diacritics(text: str) -> str:
    """'Đường' -> 'Duong'."""
    decomposed = unicodedata.normalize("NFD", text)
    kept = "".join(c for c in decomposed if not unicodedata.combining(c))
    return "".join(_NOT_MARKS.get(c, c) for c in kept)


def align(ref: str, hyp: str) -> dict:
    """Levenshtein alignment. Returns the number of edits by type.

    `diacritic` counts substitutions where the base letter is right and only the
    marks differ (ở -> o, đ -> d). Ties prefer those, so the count is the largest one
    consistent with the minimum edit distance.
    """
    n, m = len(ref), len(hyp)
    base_ref = [strip_diacritics(c) for c in ref]
    base_hyp = [strip_diacritics(c) for c in hyp]
    # Each cell holds (distance, -diacritic substitutions), compared as a tuple.
    prev = [(j, 0) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0)]
        for j in range(1, m + 1):
            d, k = prev[j - 1]
            if ref[i - 1] == hyp[j - 1]:
                best = (d, k)
            elif base_ref[i - 1] == base_hyp[j - 1]:
                best = (d + 1, k - 1)
            else:
                best = (d + 1, k)
            up, left = prev[j], cur[j - 1]
            best = min(best, (up[0] + 1, up[1]), (left[0] + 1, left[1]))
            cur.append(best)
        prev = cur
    dist, neg = prev[m]
    return {"edits": dist, "diacritic": -neg, "other": dist + neg, "ref_len": n}


def score(ref: str, hyp: str) -> dict:
    return align(normalize(ref), normalize(hyp))


def words(text: str) -> list:
    """Lower-cased words without surrounding punctuation, for page-level scoring."""
    return re.findall(r"\w+", normalize(text).lower())


def word_f1(ref: str, hyp: str) -> dict:
    """Order-free word overlap. Used on photos, where reading order is ambiguous."""
    r, h = Counter(words(ref)), Counter(words(hyp))
    hit = sum((r & h).values())
    p = hit / max(1, sum(h.values()))
    q = hit / max(1, sum(r.values()))
    return {"precision": p, "recall": q, "f1": 2 * p * q / (p + q) if p + q else 0.0}
