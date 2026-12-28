"""Fetches the 12 real photos and their transcripts from MDPBench (Apache-2.0).

    pip install huggingface_hub
    python scripts/get_photos.py        # writes data/photos/

https://huggingface.co/datasets/Delores-Lin/MDPBench
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vor.pages import ROOT

REPO = "Delores-Lin/MDPBench"
PHOTOS = [
    "vi_book_49_bend-in_blur_crease_indoor_light_top.jpg",
    "vi_book_49_blur_crease_hold_outdoor_light_top.jpg",
    "vi_exampaper_0_blur_hold_outdoor_right_light_wrinkle.jpg",
    "vi_report_30_bend-in_blur_crease_hold_indoor_shadow_light_top.jpg",
    "vi_report_30_bend-out_blur_crease_hold_indoor_shadow_light_top.jpg",
    "vi_textbook_39_bend-in_blur_hold_indoor_top.jpg",
    "vi_textbook_39_bend-out_blur_hold_indoor_shadow_top.jpg",
    "vi_textbook_40_bend-out_blur_crease_hold_outdoor_shadow_top.jpg",
    "vi_textbook_40_blur_crease_hold_indoor_shadow_top.jpg",
    "vi_textbook_40_blur_crease_indoor_top.jpg",
    "vi_textbook_41_bend-out_blur_hold_indoor_shadow_top.jpg",
    "vi_textbook_42_bend-out_blur_hold_indoor_shadow_top.jpg",
]
ROTATE = {"vi_exampaper_0_blur_hold_outdoor_right_light_wrinkle.jpg": 90}  # degrees, counter-clockwise


def transcripts(records):
    """{photo name: page text}. The labels are text blocks with their page image name."""
    text = {}
    for rec in records:
        name = rec["page_info"]["image_path"]
        if name in PHOTOS:
            text[name] = "\n".join(b["text"] for b in rec["layout_dets"] if b.get("text"))
    return text


def main():
    from huggingface_hub import hf_hub_download

    out = ROOT / "data" / "photos"
    out.mkdir(parents=True, exist_ok=True)
    labels = hf_hub_download(REPO, "MDPBench_public.json", repo_type="dataset")
    text = transcripts(json.loads(Path(labels).read_text(encoding="utf-8")))
    entries = {}
    for name in PHOTOS:
        src = hf_hub_download(REPO, f"MDPBench_img_public/{name}", repo_type="dataset")
        shutil.copy(src, out / name)
        entries[name] = {"text": text[name], **({"rotate": ROTATE[name]} if name in ROTATE else {})}
    (out / "photos.json").write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(entries), "photos in", out)


if __name__ == "__main__":
    main()
