# Does image restoration help Vietnamese OCR?

Cleaning up a blurry or noisy photo before OCR sounds like an obvious win. For Vietnamese it is less obvious,
because one small mark changes the word: *ma, má, mà, mả, mã, mạ*. This project measures what
[NAFNet](https://github.com/megvii-research/NAFNet), an image restoration network, does to two OCR engines
on 180 damaged pages and 12 real photos.

**Short answer: it helps with motion blur, it can hurt with noise, and it needs a safety check.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/cer-dark.png">
  <img alt="Character error rate before and after NAFNet for nine kinds of damage and two OCR engines" src="figures/cer-light.png">
</picture>

## What I found

**Removing motion blur works.** Under 13 px of blur, the character error rate (CER) drops from 66% to 15% for
Tesseract and from 80% to 19% for EasyOCR. Out-of-focus blur improves by 8 points at most, about the same as a
plain unsharp mask, because the model was trained on motion blur.

**Denoising helps one engine and hurts the other.** At noise σ 50, Tesseract goes from 60% to 4%, but
EasyOCR, which already copes with noise, goes from 3% to 11%. Of the errors EasyOCR makes after denoising, 65% are lost
or changed diacritics, such as *chết* → *chêt* and *đất* → *dất*.

**A better-looking image is not a more readable one.** In that same EasyOCR case, PSNR rises from 16.6 to 20.6 dB
while the error rate triples.

![Damaged lines, the same lines after NAFNet, and what EasyOCR read](figures/examples.png)

## The failure, and a one-line check

The deblurring model can destroy text that is already sharp. Its raw output, which should stay between about 0 and 1,
runs into the thousands. This happened on all 20 undamaged pages and 31 of 60 out-of-focus pages, and
the original NAFNet code does the same (compared on two pages).

The check: if the largest raw output is above 2, keep the input.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/divergence-dark.png">
  <img alt="Character error rate with no restoration, with the check, and without the check" src="figures/divergence-light.png">
</picture>

With it, deblurring never raised the average CER by more than 0.3 points in any condition tested.

## Real photos

Twelve photos of printed Vietnamese (7 different pages) from MDPBench, tagged as blurry by its authors.
Curved paper makes the reading order ambiguous, so the score is word F1, which ignores order.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/photos-dark.png">
  <img alt="Words read correctly on each of twelve photos, with and without the check" src="figures/photos-light.png">
</picture>

Where no ✕ is visible, the results with and without the check are almost identical.

| Word F1, % | No restoration | Unsharp mask | NAFNet | NAFNet + check |
| --- | ---: | ---: | ---: | ---: |
| Tesseract | 50 | 55 | 24 | **56** |
| EasyOCR | 39 | 43 | 23 | **47** |

With the check, EasyOCR improves on 11 of 12 photos and gets worse on none; Tesseract improves on 8 and gets worse on 2.
The unsharp mask gives a good part of the gain for almost no compute.

![A blurry photo that NAFNet improves and a fairly sharp one that it destroys](figures/photo_examples.png)

## Limits

- Rendered text is cleaner and flatter than a photo, and noise and blur were tested separately.
- 20 pages give wide intervals. Read the brackets, not only the averages.
- Two OCR engines. Recent vision-language OCR models were not tested and may behave differently.
- The limit of 2 for the check was set after seeing divergence on a few pages, not tuned further.
  On these pages, raw peaks were either below 1.8 or above 3.3.

## How it was measured

- **Pages:** 160 lines (7,656 characters) of real news sentences from UD_Vietnamese-VTB, rendered in 8 fonts at 26 to 32 px.
- **Damage:** Gaussian noise, straight motion blur at a random angle, and disk-shaped lens blur, three levels each.
  The whole page is damaged and restored, then cut into lines for OCR.
- **Restoration:** official NAFNet checkpoints, SIDD-width32 for noise and GoPro-width64 for blur, with the pooling
  from the official test configs. Baselines: OpenCV non-local means and an unsharp mask.
- **OCR:** Tesseract 5 (`vie`) and EasyOCR (`vi`), default settings, one line at a time.
- **CER:** Levenshtein distance divided by text length, after Unicode NFC. Case and punctuation count.
  A substitution counts as a *diacritic error* when the base letter is right and only the marks differ.
- **Photos:** scaled to 1600 px and restored in 768 px tiles, with the check applied per tile. The model diverged on 30 of 72 tiles.

<details>
<summary><b>Full results table</b></summary>

CER in %, lower is better. "Classical" is non-local means for noise and an unsharp mask for blur. "Checked" is NAFNet
with the check. Brackets: 95% interval of the change against no restoration, from a bootstrap over pages.
More columns in [`results/summary.csv`](results/summary.csv), photos in [`results/photos_summary.csv`](results/photos_summary.csv).

| Damage | OCR | No restoration | Classical | NAFNet | Checked |
| --- | --- | ---: | ---: | ---: | ---: |
| None (undamaged) | Tesseract | 0.2 |  | 91.2 [+81, +98] | 0.2 [0, 0] |
| None (undamaged) | EasyOCR | 1.7 |  | 89.9 [+78, +95] | 1.7 [0, 0] |
| Noise σ 25 | Tesseract | 2.9 | 1.5 [-5, +1] | 0.3 [-7, 0] |  |
| Noise σ 25 | EasyOCR | 1.8 | 7.4 [+1, +12] | 2.8 [0, +2] |  |
| Noise σ 50 | Tesseract | 60.3 | 10.9 [-64, -34] | 3.9 [-69, -44] |  |
| Noise σ 50 | EasyOCR | 3.3 | 19.4 [+7, +27] | 10.7 [+5, +10] |  |
| Noise σ 75 | Tesseract | 64.5 | 18.5 [-60, -31] | 28.6 [-51, -20] |  |
| Noise σ 75 | EasyOCR | 8.4 | 28.9 [+14, +27] | 38.8 [+22, +41] |  |
| Motion 5 px | Tesseract | 4.6 | 5.1 [0, +1] | 22.9 [+1, +38] | 1.8 [-4, -2] |
| Motion 5 px | EasyOCR | 19.0 | 19.6 [-1, +2] | 25.8 [-10, +26] | 7.2 [-17, -7] |
| Motion 9 px | Tesseract | 38.6 | 43.9 [+1, +10] | 16.5 [-32, -12] | 16.5 [-32, -12] |
| Motion 9 px | EasyOCR | 70.5 | 69.0 [-4, +1] | 24.6 [-59, -32] | 24.6 [-59, -32] |
| Motion 13 px | Tesseract | 66.3 | 67.6 [-2, +5] | 15.0 [-63, -39] | 14.5 [-63, -40] |
| Motion 13 px | EasyOCR | 80.0 | 80.6 [-1, +2] | 19.6 [-73, -46] | 19.3 [-73, -47] |
| Out of focus 3 px | Tesseract | 0.5 | 0.5 [0, 0] | 76.5 [+55, +94] | 0.8 [0, +1] |
| Out of focus 3 px | EasyOCR | 18.6 | 16.2 [-4, -1] | 75.7 [+37, +75] | 15.2 [-7, -1] |
| Out of focus 4 px | Tesseract | 3.5 | 3.5 [-1, +2] | 48.2 [+25, +66] | 2.9 [-2, 0] |
| Out of focus 4 px | EasyOCR | 45.1 | 37.8 [-12, -3] | 65.3 [+4, +37] | 36.7 [-14, -4] |
| Out of focus 5 px | Tesseract | 30.0 | 26.4 [-6, -1] | 42.4 [-2, +30] | 26.7 [-9, +2] |
| Out of focus 5 px | EasyOCR | 72.3 | 69.0 [-6, -1] | 70.2 [-9, +6] | 64.3 [-11, -5] |

</details>

## Run it

Needs Tesseract 5 with the `vie` language data.

```bash
pip install -r requirements.txt
python scripts/get_weights.py                # about 500 MB
python -m pytest tests
python scripts/run_synthetic.py              # about 45 minutes on 2 CPU cores
python scripts/analyze.py                    # tables and figures
```

To test your own photos, put them in a folder with a `photos.json` that maps each file name to its text,
then run `python scripts/run_photos.py <folder>`. `scripts/get_photos.py` is meant to fetch the 12 benchmark photos;
its label parsing was tested, the download itself was not.

Rerunning gives the same readings except on pages where NAFNet diverges, since those outputs depend on rounding.

| Path | What it holds |
| --- | --- |
| `vor/degrade.py` | noise, motion blur, lens blur |
| `vor/restore.py` | NAFNet, the divergence check, classical filters |
| `vor/metrics.py` | CER, diacritic errors, word F1 |
| `results/synthetic.csv` | every OCR reading, one row per line |

## Credits

NAFNet by Chen et al., ECCV 2022 (MIT). Checkpoints converted by
[nafnet-rs](https://github.com/jacobsparts/nafnet-rs). Sentences from
[UD_Vietnamese-VTB](https://github.com/UniversalDependencies/UD_Vietnamese-VTB) (CC BY-SA 4.0). Photos from
[MDPBench](https://huggingface.co/datasets/Delores-Lin/MDPBench) (Apache-2.0), not included here.

Project by [Nguyen Van Duy](https://github.com/nvndy27). Code, experiments and this text were produced with Claude (Anthropic).
