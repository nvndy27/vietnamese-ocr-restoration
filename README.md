# Does image restoration help Vietnamese OCR?

People often clean up a blurry or noisy photo before running OCR on it. This project measures
whether that works for Vietnamese, where small marks change the word: *ma, má, mà, mả, mã, mạ*.

Twenty clean pages were damaged in nine controlled ways, restored with
[NAFNet](https://github.com/megvii-research/NAFNet), and read by two OCR engines. The deblurring test was then
repeated on real blurry photos.

![Character error rate by damage type](figures/cer.png)

## Findings

1. **Deblurring helps a lot with camera shake.** With 13 px motion blur, the character error rate
   (CER) falls from 66% to 15% for Tesseract and from 80% to 20% for EasyOCR.
2. **Denoising helps one engine and hurts the other.** On the same noisy images (σ = 50), NAFNet takes
   Tesseract from 60% to 4%, but EasyOCR from 3% to 11%. EasyOCR already copes with
   noise, and 65% of its errors after denoising are lost or changed diacritics
   (*chết* → *chêt*, *đất* → *dất*).
3. **PSNR does not predict OCR quality.** In that EasyOCR case PSNR *rises* from 16.6 to 20.6 dB
   while the error rate triples.
4. **The deblurring model can destroy a page that is already sharp.** Its raw output diverges into the
   thousands instead of staying near 0 to 1. This happened on all 20 undamaged pages, and on
   31 of 60 out-of-focus pages. The original NAFNet code gives the same
   result (compared on two pages).
5. **A one-line check avoids that.** If the largest raw output is above 2, keep the input. With the check,
   deblurring never raised the average CER by more than 0.3 points in any condition, and on
   real photos it turns a loss into a gain.
6. **Out-of-focus blur stays hard.** Even with the check, NAFNet gains at most 8 points there, about the same
   as a plain unsharp mask. The model was trained on motion blur (GoPro).

![Examples](figures/examples.png)

## Real photos

Twelve photos of printed Vietnamese pages (7 different pages) from MDPBench, all tagged as blurry by its
authors, scaled to 1600 px. NAFNet runs on 768 px tiles. Curved paper makes reading order ambiguous, so the score is word F1:
the overlap between the words on the page and the words the OCR returned, ignoring order.

![Word F1 per photo](figures/photos.png)

| OCR | No restoration | Unsharp mask | NAFNet | NAFNet, checked |
| --- | ---: | ---: | ---: | ---: |
| Tesseract | 50 | 55 [+1, +8] | 24 [-45, -8] | 56 [+3, +8] |
| EasyOCR | 39 | 43 [+2, +6] | 23 [-38, +3] | 47 [+3, +14] |

The model diverged on 30 of 72 tiles. Without the check, the blurriest photos improve and the sharper ones are
destroyed. With the check, EasyOCR improves on 11 of 12 photos and gets worse on 0; Tesseract improves on 8 and gets
worse on 2. The unsharp mask gives a good part of the gain for almost no compute.

![Photo crops](figures/photo_examples.png)


## Results

CER in %, lower is better. "Checked" is NAFNet with the divergence check. Brackets: 95% interval of the change
against no restoration, from a bootstrap over pages. Full table: [`results/summary.csv`](results/summary.csv).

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

## How it was measured

- **Pages:** 160 lines (7,656 characters) of real news sentences from UD_Vietnamese-VTB, rendered in 8 fonts at 26 to 32 px.
- **Damage:** Gaussian noise, straight motion blur at a random angle, and disk-shaped lens blur, three levels each.
  The whole page is damaged and restored, then cut into lines for OCR.
- **Restoration:** official NAFNet checkpoints, SIDD-width32 for noise and GoPro-width64 for blur, with the pooling
  from the official test configs. Baselines: OpenCV non-local means and an unsharp mask.
- **OCR:** Tesseract 5 (`vie`) and EasyOCR (`vi`), default settings, one line at a time.
- **CER:** Levenshtein distance divided by text length, after Unicode NFC. Case and punctuation count.
  A substitution counts as a *diacritic error* when the base letter is right and only the marks differ.

## Limits

- Rendered text is cleaner and flatter than a photo, and noise and blur were tested separately.
- 20 pages give wide intervals. Read the brackets, not only the averages.
- Two OCR engines. Recent vision-language OCR models were not tested and may behave differently.
- The limit of 2 for the check was set after seeing divergence on a few pages, not tuned further.
  On these pages, raw peaks were either below 1.8 or above 3.3.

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
Code, experiments and this text were produced with Claude (Anthropic).
