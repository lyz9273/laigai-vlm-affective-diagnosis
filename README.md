# Decomposing category bias and intensity ranking errors in vision–language affective prediction

Code and derived results for the study of how vision–language models (VLMs) rate
images on continuous affective dimensions, and why a high aggregate correlation can
coexist with poor ranking of intensity *within* an emotion category.

The repository holds the analysis code and our model predictions. It does not hold the
human affective ratings, which belong to the image sets and are licensed; see *Human
ratings are not included* below for what that means for reproduction.

## What the study measures

Two failure modes are separated:

- **Category-conditional mean bias** — an emotion category shifts predicted ratings
  as a block. Of 66 category × dimension cells on LAI-GAI, 54 have a Benjamini–Hochberg
  adjusted bootstrap *p* < 0.05.
- **Within-category ranking failure** — once the category is held fixed, the model
  orders images by intensity far less well than the aggregate correlation suggests.

Post-hoc per-category calibration corrects the first and leaves the second essentially
unchanged. A linear probe on frozen vision features recovers part of the within-category
ordering that the model's own ratings do not express.

## Data

The image sets are **not redistributed here** and cannot be:

| Dataset | Access |
|---|---|
| LAI-GAI | From its original distributor, under the applicable terms |
| IAPS | Signed request / licence agreement with the distributor |
| NAPS | Signed request / licence agreement with the distributor |

`results/` contains the model predictions and derived statistics, which are ours to
share. `data/splits/` is not included because the split files carry the human norms.

### Human ratings are not included

The per-image human affective ratings are the normative data of the three image sets,
not our output, and IAPS and NAPS are licensed on terms that do not permit
redistribution. Every per-image file here therefore has the `gt` column removed, along
with `signed_error` and `abs_error`, which would otherwise reconstruct it exactly
(`gt = pred_mean - signed_error`).

What remains is our own: the model predictions, and aggregate statistics already
reported in the article — category and dimension means over at least ten images each.
Individual ratings cannot be recovered from them.

Every reported result measures agreement between predictions and human ratings, so the
analysis scripts all need the norms and none will run on this repository alone. Obtain
the norms from the distributor and join them on `image_path`, which holds the image file
name as its join key; the scripts read the ratings from a `gt` column and work unchanged
once it is restored.

## Layout

```
scripts/
  build_vlm_splits.py          dataset assembly and split construction
  phase1/                      zero-shot evaluation, calibration, bias analysis
  phase2/                      within-category analysis, quadrant partitions,
                               closed-loop calibration, tertile recall
  phase3/                      prompt interventions (CoT, multi-turn, factorial)
  phase4/                      second-VLM replication (Qwen2-VL-7B)
  phase4b_heldout/             held-out validation on 367 post-benchmark images
  phase5/                      frozen-feature extraction and the ridge probe
  analysis/                    category-bias table, matched-n replication
results/
  phase1/ … phase4/, heldout/  predictions and derived statistics
```

## Reproducing the reported numbers

These run on CPU from the stored predictions, once the human ratings have been restored
as described above:

```bash
python scripts/analysis/category_bias_table.py       # 66-cell bias matrix, CIs, BH
python scripts/phase2/within_category_bootstrap.py   # within-category collapse
python scripts/phase5/ridge_within_category.py       # frozen-feature probe
```

Regenerating predictions requires the images and one GPU:

```bash
python scripts/phase1/eval_save_predictions.py \
    --dataset laigai --model_id OpenGVLab/InternVL3_5-8B \
    --output_dir results/phase1/laigai_zs \
    --n_samples 5 --temperature 0.5 --gen_seed 42
```

Protocol constants are fixed across every model and dataset: five independent
generations per query at temperature 0.5, seed 42, and the same prompt templates.
Ratings are elicited on each dataset's native response scale — 1–7 for LAI-GAI, 1–9
for IAPS and NAPS.

### Paths

The scripts carry the absolute paths of the working tree they were run in, as a `ROOT`
constant near the top of each file. Point `ROOT` at your own checkout before running
them; nothing else depends on the original location.

## Requirements

Python 3.10, PyTorch 2.5, transformers 4.52, scikit-learn, scipy, pandas, numpy.
See `requirements.txt`.

## Citation

Li, Y.-Z., Balakrishnan, V., Mewada, A., Nowicki, F., & Behnke, M. Decomposing
category bias and intensity ranking errors in vision–language affective prediction.
Under review.

## Licence

Code is released under the MIT + NO CLAUDE License (MITNC-1.0)
(see `LICENSE`). Derived predictions and
statistics in `results/` are released under CC BY 4.0. Neither covers the underlying
image sets, which remain under their distributors' terms.
