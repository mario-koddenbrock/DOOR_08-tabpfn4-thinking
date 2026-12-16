# When does TabPFN-4 Thinking pay off?

Entry for Advent of TabPFN-4, Door 08. Short answer: on our data, it depends on the dataset, and we could not find a rule that predicts when Thinking helps. Thinking gained on some tables and lost on others. The dataset features we tested did not separate the two.

The write-up is in [docs/WRITEUP.md](docs/WRITEUP.md).

## What we compared

- Plain TabPFN-4 (`model_path="v4_default"`) against TabPFN-4 with Thinking at effort `high`, on the same folds.
- 135 targets from RamanBench v1 (Raman spectroscopy tasks, 61 datasets), 3 outer folds each. Gain is the relative reduction in error: (plain error − Thinking error) / plain error. A target counts as "helped" or "hurt" when the change is more than 2%.
- A held-out check on four datasets, chosen before running it, one per size band, 3 folds each.

Metrics: RMSE for regression, 1 − ROC AUC for binary classification, log loss for multiclass.

## Results

Across the 135 targets, Thinking was better by more than 2% on 54 and worse on 49. The median change was +0.1%.

![Thinking vs plain by rows and features](analysis/v4_thinking_samples_features.png)

Each dot is one target. Blue: Thinking better. Red: Thinking worse. Dot area grows with the size of the gain, clipped at ±100%.

Gain by table size (129 targets with metadata):

| Rows | Targets | Median gain | Helped (>2%) | Hurt (<−2%) |
|---|---|---|---|---|
| under 100 | 35 | +1.4% | 16 | 9 |
| 100 to 300 | 42 | −1.5% | 11 | 18 |
| 300 to 1,000 | 23 | +6.6% | 16 | 4 |
| 1,000 and over | 29 | −3.5% | 10 | 16 |

The 300 to 1,000 band came from TabPFN-3.5 data and looked favourable on TabPFN-4 too. The 100 to 300 band flipped sign between the two models, so the pattern did not fully carry over.

Cost: a Thinking fit took a median 356 s per fold against 1.9 s for plain TabPFN-4.

### Held-out check

| Dataset | Rows | Metric | Mean gain | Folds Thinking won |
|---|---|---|---|---|
| amino_acids_leucine | 90 | RMSE | +1.2% | 3 of 3 |
| microgel_size_raw_fingerprint | 235 | RMSE | +1.2% | 3 of 3 |
| ionosphere | 351 | 1 − AUC | +11.6% | 3 of 3 |
| hair_dyes_sers | 1,713 | log loss | +88% (relative) | 3 of 3 |

Two datasets are over the 2% margin and two are not. hair_dyes_sers is above 1,000 rows, where the size pattern predicted a loss; it gained instead. Its absolute gap is about 0.0004, and its plain log losses sit near the clipping floor, so the 88% overstates the effect. Ionosphere has 117 test rows per fold, which is weak evidence.

### A negative result: dataset features do not predict the gain

We tested whether dataset properties could tell us in advance when Thinking helps.

- A decision tree on 12 unsupervised features scored 61.0% against 60.2% for guessing "Thinking does not help", with grouped cross-validation by dataset.
- A random forest on 90 unsupervised meta-features (118 targets, grouped 5-fold CV) had a held-out R² of −0.54, worse than guessing the mean gain. The two features with the highest permutation importance, `sp_baseline_area_ratio` and `sp_snr_db_median`, each correlate weakly with the gain (Spearman about 0.19, p about 0.04). With 90 features tested, that is not significant.
- Plain TabPFN-4, fitted on the same features and folds (5 fits, not Thinking), reached an R² of −0.07 against −0.05 for the mean guess.

![Top two meta features against the gain](analysis/v4_thinking_feature_importance.png)

The figure shows the two features with the highest importance. The importances are not reliable, so the figure shows the data, not a finding.

We cannot rule out a real signal with 46 datasets. We only say we did not find one.

## Limits

- The 135 targets are spectroscopy tasks, not general tabular data.
- Targets from one dataset are correlated, so the 300 to 1,000 band rests on about 11 datasets.
- Log loss can exaggerate gains near 0 or 1 probabilities.
- Table size is tangled with dataset family, so a size effect cannot be separated from a family effect with this data.
- The 2% margin is our choice. 32 of 135 targets fall inside it.
- Only effort `high` was tested.
- The API cost of the held-out run was not measured.

## Repository layout

- `analysis/`: scripts, committed result tables, and the figures above.
  - `v4_thinking_compare.py`: per-target gains from the RamanBench aggregate. Writes `v4_thinking_compare.csv`.
  - `v4_thinking_by_size.py`: the size bands and the rule check.
  - `v4_thinking_samples_features.py`: the samples-by-features figure.
  - `v4_thinking_feature_importance.py`: meta-feature importance and its figure.
  - `v4_thinking_tabpfn_gain.py`: plain TabPFN-4 predicting the gain (5 API fits).
  - `held_out_prepare.py`, `held_out_check.py`: the held-out check.
  - `thinking_tree_meta.py`, `supervised_fold_predictor.py`, `tabpfn35_meta_predictor.py`, `ramanbench_thinking_by_data.py`: the earlier TabPFN-3.5 analyses cited in the write-up.
  - `V4_THINKING_NOTES.md`: full notes, including the fold-check audit.
  - `data/datasets_meta.csv`: rows and features per dataset, copied from RamanBench's dataset table.
- `docs/`: the challenge brief and the write-up.
- `tests/`: checks for the held-out metrics and data.

## Setup

Python 3.11 and the packages pinned in `requirements.txt`:

```
python -m venv .venv   # or a conda environment
pip install -r requirements.txt
```

The TabPFN-4 scripts need a Prior Labs API token in the environment as `TABPFN_TOKEN`. Keep it out of the command line and out of the repo.

Some scripts read external inputs. Each reads a folder named in the environment:

- `RAMANBENCH_DIR`: a checkout of the RamanBench repository.
- `RAMANPREP_DIR`: the RamanPreprocessing output folder with the meta-feature tables (`results/analysis/study10_merged`).

A script that needs one of these stops with a message if it is not set.

## Run

Figures and tables from the committed results (no API calls, no external inputs):

```
python analysis/v4_thinking_by_size.py
python analysis/v4_thinking_samples_features.py
```

The held-out check, dry run first (no API calls):

```
python analysis/held_out_prepare.py          # needs RAMANBENCH_DIR; no API calls
python analysis/held_out_check.py --dry-run  # plan only
python analysis/held_out_check.py            # 24 fits; Thinking fits are spaced 125 s apart
```

Tests:

```
python -m pytest tests/
```

## Reproduce

The input is `analysis/data/ramanbench_v4_model_results_subset.csv`. It is a subset of the RamanBench aggregate `model_results.csv` (run `aggregated_20261211_stitched`): the 810 rows for TabPFN-V4 and TabPFN-V4-Thinking-high, 405 folds each, with all 13 columns unchanged. Every row was checked against the source. The RamanBench repository is MIT-licensed, and this subset is distributed under that licence.

Regenerate the per-target comparison, then the figures:

```
python analysis/v4_thinking_compare.py analysis/data/ramanbench_v4_model_results_subset.csv
python analysis/v4_thinking_by_size.py
python analysis/v4_thinking_samples_features.py
```

The first command rewrites `analysis/v4_thinking_compare.csv`; from this input it reproduces the committed file byte for byte.

## Notes

The full notes are in `analysis/V4_THINKING_NOTES.md`. They include the run plan, the check that the Thinking results were aligned to the canonical folds, and the limits.
