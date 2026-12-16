# Door 08: When does TabPFN-4 Thinking pay off?

Short answer: on our data, it depends on the dataset, and we could not find a rule that predicts
when it helps. Thinking gained on some tables and lost on others. The dataset features we
tested did not separate the two. Turning Thinking on blindly is not justified by this evidence.

## What we compared

- Plain TabPFN-4 (`v4_default`) against TabPFN-4 with Thinking at effort high, on the same folds.
- 135 targets from RamanBench (Raman spectroscopy tasks), 3 to 5 folds each. Gain is the relative
  reduction in error: (plain error − Thinking error) / plain error. A target counts as "helped" or
  "hurt" when the change is more than 2%.
- Four new held-out datasets, one per size band, 3 folds each, to test the pattern (see below).

## Results

Across the 135 targets, Thinking was better by more than 2% on 54 and worse on 49. The median
change was +0.1%. On the Elo leaderboard the two arms are tied.

By table size (rows per dataset, 129 targets with metadata):

| Rows | Targets | Median gain | Helped (>2%) | Hurt (<−2%) |
|---|---|---|---|---|
| under 100 | 35 | +1.4% | 16 | 9 |
| 100 to 300 | 42 | −1.5% | 11 | 18 |
| 300 to 1,000 | 23 | +6.6% | 16 | 4 |
| 1,000 and over | 29 | −3.5% | 10 | 16 |

The largest gains were log-loss targets on small cancer-cell tables, where predicted probabilities
sit near 0 or 1, so the relative gains are large. The largest losses were on large classification
tables: serum_prostate_cancer (12,601 rows), serum_alzheimer_disease (3,417 rows),
comfile_stroke (4,020 rows) and bacteria_identification (78,500 rows).

Cost: a Thinking fit took a median 356 s per fold against 1.9 s for plain TabPFN-4, about 185 times
as long.

## Trying to find a rule

We tried three ways to predict whether Thinking helps:

1. **Size bands.** The bands above came from TabPFN-3.5 data. The 300 to 1,000 band looked
   favourable on TabPFN-4 too. The 100 to 300 band flipped sign between the two models, so the
   pattern did not fully carry over. Guessing "helps above 300 rows, not below 1,000" gets 65.9%
   right on the 129 targets, against 58.9% for guessing the majority. That is in-sample: we chose
   the bands after looking at the same results.
2. **Decision trees on dataset meta-features** (12 unsupervised features such as size, dimensionality
   and class balance). Grouped cross-validation by dataset: depth 2 scores 55.1%, depth 3 scores
   61.0%, against 60.2% for guessing "Thinking does not help". No real skill.
3. **TabPFN-3.5 as the predictor** (analysis/tabpfn35_meta_predictor.py): 66.1% accuracy, the same
   as guessing "helps", and an AUC of 0.34, which ranks cases worse than chance. A per-fold
   supervised version scored 57% with AUC 0.46, also below what a rule needs.

So the features we have do not tell us when Thinking helps. We cannot rule out a real signal with
46 datasets, only say we did not find one.

## Held-out check

We picked one dataset per band before running anything and ran 3 folds each. This tests the
bands on data that did not set them.

| Dataset | Rows | Metric | Mean gain | Folds Thinking won |
|---|---|---|---|---|
| amino_acids_leucine | 90 | RMSE | +1.2% | 3 of 3 |
| microgel_size_raw_fingerprint | 235 | RMSE | +1.2% | 3 of 3 |
| ionosphere | 351 | 1 − AUC | +11.6% | 3 of 3 |
| hair_dyes_sers | 1,713 | log loss | +88% (relative) | 3 of 3 |

- Two datasets are over the 2% margin (ionosphere, hair_dyes_sers); two are not.
- hair_dyes_sers is above 1,000 rows, where the band predicted a loss. It gained instead. The
  absolute gap is about 0.0004, and plain log losses sit near the clipping floor, so the 88%
  overstates the effect.
- Microgel's plain RMSE is close to the target's standard deviation, so both arms sit near the mean.
- Ionosphere has 117 test rows per fold and 3 folds. That is weak evidence.

Four datasets cannot settle a rule. The check supports "Thinking's effect varies" more than any
size rule.

## Limits

- The 135 RamanBench targets are spectroscopy tasks, not general tabular data.
- Targets from one dataset are correlated, so the 300 to 1,000 band rests on about 11 datasets.
- Log loss can exaggerate gains near 0 or 1 probabilities. Two of the largest wins are log loss.
- Table size is tangled with dataset family (cancer-cell, serum and bioprocess groups), so a size
  effect cannot be separated from a family effect with this data.
- The 2% margin is our choice. 32 of 135 targets fall inside it.
- Thinking was aggregated with `--no-fold-check` for the 135-target run. We checked the folds
  afterwards: all 405 Thinking folds match the canonical folds. The re-aggregated record now
  includes that check.
- Only effort high was tested. Other effort levels could behave differently.
- The API cost of the held-out run was not measured. Per-fit usage was not read from the Prior
  Labs usage page before the run.

## What someone can do tomorrow

Do not switch Thinking on by a size rule. For a table that matters, run a small paired check
before you rely on it: 3 or more folds, plain TabPFN-4 against Thinking, same folds, and measure
the gain in your own metric. Compare the gain with the fit time, which was about 185 times longer for Thinking. Where the gain
is inside 2%, the extra fit time buys nothing you can see.

## Reproduce

```
cd analysis
/opt/anaconda3/envs/door08/bin/python v4_thinking_compare.py <path to the RamanBench aggregate>
/opt/anaconda3/envs/door08/bin/python v4_thinking_by_size.py
```

The held-out runner is `analysis/held_out_check.py`; its data step is
`analysis/held_out_prepare.py`. Results are in `scratch/held_out_results.jsonl`. Full notes,
including the checks run before the held-out fits, are in `analysis/V4_THINKING_NOTES.md`.
