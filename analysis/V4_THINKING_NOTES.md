# TabPFN-4 Thinking vs plain TabPFN-4: analysis notes

Source data: RamanBench aggregate `scratch/tpfn4_think/agg/aggregated_20261211_stitched/model_results.csv`
(plain arm `TabPFN-V4`, Thinking arm `TabPFN-V4-Thinking-high`, 405 folds each, 135 targets).
No new API calls were made for these notes.

## Reproduce

```
cd analysis
/opt/anaconda3/envs/door08/bin/python v4_thinking_compare.py <path to the aggregate above>
/opt/anaconda3/envs/door08/bin/python v4_thinking_by_size.py
```

`v4_thinking_compare.py` writes `v4_thinking_compare.csv`. Re-running it on the aggregate above
reproduces the committed CSV byte for byte. It also asserts 405 fold rows per arm; the
assertion holds. `v4_thinking_by_size.py` writes nothing.

## Headline numbers (re-checked)

- 135 targets. Thinking better by more than 2% on 54, worse by more than 2% on 49, median gain +0.1%.
- Metric mix: 114 RMSE, 13 log loss, 8 ROC AUC. Gains are computed per target on each target's own metric.
- Sample-size bins (rows per dataset, 129 targets with RamanBench metadata; 6 targets have none and are excluded):

| rows | targets | datasets | median gain | helped (>2%) | hurt (<-2%) |
|---|---|---|---|---|---|
| under 100 | 35 | 19 | +1.4% | 16 | 9 |
| 100 to 300 | 42 | 10 | -1.5% | 11 | 18 |
| 300 to 1,000 | 23 | 11 | +6.6% | 16 | 4 |
| 1,000 and over | 29 | 15 | -3.5% | 10 | 16 |

- Fit cost: median fit time per fold is 1.9 s for plain V4 and 356 s for Thinking high (about 185 times).

## The Thinking arm and `--no-fold-check`

The V4 Thinking results were aggregated with `--no-fold-check`. That skips the check that each
result was tested on its task's canonical fold. Two things follow:

- The aggregate's own `fold_check.csv` covers the plain arm only (405 `match`). It has no rows
  for `TabPFN-V4-Thinking-high`, so the aggregate does not record that the Thinking folds were checked.
- The check is needed here. The RamanBench changelog records 1,005 stale folds (other rows than
  canonical) found in earlier runs, so a Thinking fold could in principle be scored on different
  spectra than its plain pair. That would invalidate the paired comparison.

I ran the fold check on the Thinking results afterwards, offline, with the same function the
aggregator uses (`scratch/fold_check_thinking.py`, output `scratch/fold_check_thinking.csv`).
All 405 Thinking folds are `match`. For the three tasks I compared by hand (`wheat_lines`,
`bacteria_identification`, `serum_prostate_cancer`), both arms show the same test size and training
cap. So the `--no-fold-check` flag does not change the numbers above. The record is still incomplete:
the check exists only in the scratch file. Re-aggregating with the check on would put it in the record.

## Candidate rule (V4, to test)

"Turn Thinking on for tables of about 300 to 1,000 rows. Leave it off above 1,000 rows. Below 300 rows, treat it as a coin toss."

Support on V4:
- 300 to 1,000 rows: median dataset gain +6.6%, 9 of 11 datasets above +2%. Without the two cancer_cell targets (the largest log-loss gains), the dataset-level median is still +4.7%.
- Above 1,000 rows: median -3.5%, 16 of 29 targets hurt. The largest losses are serum_prostate_cancer (12,601 rows, log loss, -140%), serum_alzheimer_disease (3,417 rows, log loss, -78%), comfile_stroke (4,020 rows, AUC, -63%) and bacteria_identification (78,500 rows, log loss, -48%).
- Under the rule (predict "Thinking helps by more than 2%" only in the 300 to 1,000 band) accuracy is 65.9% against 58.9% for guessing the majority, on the 129 targets with metadata. That is in-sample: the bin edges were picked from the TabPFN-3.5 results (`ramanbench_thinking_by_data.py`).

## Limits

1. Source of the bins: The bins came from TabPFN-3.5 data. V4 agrees on the sign of the 300 to 1,000 and over-1,000 bins, but not on the 100 to 300 bin (3.5: +6.7%; V4: -1.5%). So the pattern did not fully transfer.
2. Few independent units: The 300 to 1,000 bin is 23 targets from 11 datasets. Targets in one dataset are correlated, so the effective sample is about 11 datasets.
3. Log-loss leverage: 13 targets are log loss, and the two largest wins and three of the four largest losses are log loss. Log loss can exaggerate gains where predicted probabilities sit near 0 or 1. The rule should be judged on RMSE and AUC targets separately.
4. Confounding: Sample size is tangled with dataset family: the cancer_cell, serum and bioprocess groups. A size effect and a family effect cannot be separated with this data.
5. Threshold: The 2% margin is a choice. Targets within plus or minus 2% (32 of 135) count as no difference.
6. Compute is not in the rule: The rule says whether Thinking helps, not whether the gain is worth about 185 times the fit time. The Pareto view (accuracy gain against seconds, per bin) is not done yet.
7. Meta-features do not learn the rule: The grouped-CV tree on the 118 targets with meta-features scores 61.0% at depth 3, against 60.2% for guessing the majority (depth 2 scores 55.1%). This tree uses a different target set than the bin rule. Its result says that the meta-features we have do not separate helped from hurt targets.
8. Scope: RamanBench targets, not general tabular data. Results are for TabPFN-V4 with Thinking at effort high, not for other efforts.

## Claims that need a held-out check on V4 Thinking

Status after the 24-fit run: see "Held-out run results" below. Claims 1 and 2 have one dataset each in the run, and the run contradicts claim 2 on hair_dyes_sers. Claim 3 has one dataset (100 to 300 rows, microgel), and it shows no difference. Claims 4 and 5 were not tested.

These are the claims that the current data supports only as a pattern. Each needs data that was not used to pick it.

1. Thinking gains above +2% on 300 to 1,000 row tables (median). Check on new datasets in that band.
2. Thinking losses on tables above 1,000 rows. Check on new datasets above 1,000 rows, including at least one with a strong effect like serum_prostate_cancer.
3. No gain on 100 to 300 row tables on V4. This contradicts the 3.5 result, so it needs its own check.
4. The cancer_cell log-loss gains are real. Check with a second metric (AUC, Brier score or calibration) on fresh folds.
5. The gain is worth the compute: a Pareto plot of accuracy gain against fit seconds on the held-out datasets.

## Decision (superseded)

The proposal below was approved by Mario and run as 4 datasets, one per bin, 3 outer folds each, Thinking high vs plain V4: 12 Thinking fits and 12 plain fits, 24 in all. The original proposal:

3 or 4 new datasets, one per bin (under 100, 100 to 300, 300 to 1,000, over 1,000 rows), each with 3 outer folds, Thinking high vs plain V4. That is 12 Thinking fits and 12 plain fits.

- Wall clock: the RamanBench V4 Thinking run paced one fit per 125 s, so 12 Thinking fits take about 25 minutes at that pace.
- Token cost: not recorded in the files I could read. Per-fit usage must come from the Prior Labs usage page before the run, and the run stops at the usage limit (`USAGE_LIMIT_HIT` in the RamanBench run script).

## Go-ahead and run plan (recorded before any API call)

- Go-ahead: Mario, relayed by the lead session. Scope as above: four datasets, one per bin, 3 outer folds, Thinking high vs plain V4.
- Dataset picks:
  - under 100 rows: `amino_acids_leucine` (90 rows, regression, 1,024 features)
  - 100 to 300 rows: `microgel_size_raw_fingerprint` (235 rows, regression, 3,500 features)
  - 300 to 1,000 rows: OpenML `ionosphere` (did 59, 351 rows, 34 features, binary, no missing values). Picked by me from the OpenML list of binary tables with 300 to 999 rows and no missing values. It is a choice, not a fact from Mario.
  - 1,000 rows and over: `hair_dyes_sers` (1,713 rows, 4 classes, log loss)
- Prior Labs usage reading: NOT RECORDED. This session cannot see the usage page. Mario chose to start without it, so the token cost of this check stays unmeasured.
- Runner blocker: none of the four datasets can run yet.
  - RamanBench's `run_system.py --tasks` only accepts the 135 protocol tasks. `amino_acids_leucine`, `microgel_size_raw_fingerprint` and `hair_dyes_sers` are not in `protocol.json`, and `ionosphere` is not in RamanBench at all.
  - The repo's `run_thinking.py` loads only OpenML ids for credit-g, spambase and adult, and runs one holdout split, not 3 outer folds.
  - Adding the four datasets to RamanBench's protocol belongs to the RamanBench session. A local OpenML-plus-RamanBench runner would be a new script that needs its own review.

Runner (option b, written, awaiting review; no Thinking fit has been run):
- `analysis/held_out_prepare.py` (env `ramanbench_tabarena_main`, no API): loads the three RamanBench datasets with RamanBench's `load_dataframe` and makes the 3 outer folds with RamanBench's `_repeated_kfold_splits` (n_repeats 1, n_splits 3). ionosphere (OpenML 59) goes through the same split. Writes `scratch/held_out/<name>.csv`. Already run; fold sizes are in the output.
- `analysis/held_out_check.py` (env `door08`): plain and Thinking high arms, `model_path="v4_default"`, metric as RamanBench defines it (RMSE; 1 - AUC for binary; log loss clipped at float32 eps for multiclass). `--dry-run` makes no API call. A real run appends to `scratch/held_out_results.jsonl`.
- `tests/test_held_out_check.py`: metric and data checks, 5 pass. pytest was added to `requirements.txt` and to the door08 env.
- Corrections to the earlier pick: `hair_dyes_sers` has 4 classes, not 2, so its metric is log loss, as for the 13 multiclass targets in the 135-target run. The label coding is in `held_out_prepare.py`.
Checks before the first fit (no fit run):

- Metric name sent to Thinking. The V4 Thinking system sends the scorer's `.name`:
  - `~/Repository/RamanBench/scratch/wt_tpfn4think/src/raman_bench/systems/_tabpfn_thinking.py:167` `self._metric = eval_metric.name`, and `:175` `thinking_metric=self._metric`. The V4 class is `_tabpfn4.py`, `TabPFN4ThinkingSystemModel` (line 36), on the `feat/tabpfn4-thinking` worktree; `main` has only the TabPFN-3.5 copy.
  - The scorer comes from AutoGluon's `get_metric`. TabArena's `task/wrapper.py:173` builds it from the canonical name, and `exec_models/external.py:101` passes it to `_fit_system`. Checked in env `ramanbench_tabarena_main`: `rmse` → `root_mean_squared_error`, `roc_auc` → `roc_auc`, `log_loss` → `log_loss`. The runner's `thinking_metric()` matches these three.
  - I did not trace the exact runtime object TabArena passes; the names come from AutoGluon's own registry.
- Timeout cap. `ServiceClient.get_settings()` (a GET to `/tabpfn/get_settings`, not a fit) gives `thinking_model_limits["v4"].max_timeout_secs["high"] = 7200.0`. The `thinking_max_timeout_secs` fallback is 57600. The runner's `timeout_cap()` returns 7200.0. The server value can change, so it is read at run start, as RamanBench reads it at fit time (`_tabpfn_thinking.py`, `_timeout_cap(effort, version)`, worktree line 95).
- Pacing. The runner spaces Thinking fits 125 s apart inside one process. RamanBench's lock file is not shared with it, so a concurrent RamanBench run could overlap and breach the 30-per-hour account limit. Run it only when no other Thinking run is active on the account.

Other differences from the RamanBench V4 system, for review:
  - The 135-target runs used RamanBench's `max_train_samples` caps. None of the four datasets is capped, so this does not apply.

Status: no API call made. No Thinking fit run. Waiting for the lead session's review of the runner before any fit.

## Held-out run results (24 fits, run 2026-12-11)

Output: `scratch/held_out_results.jsonl`, log `scratch/held_out_run.log`. Thinking high vs plain V4, 3 folds each, RamanBench fold code. Gain = (plain - thinking) / plain, per fold. The 2% margin is the same as the 135-target analysis.

| dataset (rows, bin) | metric | plain mean | Thinking mean | mean gain | folds where Thinking is better |
|---|---|---|---|---|---|
| amino_acids_leucine (90, <100) | RMSE | 0.865 | 0.855 | +1.2% | 3 of 3 |
| microgel_size_raw_fingerprint (235, 100-300) | RMSE | 53.52 | 52.86 | +1.2% | 3 of 3 |
| ionosphere (351, 300-1,000) | 1 - AUC | 0.0196 | 0.0171 | +11.6% | 3 of 3 |
| hair_dyes_sers (1,713, >=1,000, 4 classes) | log loss | 0.000438 | 0.0000262 | +88% (relative) | 3 of 3 |

Reading, with limits:
- By the 2% margin: helped on 2 of 4 datasets (ionosphere, hair_dyes_sers), no difference on 2 (amino_acids_leucine, microgel).
- The candidate rule predicted a loss above 1,000 rows. hair_dyes_sers (>1,000) is a large gain instead. This is one dataset, so it contradicts the rule on this case without refuting it. The rule's 300-1,000 prediction held on ionosphere.
- The hair_dyes gain is relative on near-zero log loss. Absolute differences are about 0.0004. Plain log losses in this run are 0.0001 to 0.001, close to the float32 clipping floor. Treat the 88% as a sign of separation, not a magnitude to report.
- Microgel: plain RMSE (49 to 58) is close to the target's SD (about 60), so both arms are near the mean. The 1% gain is not evidence of skill.
- Ionosphere: 117 test rows per fold, so 1 - AUC values near 0.02 rest on a few misranked pairs. 3 folds, 2 datasets, no CI. These results do not confirm the rule.
- Thinking fit time: mean 50 s, against 9 s for plain (the Thinking arm was paced at 125 s between fits).

## Negative result: meta features (added after the feature importance run)

- Random forest on the unsupervised meta features (90 features, 118 targets, grouped 5-fold CV by dataset): mean held-out R² -0.54. Importances are not reportable as findings.
- Top two by permutation importance: `sp_baseline_area_ratio`, `sp_snr_db_median`. Spearman with the gain: 0.187 (p 0.043) and 0.192 (p 0.038). Not significant after accounting for the 90 features tested.
- Script: `analysis/v4_thinking_feature_importance.py`. Figure: `analysis/v4_thinking_feature_importance.png` (not used in the README).
- Plain TabPFN-4 (not Thinking) on the same 90 features and grouped 5-fold CV, 5 fits: R² -0.073 against -0.054 for the mean-guess baseline; Spearman with the gain -0.157. Script: `analysis/v4_thinking_tabpfn_gain.py`. Output: `scratch/v4_thinking_tabpfn_gain.json`. Cost: 5 plain API fits, about 1 s each.
