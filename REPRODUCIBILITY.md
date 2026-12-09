# Reproducibility statement

This file states exactly what a third party can check, how, and what remains out
of reach. It is written to be read before the code is run.

## Three levels of reproduction

| Level | Question it answers | Command | Needs restricted data? |
|---|---|---|---|
| **L1 — archive check** | Do the archived results agree with the numbers printed in the manuscript? | `python verify.py` | no |
| **L2 — recompute** | Does the code, run on the same inputs, regenerate those results? | `python run_all.py --preset analysis` then `python verify.py --recompute` | yes |
| **L3 — independent re-derivation** | Would a different analyst, given the data and the Methods, reach the same conclusions? | not automatable | yes |

L1 is what most readers can actually do, and it is the level at which this package
is airtight: every archived value is machine-readable and indexed by manuscript
location. L2 is a 45–70 minute run; the tolerance in `--recompute` exists because
scikit-learn does not guarantee bit-identical forests across minor versions.

## Where each manuscript number comes from

`expected/expected_results.csv` holds 40 rows. Each row records the value, the file
and JSON path (or CSV query) it was read from, the tolerance, and where in the
manuscript it appears. Regenerate it from the archive with `python verify.py`;
the file is produced from the archive itself, never typed by hand, so it cannot
drift from the results.

Headline mapping:

| Manuscript | Value | Source | Row id |
|---|---|---|---|
| Abstract, Key point, Sec. 3.8 | 47.4% pooled | `ablation_results.json` → `configs.full.accuracy_pooled` | `ablation_full_acc` |
| Sec. 3.8 | 60.2% without residualization | `configs.no_resid.accuracy_pooled` | `ablation_none_acc` |
| Sec. 3.8, Fig. S3 | 48.6% filter opened | `configs.bi_ii_resid.accuracy_pooled` | `ablation_filteroff_acc` |
| Sec. 3.8 | 58.8% both off | `configs.bi_ii_raw.accuracy_pooled` | `ablation_bothoff_acc` |
| Sec. 3.2, Fig. S1 | P = 0.020, null mean 30.8% | `analysis1_results.json` | `perm_p`, `perm_mean` |
| Sec. 3.2 | 95% CI 42.9–51.9% | `analysis1_results.json` | `boot_lower`, `boot_upper` |
| Sec. 3.5, Fig. S4 | rho = 0.227, P = 0.023 | `analysis5b_importance_dump.json` | `rho_top100`, `p_top100` |
| Sec. 3.7 | RFE top-200 49.8% | `analysis6_feature_selection.json` | `rfe_acc` |
| Sec. 5, Fig. S6 | nested CV 45.2 ± 8.7% | `analysis7_nested_cv.json` | `nested_acc`, `nested_sd` |
| Sec. 3.9 | NMF k=2, 59/25, silhouette 0.055 | `analysis8_nmf_clustering.json` | `nmf2_*` |
| Sec. 3.10, Fig. S9 | rho = −0.35, FDR = 0.048 | `analysis9_clinical_correlation.csv` | `sulfonamide_age_*` |

## Determinism

- Every stochastic step takes `random_state=42` (forests, folds, permutations,
  NMF initialisation, clustering).
- Fold construction is `RepeatedStratifiedKFold(10, 5, random_state=42)`; the
  bootstrap in `analysis1` resamples the 420 held-out predictions, not the data.
- **Known version sensitivity**: `GradientBoostingClassifier` moved from 55.2% to
  56.0% between scikit-learn 1.6.1 and 1.9.1. No manuscript claim depends on it —
  the manuscript reports the forest, and the forest reproduces to the last digit
  under both versions.
- Numerical results also depend on BLAS threading for the last digit. `verify.py
  --recompute` therefore uses a 0.005 absolute tolerance on proportions (0.5 pp),
  which is far tighter than any claim the manuscript makes.

## The v1.2 → v1.3 change, stated plainly

The case report form records education at four levels. Eight participants carry the
label `Elementary School`, and that string was missing from the coding dictionary,
so `Series.map(...).fillna(3)` silently coded them as high school (code 3) instead of
primary (code 1). Correcting the dictionary changes the residual matrix, which moves
the four-class accuracy from 48.8% to 47.4% and per-class sensitivity from
6/28/50/78% to 2/23/49/81%. The uncorrected branch uses no covariate and is
unchanged at 60.2% pooled.

`data/SCHEMA.md` reproduces the full coding table; `scripts/analysis_utils.py` line
`edu_map` is the single place where it is applied. Seven of the eight participants
are in the AD group and one in MCI; none in CG or SCD.

## What was removed from the archived package, and why

The v1.3 Zenodo archive carried a `results/Analysis_Results/` directory alongside
`results/`. That directory was a **pre-correction run**: it reports 48.8% for the
all-feature forest, 61.9% for the uncorrected branch, and NMF silhouettes of 0.0511
against the manuscript's 0.0546. Two archives disagreeing inside one release is the
single most likely way for a third party to conclude the work cannot be reproduced,
so the directory was dropped. Nothing in the manuscript came from it.

Six scripts were moved to `legacy/`: two figure generators superseded by the `_v3`
versions, a forked copy of `data_processing.py`, and a number-checker that
`verify.py` replaces. `convert_crf.py` remains in `scripts/` because it is the only
route from the restricted Excel workbook to `crf.csv`.

## What the package does not settle

1. **External validity.** One cohort, no held-out site. Nothing here can test it.
2. **The cross-method intersection in Sec. 3.6.** The archived run reports a 3-way
   intersection of 2 metabolites, but the member lists were never written to disk,
   so the count is threshold-dependent and is presented as one run's output, not as
   independent corroboration.
3. **The 100-label permutation P value.** P = 0.020 is the smallest attainable with
   100 shuffles; the true P is bounded above by that, not measured by it.
4. **Silhouette 0.055.** A k of 2 on 84 samples is weakly separated by this measure;
   the manuscript reports it as such rather than leaning on the subtype split.
5. **Raw instrument files.** Only the processed feature matrix is archived (and only
   via MetaboLights); the .raw files are not part of any release.

## Checksums

`expected/SHA256SUMS` covers the archived results, the figure panels and the demo
data. `python verify.py --checksums` confirms the files have not been altered since
the release was assembled.
