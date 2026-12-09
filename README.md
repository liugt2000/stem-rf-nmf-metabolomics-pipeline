# A confounding-adjusted, contamination-aware pipeline for stage-structured metabolomics: STEM–RF–NMF applied to the Alzheimer's disease continuum

Code, archived results and verification tables for the manuscript submitted to
*Briefings in Bioinformatics* (Case Study).

The pipeline takes an untargeted LC-MS feature matrix plus a clinical table and
analyses it in three stages: STEM-style progressive-pattern discovery across
ordinal disease stages, an age/education/sex-residualized Random Forest with a
pharmaceutical and xenobiotic filter, and NMF molecular subtyping. Every number
reported in the manuscript is archived under `results/` and indexed in
`expected/expected_results.csv`, so a reader can check the paper against the
archive without re-running anything.

## Quick start

```bash
pip install -r requirements.txt

# 1. check the archive against the manuscript (no data needed, ~5 s)
python verify.py

# 2. smoke-test the code on the bundled synthetic demo (~2 min)
python run_all.py --preset demo --data data/demo --out results_demo
```

Both commands exit non-zero if anything disagrees. `verify.py` prints one line
per number in the manuscript, with the location in the paper it belongs to.

## Reproducing the real analysis

```bash
# put the two input files in data/ (see data/AVAILABILITY.md), then
python run_all.py --preset all --data data --out results
python verify.py --recompute --results results
```

`--preset all` runs 16 analysis stages and 2 figure stages in dependency order and
stops at the first failure, writing one log per stage under `results/logs/`.
`verify.py --recompute` re-checks the fresh outputs with a tolerance that absorbs
library-version drift instead of demanding bit-identical floats.

## Repository map

| Path | Contents |
|---|---|
| `scripts/` | The pipeline, numbered in execution order; `analysis_utils.py` holds the shared loaders, the covariate residualization and the metric helpers |
| `results/` | The archived run: JSON/CSV for every analysis, `figures_v13/` for every panel, `Tables/` for Tables 1–3 |
| `expected/expected_results.csv` | 40 numbers from the manuscript, each with the file and JSON path it comes from |
| `expected/SHA256SUMS` | Checksums of the archived results, figures and demo data |
| `data/AVAILABILITY.md` | Where the real data live and what cannot be redistributed |
| `data/SCHEMA.md` | Exact input format: columns, coding rules, label conventions |
| `data/demo/` | Synthetic 60 × 400 dataset with the same schema, plus its generator |
| `legacy/` | Superseded scripts, kept for provenance only — do not run them |
| `run_all.py`, `verify.py` | Orchestrator and verifier |

## What each stage produces

| Script | Output | Manuscript |
|---|---|---|
| `data_processing.py` | `results/Tables/Table_01_Demographics.csv` | Table 1 |
| `analysis1_permutation_bootstrap.py` | `analysis1_results.json`, permutation and bootstrap arrays | Sec. 3.2, Fig. S1 |
| `analysis2_sensitivity.py` | sensitivity of the correction choice | Supplementary Note S1 |
| `analysis3_counterfactual.py` | corrected vs uncorrected side by side | Sec. 3.3 |
| `analysis4_classifier_comparison.py` | five classifiers under one CV protocol | Sec. 3.4, Table 2 |
| `analysis5_interpretability.py` | Gini vs permutation importance | Sec. 3.5, Fig. S4 |
| `analysis5b_importance_dump.py` | the 100-feature importance dump behind that rho | Fig. S4 |
| `analysis6_feature_selection.py` | all-features vs ANOVA / RFE / LASSO | Sec. 3.7, Fig. S5 |
| `analysis6b_selection_stability.py` | cross-fold Jaccard of the selected panels | Sec. 3.7, Fig. S5b |
| `analysis7_nested_cv.py` | nested cross-validation | Sec. 5, Fig. S6 |
| `analysis8_nmf_clustering.py` | NMF k comparison, clustering ARI | Sec. 3.9, Figs. S7–S8 |
| `analysis9_clinical_correlation.py` | metabolite–clinical correlations with BH-FDR | Sec. 3.10, Fig. S9 |
| `analysis10_ablation.py` | 2 × 2 ablation of both safeguards | Sec. 3.8, Fig. S3 |
| `analysis11_age_correction_rep10.py` | four age-correction arms | Sec. 3.8 |
| `analysis13_single_method.py` | single-method baselines | Sec. 3.7 |
| `analysis14_paired_feature_selection.py` | fold-wise paired test | Sec. 3.7 |
| `generate_main_figures_v3.py` | Figures 1, 3, 4, 6 | Main text |
| `generate_supplementary_figures_v3.py` | Figures S1–S10 | Supplementary |

## Runtime

| Preset | Data | Time |
|---|---|---|
| `verify.py` | archive only | seconds |
| `demo` | 60 × 400 synthetic | a few minutes |
| `analysis` | 84 × 1,966 real matrix | 45–70 min on 8 cores |
| `figures` | archived results | about a minute |

The repeated cross-validation stages (analysis4, analysis10–14) dominate the cost:
5 repeats × 10 folds with 1,000-tree forests.

## Environment

Pinned in `requirements.txt`: Python 3.13, numpy 2.5, pandas 3.1, scipy 1.18,
scikit-learn 1.9.1, matplotlib 3.11. See `REPRODUCIBILITY.md` for what changes
across library versions and why `verify.py --recompute` uses a tolerance.

## Known limits

The cohort is a single 84-participant series with no external validation; the
accuracy figures are internal benchmarks, not diagnostic performance claims. The
member lists behind the cross-method intersection in Sec. 3.6 were not archived,
so that count is reported as the output of one run rather than as independent
corroboration. See `REPRODUCIBILITY.md` for the full list of what the package
does and does not settle.

## Citation

Feng Y, Kong L, Wu R, Liu G, Sha S. *A confounding-adjusted, contamination-aware
pipeline for stage-structured metabolomics: STEM–RF–NMF applied to the Alzheimer's
disease continuum.* Briefings in Bioinformatics (under review). Code and archived
results: Zenodo, concept DOI 10.5281/zenodo.23954816 (always resolves to the latest
release). Machine-readable metadata is in `CITATION.cff` and `.zenodo.json`.

## License

MIT for the code; see `LICENSE`. The demo dataset is synthetic and carries no
restriction. The real cohort data are **not** covered by this licence — see
`data/AVAILABILITY.md`.

## Contact

Corresponding author: Shuang Sha, Shanghai Key Laboratory of Molecular Imaging,
Jiading District Central Hospital Affiliated Shanghai University of Medicine and
Health Sciences; shas@sumhs.edu.cn; ORCID 0000-0002-9372-5654.
Co-corresponding author: Gentao Liu, Shanghai Cellpeutics Biotech Co. Ltd;
liugt@cellpeutics.cn.
