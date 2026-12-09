# Legacy scripts

Kept for provenance, not for use. Nothing in the manuscript depends on them, and
several will not run as-is.

| File | Why it is here | Superseded by |
|---|---|---|
| `generate_main_figures_v2.py` | earlier main-figure layout, superseded when the panels were rebuilt for v1.3 | `../scripts/generate_main_figures_v3.py` |
| `generate_supplementary_figures.py` | earlier supplementary set; the S4–S9 panels in it read the wrong scope for the Spearman rho | `../scripts/generate_supplementary_figures_v3.py` |
| `data_processing_fix.py` | a fork of `data_processing.py` used during a debugging session; two versions of one loader is a reproducibility hazard | `../scripts/data_processing.py` |
| `verify_core_numbers.py` | a hand-written checker for a handful of headline numbers | `../verify.py` (40 numbers, machine-readable index) |

If you need the history rather than the results, the earlier releases remain on
Zenodo; the concept DOI on the repository landing page resolves to the latest one.
