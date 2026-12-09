# Data availability

Two inputs drive the pipeline, and neither is redistributed here. This file says
what they are, where they come from, and how to drop them in.

## 1. Feature matrix — `exp_download_express.csv`

Non-targeted LC-MS (reverse phase, positive and negative mode) of 84 human faecal
samples: 1,966 MSI level B(i) metabolites after annotation, 4,357 when level B(ii)
is included.

- Archived at **MetaboLights** under submission identifier **MJ20240416348**
  (*Non-targeted LC-MS metabolomics of human feces in cognitive impairment cohorts
  (AD, MCI, SCD) and healthy controls*).
- Public release is scheduled on acceptance of the manuscript; the MTBLS accession
  will replace the submission identifier at proof stage.
- Until then, request it from the corresponding author.

## 2. Clinical table — `crf.csv` (or the original `临床CRF表.xls`)

One row per sample: group, age, sex, education, disease duration, MMSE, HAMD, HAMA.

- **Restricted.** Ethics approval JAMHC-IRB-202201 (Shanghai Jing'an District
  Mental Health Center). Consent covers publication of aggregated results, not
  redistribution of row-level records.
- Available from the corresponding author on reasonable request, under the terms of
  that approval.
- The scripts read `crf.csv` if it is present and fall back to the Excel workbook
  otherwise, so you can work with either. `scripts/convert_crf.py` performs the
  conversion, and documents the column names it expects.

## 3. What *is* in this repository

- All code (`scripts/`).
- The complete archived output of the run reported in the manuscript (`results/`),
  including every figure panel at publication resolution.
- `expected/expected_results.csv` — the 40 manuscript numbers, each with the file
  and JSON path it was read from.
- `data/demo/` — a synthetic 60 × 400 dataset with the same schema, so that the
  code can be executed end to end without any restricted input. The values are
  random by construction and mean nothing; see `data/demo/README.md`.

## How to run with the real data

```bash
# 1. place both files in data/
#    data/exp_download_express.csv
#    data/crf.csv                (or data/临床CRF表.xls, converted automatically)
# 2. run
python run_all.py --preset analysis --data data --out results
python run_all.py --preset figures  --data data --out results
python verify.py --recompute --results results
```

Or point the scripts at any other directory with `METABO_DATA_DIR`; no script
contains an absolute path, and none needs editing.

## Label convention

The raw data label the control arm **CG** (*control group*); the manuscript calls it
**HC** (healthy controls). They are the same participants. The scripts keep the raw
label internally and the figure generators map it to HC; `data/SCHEMA.md` records
the mapping in one place.
