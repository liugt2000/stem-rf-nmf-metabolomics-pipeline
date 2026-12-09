# -*- coding: utf-8 -*-
"""Generate a synthetic, schema-identical demo dataset.

The real cohort cannot be redistributed (see data/AVAILABILITY.md), so the demo
exists to let a reader (or reviewer) execute every code path without the
restricted inputs. It reproduces the *shape* of the real files, not their values:
no demo number is a scientific result and none should be compared with the
manuscript.

Outputs (written next to this script):
    exp_download_express.csv  - 400 metabolites x 60 samples, annotation columns as in the real matrix
    crf.csv                   - one row per sample: Group, Age, Gender, Education, MMSE, HAMD, HAMA

Usage:
    python data/demo/make_demo_data.py
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(20261209)

GROUPS = [("CG", 12), ("SCD", 16), ("MCI", 16), ("AD", 16)]
N_FEATURES = 400
EDUCATION = ["Primary School", "Elementary School", "Middle School", "High School",
             "College", "Bachelor", "Master", "PhD"]


def sample_names():
    names = []
    for group, n in GROUPS:
        names += ["%s_%02d" % (group, i + 1) for i in range(n)]
    return names


def clinical(samples):
    rows = []
    for s in samples:
        group = s.split("_")[0]
        base = {"CG": 66, "SCD": 68, "MCI": 71, "AD": 75}[group]
        age = int(np.clip(RNG.normal(base, 7), 50, 92))
        rows.append({
            "Sample Analysis Name": s,
            "Group": group,
            "Age": age,
            # the control arm carries the label CG in the raw data, HC in the manuscript
            "Gender": "Male" if RNG.random() < 0.45 else "Female",
            "Education": EDUCATION[RNG.integers(0, len(EDUCATION))],
            "Duration": int(max(0, RNG.normal({"CG": 0, "SCD": 1, "MCI": 2, "AD": 4}[group], 1))),
            "MMSE": int(np.clip(RNG.normal({"CG": 28, "SCD": 27, "MCI": 24, "AD": 18}[group], 2.5), 2, 30)),
            "HAMD": int(np.clip(RNG.normal({"CG": 2, "SCD": 4, "MCI": 5, "AD": 7}[group], 2), 0, 24)),
            "HAMA": int(np.clip(RNG.normal({"CG": 2, "SCD": 4, "MCI": 5, "AD": 7}[group], 2), 0, 24)),
        })
    return pd.DataFrame(rows)


def matrix(samples, crf):
    n, p = len(samples), N_FEATURES
    abundance = RNG.lognormal(mean=8.0, sigma=0.9, size=(p, n))

    stage = crf["Group"].map({"CG": 0, "SCD": 1, "MCI": 2, "AD": 3}).to_numpy(float)
    age = crf["Age"].to_numpy(float)

    # 10 stage-graded metabolites: the demo must give the classifiers something to find
    for i in range(10):
        abundance[i, :] *= np.exp(0.45 * stage)
    # 40 age-loaded metabolites: gives Equation 1 a signal to remove
    age_z = (age - age.mean()) / age.std()
    for i in range(10, 50):
        abundance[i, :] *= np.exp(0.5 * age_z)

    abundance = np.round(abundance, 3)
    levels = ["B(i)"] * 320 + ["B(ii)"] * 60 + ["C"] * 20
    modes = ["pos", "neg"]

    annot = pd.DataFrame({
        "ID": ["DEMO%04d" % (i + 1) for i in range(p)],
        "Metabolite": ["Demo metabolite %03d" % (i + 1) for i in range(p)],
        "metab_id": ["metab_%03d" % (i + 1) for i in range(p)],
        "Library ID": ["LIB%04d" % (i + 1) for i in range(p)],
        "level": levels,
        "KEGG Compound ID": ["C%05d" % (10000 + i) for i in range(p)],
        "M/Z": np.round(RNG.uniform(80, 900, p), 4),
        "Retention time": np.round(RNG.uniform(0.5, 18, p), 3),
        "Mode": [modes[i % 2] for i in range(p)],
        "Adducts": ["[M+H]+" if i % 2 == 0 else "[M-H]-" for i in range(p)],
        "Formula": ["C%dH%dO%d" % (6 + i % 20, 10 + i % 15, 2 + i % 8) for i in range(p)],
        "Fragmentation Score": np.round(RNG.uniform(20, 90, p), 1),
        "Theoretical Fragmentation Score": np.round(RNG.uniform(20, 90, p), 1),
        "Mass Error": np.round(RNG.normal(0, 3, p), 2),
        "CAS ID": ["" for _ in range(p)],
        "RSD": np.round(RNG.uniform(1, 25, p), 2),
    })
    values = pd.DataFrame(abundance, columns=samples)
    return pd.concat([annot, values], axis=1)


def main():
    samples = sample_names()
    crf = clinical(samples)
    expr = matrix(samples, crf)
    expr.to_csv(os.path.join(HERE, "exp_download_express.csv"), index=False, encoding="utf-8-sig")
    crf.to_csv(os.path.join(HERE, "crf.csv"), index=False, encoding="utf-8-sig")
    print("demo: %d metabolites x %d samples" % (expr.shape[0], len(samples)))
    print("level counts:", dict(pd.Series(expr["level"]).value_counts()))
    print("group counts:", dict(crf["Group"].value_counts()))


if __name__ == "__main__":
    main()
