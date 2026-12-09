# -*- coding: utf-8 -*-
"""Cross-fold stability of the fold-wise ANOVA (SelectKBest) feature panel.

Panel (b) of Supplementary Figure S5 compares how much the selected panel moves
between folds. Uses the identical fold definition as analysis13/analysis14
(RepeatedStratifiedKFold, 10 splits, 5 repeats, seed 42) so the accuracies in
panel (a) and the stability in panel (b) describe the same partitions.

Jaccard is reported two ways:
  within_repeat : mean over pairs of folds that share a repeat (same data, different split)
  across_repeat : mean over pairs of folds drawn from different repeats
"""
import itertools
import json
import os
import sys

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_utils import (load_expression_matrix, load_clinical_data, filter_by_level,
                            log_transform, age_residualization, get_sample_groups)

OUTPUT_DIR = os.environ.get('METABO_OUT_DIR',
                            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         'Analysis_Results'))
RANDOM_STATE = 42

annot, expr = load_expression_matrix()
crf = load_clinical_data()
annot_bi, expr_bi = filter_by_level(annot, expr, 'B(i)')
expr_resid = age_residualization(log_transform(expr_bi), crf)
samples, groups = get_sample_groups(expr_resid, crf)
X = expr_resid[samples].values.T
y = np.array(groups)
print('matrix', X.shape)

cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=5, random_state=RANDOM_STATE)
splits = list(cv.split(X, y))
repeat_of = [i // 10 for i in range(len(splits))]


def jacc(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b)


out = {}
for k in (50, 200):
    panels = []
    for tr, _ in splits:
        sel = SelectKBest(f_classif, k=k).fit(X[tr], y[tr])
        panels.append(np.where(sel.get_support())[0].tolist())

    within, across = [], []
    for i, j in itertools.combinations(range(len(panels)), 2):
        (within if repeat_of[i] == repeat_of[j] else across).append(jacc(panels[i], panels[j]))

    common = set(panels[0])
    for p in panels[1:]:
        common &= set(p)

    out[str(k)] = {
        'mean_within_repeat': float(np.mean(within)),
        'sd_within_repeat': float(np.std(within)),
        'mean_across_repeat': float(np.mean(across)),
        'sd_across_repeat': float(np.std(across)),
        'min_pairwise': float(min(within + across)),
        'features_in_every_fold': len(common),
        'n_folds': len(panels),
    }
    print('k=%3d  within %.3f +- %.3f | across %.3f +- %.3f | always-selected %d/%d'
          % (k, out[str(k)]['mean_within_repeat'], out[str(k)]['sd_within_repeat'],
             out[str(k)]['mean_across_repeat'], out[str(k)]['sd_across_repeat'],
             len(common), k))

path = os.path.join(OUTPUT_DIR, 'analysis6b_selection_stability.json')
with open(path, 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print('saved ->', path)
