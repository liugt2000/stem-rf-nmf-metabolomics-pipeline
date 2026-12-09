# -*- coding: utf-8 -*-
"""Dump the full MDG / permutation-importance arrays behind Supplementary Figure S4.

analysis5 keeps only the top 20 in its JSON, which is not enough to draw the
scatter. This script repeats exactly the same computation (same split seed, same
forest, same permutation settings) and writes the top-100 pairs plus both
Spearman coefficients:
  - rho_all   : over all 1,966 features (zeros for features never permuted)
  - rho_top100: over the 100 features that were actually permuted
The manuscript quotes 0.288, so the figure caption has to describe whichever one
that is.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analysis_utils import (load_expression_matrix, load_clinical_data, filter_by_level,
                            log_transform, age_residualization, get_sample_groups)

OUTPUT_DIR = os.environ.get('METABO_OUT_DIR',
                            os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         'Analysis_Results'))
RANDOM_STATE = 42
N_ESTIMATORS = 1000

annot, expr = load_expression_matrix()
crf = load_clinical_data()
annot_bi, expr_bi = filter_by_level(annot, expr, 'B(i)')
expr_resid = age_residualization(log_transform(expr_bi), crf)
samples, groups = get_sample_groups(expr_resid, crf)
X = expr_resid[samples].values.T
y = np.array(groups)
names = annot_bi['Metabolite'].values
print('matrix', X.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE)

rf = RandomForestClassifier(n_estimators=N_ESTIMATORS, max_features='sqrt',
                            random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train, y_train)
mdg = rf.feature_importances_

top100 = np.argsort(mdg)[-100:][::-1]
rf100 = RandomForestClassifier(n_estimators=500, max_features='sqrt',
                               random_state=RANDOM_STATE, n_jobs=-1)
rf100.fit(X_train[:, top100], y_train)
perm = permutation_importance(rf100, X_test[:, top100], y_test, n_repeats=10,
                              random_state=RANDOM_STATE, n_jobs=-1)

perm_mean = np.zeros(X.shape[1])
perm_std = np.zeros(X.shape[1])
perm_mean[top100] = perm.importances_mean
perm_std[top100] = perm.importances_std

rho_all, p_all = spearmanr(mdg, perm_mean)
rho_top, p_top = spearmanr(mdg[top100], perm_mean[top100])
print('rho_all  %.4f (p=%.3g)' % (rho_all, p_all))
print('rho_top100 %.4f (p=%.3g)' % (rho_top, p_top))
print('rho rank-only among permuted (spearman of ranks) same as rho_top100')

order = np.argsort(perm_mean)[::-1]
rows = [{'name': str(names[i]), 'mdg': float(mdg[i]),
         'perm_mean': float(perm_mean[i]), 'perm_std': float(perm_std[i])}
        for i in order[:100]]

out = {
    'n_features_total': int(X.shape[1]),
    'n_features_permuted': 100,
    'rho_all_features': float(rho_all),
    'p_all_features': float(p_all),
    'rho_top100': float(rho_top),
    'p_top100': float(p_top),
    'train_accuracy': float(rf.score(X_train, y_train)),
    'test_accuracy': float(rf.score(X_test, y_test)),
    'top100': rows,
}
path = os.path.join(OUTPUT_DIR, 'analysis5b_importance_dump.json')
with open(path, 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print('saved ->', path)
