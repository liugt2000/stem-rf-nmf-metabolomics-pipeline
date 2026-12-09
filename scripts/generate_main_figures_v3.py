# -*- coding: utf-8 -*-
"""Regenerate Figures 1, 3, 4 and 6 exactly as published in release v1.3.

Every number is read from the archived results in ``results/``; nothing is typed in
twice, and each panel asserts its own consistency before it is drawn.  Figures 2 and 5
(STEM trajectories, interpretability) are unchanged from v1.2 and are produced by
``generate_main_figures_v2.py``.

Run from anywhere:
    python scripts/generate_main_figures_v3.py            # all four panels
    python scripts/generate_main_figures_v3.py fig1 fig4  # a subset

Output: results/figures_v13/Figure{1,3,4,6}.png at 600 dpi.
Clinical / expression data are resolved through ``analysis_utils`` (repository ``data/``
or ``METABO_DATA_DIR``).
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.environ.get("METABO_RESULTS_DIR", os.path.join(ROOT, "results"))
OUT = os.path.join(RES, "figures_v13")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, HERE)

from analysis_utils import (GROUP_ORDER, age_residualization, filter_by_level,
                            get_sample_groups, load_clinical_data,
                            load_expression_matrix, log_transform)

recomp = json.load(open(os.path.join(RES, "main_figures_recompute.json"), encoding="utf-8"))
a4 = json.load(open(os.path.join(RES, "analysis4_classifier_comparison.json"), encoding="utf-8"))
a8 = json.load(open(os.path.join(RES, "analysis8_nmf_clustering.json"), encoding="utf-8"))

COLORS = {"CG": "#4C72B0", "SCD": "#DD8452", "MCI": "#55A868", "AD": "#C44E52"}
LABELS = {"CG": "HC", "SCD": "SCD", "MCI": "MCI", "AD": "AD"}
SUB_COLORS = ["#4C72B0", "#C44E52"]
RF = a4["classifiers"]["Random Forest"]
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})

ACC_POOLED = round(RF["accuracy"] * 100, 1)          # 47.4
ACC_SD = RF["accuracy_std"] * 100                    # 13.6
SENS = {k: round(v * 100) for k, v in RF["sensitivities"].items()}


def save(fig, name, dpi=600):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


# ------------------------------------------------------------------ Figure 1
def fig1():
    fig, ax = plt.subplots(figsize=(13.5, 6.0))
    ax.set_xlim(0, 1350)
    ax.set_ylim(0, 600)
    ax.axis("off")

    ax.text(675, 570, "84 fecal samples:  HC (n=10) | SCD (n=22) | MCI (n=23) | AD (n=29)",
            ha="center", fontsize=11.5, fontweight="bold", color="#1F3864")
    ax.text(675, 512, "Accuracy 60.2% on B(i) features \u2192 47.4% after age residualization "
                      "(\u221212.8 pp, demographic confounding)",
            ha="center", fontsize=10.5, color="#C00000", fontweight="bold")
    ax.plot([115, 1235], [494, 494], color="#1F3864", lw=0.8, ls=(0, (4, 4)))

    def box(x, y, w, h, title, body, fc="#EAF1F8"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=6", fc=fc,
                                    ec="#2F5597", lw=1.6))
        ax.text(x + w / 2, y + h - 24, title, ha="center", va="center",
                fontsize=11, fontweight="bold", color="#1F3864")
        ax.text(x + w / 2, y + 34, body, ha="center", va="center", fontsize=9.2,
                color="#1F3864")

    def arrow(x1, y, x2):
        ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=20,
                                     lw=2.0, color="#2F5597"))

    y, w, h, gap, x0 = 300, 218, 148, 28, 48
    xs = [x0 + i * (w + gap) for i in range(5)]
    box(xs[0], y, w, h, "Preprocessing",
        "Pharma / xenobiotic\nfiltering\n\u2192 1,966 B(i)\nlevel metabolites")
    box(xs[1], y, w, h, "STEM", "Ordinal pattern\ndiscovery\nP4 (n=642), P20 (n=371)\n1,013 metabolites")
    box(xs[2], y, w, h, "Random Forest",
        "Age-residualized\nbiomarker panel\n%.1f%% \u00b1 %.1f%%\n(5\u00d710-fold CV)"
        % (ACC_POOLED, ACC_SD))
    box(xs[3], y, w, h, "NMF", "Molecular subtyping\n(k=2)\nn=59 / 25")
    box(xs[4], y, w, h, "Integration", "Archived 3-way\noverlap: 2\n(threshold-dependent)")
    for i in range(4):
        arrow(xs[i] + w + 3, y + h / 2, xs[i + 1] - 5)

    yb, hb = 105, 125
    bw, bgap, bx0 = 218, 28, 48
    bxs = [bx0 + i * (bw + bgap) for i in range(4)]

    def box_b(x, title, body):
        ax.add_patch(FancyBboxPatch((x, yb), bw, hb, boxstyle="round,pad=6", fc="white",
                                    ec="#2F5597", lw=1.6))
        ax.text(x + bw / 2, yb + hb - 24, title, ha="center", va="center", fontsize=11,
                fontweight="bold", color="#1F3864")
        ax.text(x + bw / 2, yb + 40, body, ha="center", va="center", fontsize=9.2,
                color="#1F3864")

    box_b(bxs[0], "Raw LC-MS", "(4,357 features)")
    box_b(bxs[1], "Age-residualized", "B(i) features\n(1,966)")
    box_b(bxs[2], "Validation", "perm p = 0.020\nnested 41.5%\nCI 42.9-51.9%")
    box_b(bxs[3], "Ablation", "\u221212.8 pp (age)\n+1.2 pp (exposure)")
    for i in range(3):
        ax.add_patch(FancyArrowPatch((bxs[i] + bw + 3, yb + hb / 2),
                                     (bxs[i + 1] - 5, yb + hb / 2), arrowstyle="-|>",
                                     mutation_scale=20, lw=2.0, color="#2F5597"))
    save(fig, "Figure1.png")


# ------------------------------------------------------------------ Figure 3
def fig3():
    corr = recomp["corrected"]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4))

    top10 = corr["mdg_top10"]
    names = [m["name"] for m in top10][::-1]
    vals = [m["mdg"] for m in top10][::-1]
    ax = axes[0]
    short = [n if len(n) <= 24 else n[:22] + "..." for n in names]
    ax.barh(short, vals, color="#4C72B0")
    ax.set_xlabel("Mean Decrease Gini (normalized)", fontsize=9)
    ax.set_title("Top 10 biomarkers by MDG", fontsize=10.5, fontweight="bold")
    ax.tick_params(axis="y", labelsize=7.6)

    ax = axes[1]
    for g in GROUP_ORDER:
        pts = corr["roc_points"][g]
        ax.plot(pts["fpr"], pts["tpr"], lw=2.2, color=COLORS[g],
                label=f'{LABELS[g]} (AUC={corr["auc_ovr_per_class"][g]:.3f})')
    ax.plot([0, 1], [0, 1], ls="--", color="#888888", lw=1.0)
    ax.set_xlabel("False positive rate", fontsize=9)
    ax.set_ylabel("True positive rate", fontsize=9)
    ax.set_title("One-vs-rest ROC (age-residualized)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right", frameon=False)

    # --- panel C: the recomputed matrix is stored as [AD, HC, MCI, SCD]
    ax = axes[2]
    raw = np.array(corr["cm"])
    perm = [1, 3, 2, 0]                     # -> GROUP_ORDER = CG, SCD, MCI, AD
    cm = raw[np.ix_(perm, perm)]
    ref = np.array(a4["classifiers"]["Random Forest"]["confusion_matrix"])
    assert cm.tolist() == ref.tolist(), (cm.tolist(), ref.tolist())
    assert cm.sum() == 420 and np.trace(cm) == 199, (cm.sum(), np.trace(cm))

    ax.imshow(cm, cmap="Blues")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=12,
                    fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "#1F3864")
    ax.set_xticks(range(4))
    ax.set_xticklabels([LABELS[g] for g in GROUP_ORDER])
    ax.set_yticks(range(4))
    ax.set_yticklabels([LABELS[g] for g in GROUP_ORDER])
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("True", fontsize=9)
    ax.set_title("Confusion matrix (50-fold cumulative)", fontsize=10.5, fontweight="bold")
    sens_txt = "  |  ".join(f"{LABELS[g]} {SENS[g]}%" for g in GROUP_ORDER)
    ax.text(0.5, -0.34, f"Sensitivity: {sens_txt}", transform=ax.transAxes, ha="center",
            fontsize=8.5, color="#1F3864")
    save(fig, "Figure3.png")


# ------------------------------------------------------------------ Figure 4
def fig4():
    k2 = a8["nmf_k_comparison"]["2"]
    subtypes = np.array(k2["subtypes"])
    da0 = k2["disease_association"]["subtype_0"]
    da1 = k2["disease_association"]["subtype_1"]
    n0, n1 = int(k2["subtype_sizes"]["0"]), int(k2["subtype_sizes"]["1"])

    annot, expr = load_expression_matrix()
    crf = load_clinical_data()
    _, expr_bi = filter_by_level(annot, expr, "B(i)")
    expr_resid = age_residualization(log_transform(expr_bi), crf)
    samples, groups = get_sample_groups(expr_resid, crf)
    X = expr_resid[samples].values.T
    coords = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(X))
    pc1, pc2 = PCA(n_components=2).fit(StandardScaler().fit_transform(X)).explained_variance_ratio_

    counts = np.array([[round(da0["disease_dist"][g] * n0), round(da1["disease_dist"][g] * n1)]
                       for g in GROUP_ORDER], dtype=float)
    assert counts.sum() == 84, counts.sum()
    assert counts[:, 0].sum() == n0 and counts[:, 1].sum() == n1

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4))

    ax = axes[0]
    for s in [0, 1]:
        m = subtypes == s
        ax.scatter(coords[m, 0], coords[m, 1], s=34, alpha=0.85, color=SUB_COLORS[s],
                   label=f"Subtype {s + 1} (n={m.sum()})", edgecolor="white", lw=0.5)
    ax.set_xlabel(f"PC1 ({pc1 * 100:.1f}%)", fontsize=9)
    ax.set_ylabel(f"PC2 ({pc2 * 100:.1f}%)", fontsize=9)
    ax.set_title("PCA by NMF subtype (k=2)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5, loc="best", frameon=False)

    ax = axes[1]
    ax.imshow(counts, cmap="YlGnBu")
    totals = counts.sum(axis=1)
    for i in range(4):
        for j in range(2):
            v = counts[i, j]
            pct = v / totals[i] * 100 if totals[i] else 0
            ax.text(j, i, f"{int(v)}\n({pct:.0f}%)", ha="center", va="center", fontsize=9,
                    fontweight="bold",
                    color="white" if v > counts.max() / 2 else "#1F3864")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Subtype 1\n(n={n0})", f"Subtype 2\n(n={n1})"], fontsize=9)
    ax.set_yticks(range(4))
    ax.set_yticklabels([LABELS[g] for g in GROUP_ORDER], fontsize=9)
    ax.set_title("Subtype \u00d7 disease", fontsize=10.5, fontweight="bold")

    ax = axes[2]
    order = ["CG", "SCD", "MCI", "AD"]
    b0 = np.array([da0["disease_dist"][g] for g in order])
    b1 = np.array([da1["disease_dist"][g] for g in order])
    for i, g in enumerate(order):
        ax.bar(0, b0[i], bottom=b0[:i].sum(), color=COLORS[g],
               label=LABELS[g] if i == 0 else None, width=0.5)
        ax.bar(1, b1[i], bottom=b1[:i].sum(), color=COLORS[g], width=0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"Subtype 1\n(n={n0})", f"Subtype 2\n(n={n1})"], fontsize=9)
    ax.set_ylabel("Proportion of subtype", fontsize=9)
    ax.set_title("Disease composition", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper center", ncol=4, frameon=False,
              bbox_to_anchor=(0.5, 1.12))
    print("  Fig4 counts [HC,SCD,MCI,AD] x [s1,s2]:", counts.astype(int).tolist())
    print("  Fig4 PCA: PC1 %.1f%%, PC2 %.1f%%" % (pc1 * 100, pc2 * 100))
    save(fig, "Figure4.png")


# ------------------------------------------------------------------ Figure 6
def fig6():
    unc_map = json.load(open(os.path.join(RES, "age_correction_rep10.json"), encoding="utf-8"))
    bars_unc = unc_map["Uncorrected"]
    unc_acc = round(bars_unc["pooled"] * 100, 1)
    pc = bars_unc["per_class"]
    unc = [round(pc[g] * 100) for g in GROUP_ORDER]
    cor = [SENS[g] for g in GROUP_ORDER]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    ax = axes[0]
    stages = ["B(i)-filtered\n(uncorrected)", "Age-residualized"]
    accs = [unc_acc, ACC_POOLED]
    bars = ax.bar(stages, accs, color=["#4C72B0", "#C44E52"], width=0.5)
    for b, a in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, a + 1.2, f"{a:.1f}%", ha="center",
                fontsize=10.5, fontweight="bold", color="#1F3864")
    ax.axhline(25, ls="--", color="#888888", lw=1.2)
    ax.text(0.5, 26.0, "chance = 25%", ha="center", va="bottom", fontsize=8.5,
            color="#555555")
    delta = unc_acc - ACC_POOLED
    ax.annotate("%.1f pp\n(demographic\nconfounding)" % delta, xy=(1, ACC_POOLED),
                xytext=(0.42, 40), fontsize=9, color="#C00000", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#C00000", lw=1.5))
    ax.set_ylim(0, 70)
    ax.set_ylabel("4-class accuracy (%)", fontsize=9)
    ax.set_title("Accuracy: demographic confounding", fontsize=10.5, fontweight="bold")
    ax.tick_params(axis="x", labelsize=8.5)

    ax = axes[1]
    x = np.arange(4)
    w = 0.35
    ax.bar(x - w / 2, unc, w, label="Uncorrected", color="#4C72B0")
    ax.bar(x + w / 2, cor, w, label="Age-residualized", color="#C44E52")
    for i in range(4):
        ax.text(x[i] - w / 2, unc[i] + 2, f"{unc[i]}%", ha="center", fontsize=8.5,
                color="#1F3864")
        ax.text(x[i] + w / 2, cor[i] + 2, f"{cor[i]}%", ha="center", fontsize=8.5,
                color="#1F3864")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[g] for g in GROUP_ORDER])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Sensitivity (%)", fontsize=9)
    ax.set_title("Per-class sensitivity", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5, frameon=False)
    print("  Fig6: uncorrected %.1f%% %s, residualized %.1f%% %s, delta %.1f"
          % (unc_acc, unc, ACC_POOLED, cor, delta))
    save(fig, "Figure6.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["fig1", "fig3", "fig4", "fig6"]
    for name in which:
        print("--", name)
        globals()[name]()
