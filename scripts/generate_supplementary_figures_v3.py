# -*- coding: utf-8 -*-
"""Regenerate Supplementary Figures S4-S9 from the Gen B reruns.

Every number is read from Analysis_Results; nothing is typed in twice.
Sources:
  S4  analysis5b_importance_dump.json      (MDG vs permutation importance)
  S5  single_method_baseline.json + analysis6b_selection_stability.json
  S6  analysis7_nested_cv.json + analysis4_classifier_comparison.json
  S7  analysis8_nmf_clustering.json        (R2X, silhouette, cophenetic over k)
  S8  analysis8_nmf_clustering.json        (ARI against four algorithms)
  S9  analysis9_clinical_correlation.json  (top-20 vs MMSE / HAMD / HAMA / age, with FDR)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

_HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get('METABO_OUT_DIR', os.path.join(_HERE, '..', 'results'))
OUT = os.environ.get('METABO_SUPP_FIG_DIR', os.path.join(_HERE, '..', 'results',
                                                       'Supplementary_Figures'))
os.makedirs(OUT, exist_ok=True)

matplotlib.rcParams["font.family"] = ["Arial", "DejaVu Sans"]  # fallback for glyphs Arial Narrow bold lacks
matplotlib.rcParams["font.size"] = 9.5
matplotlib.rcParams["axes.linewidth"] = 0.8
matplotlib.rcParams["xtick.major.width"] = 0.8
matplotlib.rcParams["ytick.major.width"] = 0.8

BLUE = "#2E6DA4"
RED = "#C0392B"
GREY = "#95A5A6"
ORANGE = "#E67E22"
GREEN = "#27AE60"
GROUPS = ["CG", "SCD", "MCI", "AD"]
GLAB = {"CG": "HC", "SCD": "SCD", "MCI": "MCI", "AD": "AD"}


def J(name):
    return json.load(open(os.path.join(RES, name), encoding="utf-8"))


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name)


# ------------------------------------------------------------------ S4
def s4():
    d = J("analysis5b_importance_dump.json")
    rows = d["top100"]
    mdg = np.array([r["mdg"] for r in rows])
    perm = np.array([r["perm_mean"] for r in rows])
    psd = np.array([r["perm_std"] for r in rows])
    names = [r["name"] for r in rows]
    rho, pval = d["rho_top100"], d["p_top100"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.7), dpi=600,
                             gridspec_kw={"width_ratios": [1.05, 1]})

    ax = axes[0]
    ax.errorbar(mdg * 100, perm * 100, yerr=psd * 100, fmt="o", ms=4.2,
                color=BLUE, ecolor=GREY, elinewidth=0.7, capsize=0,
                alpha=0.9, mec="white", mew=0.4)
    # the feature that leads under both measures
    ax.annotate(names[0][:26], (mdg[0] * 100, perm[0] * 100),
                xytext=(-8, 6), textcoords="offset points", fontsize=7.4, color=RED,
                ha="right", fontweight="bold")
    ax.axhline(0, color="black", lw=0.7, ls=":")
    ax.set_ylim(-0.9, None)
    ax.set_xlabel("Mean decrease in Gini (% of total)", fontsize=9.5)
    ax.set_ylabel("Permutation importance (pp accuracy)", fontsize=9.5)
    ax.set_title("(a) Two importance measures, same 100 features", fontsize=10,
                 fontweight="bold", loc="left")
    ax.text(0.97, 0.06, "Spearman \u03c1 = %.3f\nP = %.3f" % (rho, pval),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#333333", lw=0.7))
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    k = 10
    ypos = np.arange(k)[::-1]
    ax.barh(ypos, perm[:k] * 100, xerr=psd[:k] * 100, color=BLUE, height=0.62,
            error_kw=dict(ecolor=GREY, lw=0.9, capsize=2))
    ax.set_yticks(ypos)
    ax.set_yticklabels([n[:34] + ("\u2026" if len(n) > 34 else "") for n in names[:k]],
                       fontsize=7.6)
    for y, v, sd in zip(ypos, perm[:k] * 100, psd[:k] * 100):
        ax.text(v + sd + 0.12, y, "%.2f" % v, va="center", fontsize=7.4)
    ax.set_xlabel("Permutation importance (pp accuracy)", fontsize=9.5)
    ax.set_title("(b) Top ten by permutation importance", fontsize=10,
                 fontweight="bold", loc="left")
    ax.set_xlim(0, perm[:k].max() * 100 * 1.34)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    save(fig, "Fig_S4_Interpretability_Importance.png")
    print("    S4  rho_top100 %.4f (P=%.4f)  rho_all %.4f" % (rho, pval, d["rho_all_features"]))


# ------------------------------------------------------------------ S5
def s5():
    sm = J("single_method_baseline.json")
    st = J("analysis6b_selection_stability.json")

    blocks = [("all_features", "All features\n(n = 1,966)", GREY),
              ("anova_top50", "ANOVA top-50", BLUE),
              ("anova_top200", "ANOVA top-200", ORANGE)]
    acc = [sm[b]["fold_acc_mean"] * 100 for b, _, _ in blocks]
    sd = [sm[b]["fold_acc_sd"] * 100 for b, _, _ in blocks]
    pooled = [sm[b]["pooled"] * 100 for b, _, _ in blocks]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=600)

    ax = axes[0]
    xs = np.arange(len(blocks))
    bars = ax.bar(xs, acc, yerr=sd, width=0.58, color=[c for _, _, c in blocks],
                  error_kw=dict(ecolor="#333333", lw=1.0, capsize=4))
    for x, a, s_, p in zip(xs, acc, sd, pooled):
        ax.text(x, a + s_ + 1.6, "%.1f%%" % a, ha="center", fontsize=9, fontweight="bold")
        ax.plot([x - 0.16, x + 0.16], [p, p], color="white", lw=1.6, solid_capstyle="butt")
    ax.axhline(25, color="black", lw=0.9, ls="--", alpha=0.55)
    ax.text(-0.42, 26.4, "chance = 25%", fontsize=7.2, alpha=0.75,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.set_xticks(xs)
    ax.set_xticklabels([lab for _, lab, _ in blocks], fontsize=8.4)
    ax.set_ylim(0, 78)
    ax.set_ylabel("4-class accuracy (%)", fontsize=9.5)
    ax.set_title("(a) Accuracy by panel size (5\u00d710-fold CV)", fontsize=10,
                 fontweight="bold", loc="left")
    ax.text(0.985, 0.955, "white bar = pooled", transform=ax.transAxes, ha="right",
            va="top", fontsize=7.2, alpha=0.75)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    ks = ["50", "200"]
    x = np.arange(len(ks))
    w = 0.3
    for i, (key, lab, col) in enumerate([("mean_within_repeat", "same repeat", BLUE),
                                         ("mean_across_repeat", "across repeats", ORANGE)]):
        vals = [st[k_][key] for k_ in ks]
        errs = [st[k_][key.replace("mean", "sd")] for k_ in ks]
        b = ax.bar(x + (i - 0.5) * w, vals, w, yerr=errs, color=col, label=lab,
                   error_kw=dict(ecolor="#333333", lw=0.9, capsize=3))
        for xb, v, e in zip(b, vals, errs):
            ax.text(xb.get_x() + xb.get_width() / 2, v + e + 0.017, "%.2f" % v,
                    ha="center", fontsize=8.4)
    ax.set_xticks(x)
    ax.set_xticklabels(["top-50 panel\n(%d / 50 always selected)"
                        % st["50"]["features_in_every_fold"],
                        "top-200 panel\n(%d / 200 always selected)"
                        % st["200"]["features_in_every_fold"]], fontsize=8.2)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("Jaccard overlap between folds", fontsize=9.5)
    ax.set_title("(b) Cross-fold stability of the selected panel", fontsize=10,
                 fontweight="bold", loc="left")
    ax.legend(fontsize=7.8, frameon=False, loc="upper left", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    save(fig, "Fig_S5_Feature_Selection.png")
    print("    S5  acc %.1f/%.1f/%.1f  jaccard50 within %.3f  always %d"
          % (acc[0], acc[1], acc[2], st["50"]["mean_within_repeat"],
             st["50"]["features_in_every_fold"]))


# ------------------------------------------------------------------ S6
def s6():
    a7 = J("analysis7_nested_cv.json")
    a4 = J("analysis4_classifier_comparison.json")
    rf = a4["classifiers"]["Random Forest"]

    reg = rf["accuracy"] * 100
    reg_sd = rf["accuracy_std"] * 100
    nes = a7["nested_cv_accuracy"] * 100
    nes_sd = a7["nested_cv_accuracy_std"] * 100

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), dpi=600)

    ax = axes[0]
    vals = [reg, nes]
    errs = [reg_sd, nes_sd]
    bars = ax.bar([0, 1], vals, yerr=errs, width=0.5, color=[GREY, BLUE],
                  error_kw=dict(ecolor="#333333", lw=1.0, capsize=5))
    for b, v, e in zip(bars, vals, errs):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 1.4, "%.1f%%" % v,
                ha="center", fontsize=9.5, fontweight="bold")
    ax.annotate("", xy=(1, nes + 2.0), xytext=(1, reg - 1.0),
                arrowprops=dict(arrowstyle="<->", color=RED, lw=1.2))
    ax.text(1, 62.5, "\u0394 = %+.1f pp" % (nes - reg), color=RED,
            fontsize=9, fontweight="bold", ha="center", va="bottom")
    ax.axhline(25, color="black", lw=0.9, ls="--", alpha=0.55)
    ax.text(-0.46, 26.4, "chance = 25%", fontsize=7.2, alpha=0.75,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Regular CV\n5\u00d710-fold", "Nested CV\n5 outer \u00d7 3 inner"],
                       fontsize=8.6)
    ax.set_ylim(0, 78)
    ax.set_xlim(-0.6, 1.5)
    ax.set_ylabel("4-class accuracy (%)", fontsize=9.5)
    ax.set_title("(a) Optimism of the reported accuracy", fontsize=10,
                 fontweight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    x = np.arange(4)
    w = 0.36
    r_sens = [rf["sensitivities"][g] * 100 for g in GROUPS]
    n_sens = [a7["sensitivities"][g] * 100 for g in GROUPS]
    for i, (vals_, lab, col) in enumerate([(r_sens, "Regular CV", GREY),
                                           (n_sens, "Nested CV", BLUE)]):
        b = ax.bar(x + (i - 0.5) * w, vals_, w, color=col, label=lab)
        for xb, v in zip(b, vals_):
            ax.text(xb.get_x() + xb.get_width() / 2, v + 1.6, "%.0f" % v,
                    ha="center", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels([GLAB[g] for g in GROUPS], fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Sensitivity (%)", fontsize=9.5)
    ax.set_title("(b) Per-class sensitivity", fontsize=10, fontweight="bold", loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    save(fig, "Fig_S6_Nested_CV.png")
    print("    S6  regular %.1f +- %.1f  nested %.1f +- %.1f  delta %+.1f"
          % (reg, reg_sd, nes, nes_sd, nes - reg))


# ------------------------------------------------------------------ S7
def s7():
    a8 = J("analysis8_nmf_clustering.json")
    kc = a8["nmf_k_comparison"]
    ks = [str(k) for k in a8["k_values_tested"]]
    sil = [kc[k]["silhouette"] for k in ks]
    cop = [kc[k]["cophenetic_correlation"] for k in ks]
    r2x = [kc[k]["r2x"] for k in ks]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), dpi=600)

    ax = axes[0]
    x = np.arange(len(ks))
    w = 0.36
    b1 = ax.bar(x - w / 2, sil, w, color=BLUE, label="Silhouette")
    b2 = ax.bar(x + w / 2, cop, w, color=ORANGE, label="Cophenetic correlation")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                    "%.3f" % b.get_height(), ha="center", fontsize=7.6)
    # mark the k used in the paper
    k2 = ks.index("2")
    ax.axvspan(k2 - 0.5, k2 + 0.5, color=BLUE, alpha=0.07, zorder=0)
    ax.text(k2, 0.80, "k = 2\n(reported)", ha="center", fontsize=7.4, color=BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(["k = %s" % k for k in ks], fontsize=9)
    ax.set_ylim(0, 0.92)
    ax.set_ylabel("Index value", fontsize=9.5)
    ax.set_title("(a) Subtype quality across k", fontsize=10, fontweight="bold", loc="left")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    ax.plot(x, r2x, "o-", color=GREEN, lw=1.6, ms=6)
    for xi, v in zip(x, r2x):
        ax.text(xi, v + 0.0006, "%.4f" % v, ha="center", fontsize=7.8)
    ax.axhline(0.99, color=GREY, lw=0.9, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(["k = %s" % k for k in ks], fontsize=9)
    ax.set_ylim(min(r2x) - 0.0018, max(r2x) + 0.0022)
    ax.set_ylabel("R\u00b2X (variance explained)", fontsize=9.5)
    ax.set_title("(b) Reconstruction improves monotonically with k", fontsize=10,
                 fontweight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    save(fig, "Fig_S7_NMF_k_Comparison.png")
    print("    S7  k2 sil %.3f cop %.3f | k5 sil %.3f cop %.3f"
          % (sil[0], cop[0], sil[-1], cop[-1]))


# ------------------------------------------------------------------ S8
def s8():
    a8 = J("analysis8_nmf_clustering.json")
    cc = a8["clustering_comparison"]
    mean_ari = a8["average_ari_nmf_vs_others"]

    order = ["Spectral", "K-Means", "Hierarchical (Ward)", "Hierarchical (Average)"]
    vals = [cc[k]["ari_with_nmf"] for k in order]
    sizes = [cc[k]["subtype_sizes"] for k in order]

    fig, ax = plt.subplots(figsize=(7.8, 4.6), dpi=600)
    y = np.arange(len(order))[::-1]
    cols = [GREEN if v >= mean_ari else ORANGE for v in vals]
    ax.barh(y, vals, height=0.58, color=cols)
    for yi, v, sz in zip(y, vals, sizes):
        a, b = list(sz.values())
        txt = "%.3f" % v + ("" if v >= 0.10 else "  (%d / %d)" % (a, b))
        ax.text(max(v, mean_ari) + 0.014, yi, txt, va="center", fontsize=8.6,
                fontweight="bold")
        if v >= 0.10:
            ax.text(0.012, yi, "%d / %d" % (a, b), va="center", ha="left", fontsize=7.4,
                    color="white")
    ax.axvline(mean_ari, color=RED, lw=1.3, ls="--")
    ax.text(mean_ari, -0.72, "mean ARI = %.3f" % mean_ari, color=RED,
            fontsize=8.4, fontweight="bold", ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none"))
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=9)
    ax.set_ylim(-1.05, 3.55)
    ax.set_xlim(0, 0.78)
    ax.set_xlabel("Adjusted Rand index against the NMF partition", fontsize=9.5)
    ax.set_title("Agreement between NMF and four alternative algorithms", fontsize=10,
                 fontweight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, "Fig_S8_Clustering_Comparison.png")
    print("    S8  mean ARI %.3f  spectral %.3f  avg-linkage %.3f"
          % (mean_ari, vals[0], vals[-1]))


# ------------------------------------------------------------------ S9
def s9():
    d = J("analysis9_clinical_correlation.json")
    rows = d["top50_correlations"][:20]
    vars_ = ["MMSE", "HAMD", "HAMA", "Age"]
    M = np.array([[r["%s_rho" % v] for v in vars_] for r in rows], dtype=float)
    Q = np.array([[r.get("%s_fdr" % v) for v in vars_] for r in rows], dtype=float)

    cmap = LinearSegmentedColormap.from_list(
        "bwr_soft", ["#2166AC", "#FFFFFF", "#B2182B"], N=256)

    fig, ax = plt.subplots(figsize=(6.4, 7.4), dpi=600)
    im = ax.imshow(M, cmap=cmap, vmin=-0.45, vmax=0.45, aspect="auto")
    ax.set_xticks(range(len(vars_)))
    ax.set_xticklabels(vars_, fontsize=9.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(["%d. %s" % (r["rank"], r["metabolite_name"][:38] +
                                    ("\u2026" if len(r["metabolite_name"]) > 38 else ""))
                        for r in rows], fontsize=7.4)
    for i in range(len(rows)):
        for j in range(len(vars_)):
            star = "*" if np.isfinite(Q[i, j]) and Q[i, j] < 0.05 else ""
            ax.text(j, i, "%.2f%s" % (M[i, j], star), ha="center", va="center",
                    fontsize=7.4, fontweight="bold" if star else "normal",
                    color="white" if abs(M[i, j]) > 0.26 else "#222222")
    ax.set_title("Metabolite\u2013clinical Spearman \u03c1, top 20 features",
                 fontsize=10, fontweight="bold", pad=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Spearman \u03c1", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.text(0.02, 0.008, "* FDR < 0.05 (Benjamini\u2013Hochberg, within each variable, "
                          "50 features)", fontsize=7.4, va="bottom")
    ax.set_xticks(np.arange(-0.5, len(vars_), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.4)
    ax.tick_params(which="minor", length=0)
    save(fig, "Fig_S9_Clinical_Correlation.png")

    i, j = np.unravel_index(np.nanargmin(Q), Q.shape)
    print("    S9  min FDR %.4f at %s vs %s (rho %.3f)"
          % (Q[i, j], rows[i]["rank"], vars_[j], M[i, j]))
    n_sig = int((Q < 0.05).sum())
    print("    S9  cells with FDR < 0.05: %d of %d" % (n_sig, Q.size))
    return {"min_fdr": float(Q[i, j]), "min_fdr_var": vars_[j],
            "min_fdr_rank": rows[i]["rank"],
            "min_fdr_name": rows[i]["metabolite_name"],
            "min_fdr_rho": float(M[i, j]), "n_sig": n_sig}


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["s4", "s5", "s6", "s7", "s8", "s9"]
    for name in which:
        print("--", name)
        globals()[name]()
