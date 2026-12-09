# -*- coding: utf-8 -*-
"""Run the pipeline stages in order, with logs, timings and a fail-fast summary.

    python run_all.py --preset demo        # smoke test on the synthetic demo data (~minutes)
    python run_all.py --preset analysis    # every analysis stage on the real data
    python run_all.py --preset figures     # regenerate the figures from results/
    python run_all.py --preset all         # analysis, then figures

Data and output locations are passed through METABO_DATA_DIR / METABO_OUT_DIR, so
the same command works on any machine. Stages never overwrite each other's files.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(ROOT, "scripts")

PRESETS = {
    # order matters: later stages read what earlier stages write
    "demo": [
        "analysis4_classifier_comparison.py",   # five classifiers, 5 x 10-fold
        "analysis8_nmf_clustering.py",          # NMF subtyping and clustering comparison
        "analysis9_clinical_correlation.py",    # metabolite-clinical correlation
    ],
    "analysis": [
        "data_processing.py",
        "analysis1_permutation_bootstrap.py",
        "analysis2_sensitivity.py",
        "analysis3_counterfactual.py",
        "analysis4_classifier_comparison.py",
        "analysis5_interpretability.py",
        "analysis5b_importance_dump.py",
        "analysis6_feature_selection.py",
        "analysis6b_selection_stability.py",
        "analysis7_nested_cv.py",
        "analysis8_nmf_clustering.py",
        "analysis9_clinical_correlation.py",
        "analysis10_ablation.py",
        "analysis11_age_correction_rep10.py",
        "analysis13_single_method.py",
        "analysis14_paired_feature_selection.py",
    ],
    "figures": [
        "generate_main_figures_v3.py",
        "generate_supplementary_figures_v3.py",
    ],
}
PRESETS["all"] = PRESETS["analysis"] + PRESETS["figures"]


def run(stage, env, logdir):
    log = os.path.join(logdir, stage.replace(".py", ".log"))
    t0 = time.time()
    print("  -> %-46s " % stage, end="", flush=True)
    with open(log, "w", encoding="utf-8") as fh:
        proc = subprocess.run([sys.executable, "-u", os.path.join(SCRIPTS, stage)],
                              stdout=fh, stderr=subprocess.STDOUT, env=env)
    dt = time.time() - t0
    print("%s  %5.1f s  (log: %s)" % ("ok" if proc.returncode == 0 else "FAILED", dt,
                                      os.path.relpath(log, ROOT)))
    return proc.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="demo", choices=sorted(PRESETS))
    ap.add_argument("--data", default=os.environ.get("METABO_DATA_DIR", os.path.join(ROOT, "data")),
                    help="directory holding exp_download_express.csv and crf.csv")
    ap.add_argument("--out", default=os.environ.get("METABO_OUT_DIR", os.path.join(ROOT, "results")),
                    help="directory for result files")
    ap.add_argument("--keep-going", action="store_true", help="run every stage even after a failure")
    args = ap.parse_args()

    env = dict(os.environ)
    env["METABO_DATA_DIR"] = os.path.abspath(args.data)
    env["METABO_OUT_DIR"] = os.path.abspath(args.out)
    env["METABO_FIG_DIR"] = os.path.join(os.path.abspath(args.out), "figures")

    missing = [f for f in ("exp_download_express.csv",) if not os.path.exists(os.path.join(env["METABO_DATA_DIR"], f))]
    if not (os.path.exists(os.path.join(env["METABO_DATA_DIR"], "crf.csv"))
            or os.path.exists(os.path.join(env["METABO_DATA_DIR"], "临床CRF表.xls"))):
        missing.append("crf.csv (or 临床CRF表.xls)")
    if missing:
        print("input data not found in %s: %s" % (env["METABO_DATA_DIR"], ", ".join(missing)))
        print("for a smoke test without the restricted data: python run_all.py --preset demo --data data/demo --out results_demo")
        return 2

    logdir = os.path.join(env["METABO_OUT_DIR"], "logs")
    os.makedirs(logdir, exist_ok=True)
    os.makedirs(env["METABO_OUT_DIR"], exist_ok=True)

    print("preset    : %s (%d stages)" % (args.preset, len(PRESETS[args.preset])))
    print("data      : %s" % env["METABO_DATA_DIR"])
    print("output    : %s" % env["METABO_OUT_DIR"])
    print("")

    failed = []
    for stage in PRESETS[args.preset]:
        rc = run(stage, env, logdir)
        if rc != 0:
            failed.append(stage)
            if not args.keep_going:
                break

    print("")
    if failed:
        print("%d stage(s) failed: %s" % (len(failed), ", ".join(failed)))
        return 1
    print("all stages finished; verify with: python verify.py --recompute --results %s"
          % os.path.relpath(env["METABO_OUT_DIR"], ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
