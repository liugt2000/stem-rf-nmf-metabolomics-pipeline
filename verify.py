# -*- coding: utf-8 -*-
"""Verify the archived (or freshly recomputed) results against expected/expected_results.csv.

Two modes:

    python verify.py                 # archive mode - every number must match the CSV exactly
    python verify.py --recompute     # after run_all.py - looser tolerance for cross-version drift
    python verify.py --checksums     # also confirm expected/SHA256SUMS

Exit code 0 means every row passed. The script never rewrites anything.
"""
import argparse
import csv
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def dig(obj, path):
    cur = obj
    for part in path.split("."):
        if part.endswith("]") and "[" in part:
            name, idx = part[:-1].split("[")
            cur = cur[name][int(idx)]
        else:
            cur = cur[part]
    return cur


def read_value(row, results_dir):
    fpath = os.path.join(results_dir, row["source_file"])
    if not os.path.exists(fpath):
        return None, "missing file"
    if row["kind"] == "json":
        try:
            return dig(json.load(open(fpath, encoding="utf-8")), row["locator"]), ""
        except (KeyError, IndexError, TypeError):
            return None, "locator %r not in %s" % (row["locator"], row["source_file"])
    import pandas as pd
    df = pd.read_csv(fpath)
    try:
        sel = df.query(row["locator"])
    except Exception as exc:                      # noqa: BLE001 - report, do not raise
        return None, "query failed: %s" % exc
    if row["reduce"] == "count":
        return len(sel), ""
    if row["reduce"] not in sel.columns:
        return None, "column %r absent" % row["reduce"]
    return float(sel[row["reduce"]].mean()), ""


def check_checksums():
    path = os.path.join(ROOT, "expected", "SHA256SUMS")
    if not os.path.exists(path):
        print("[checksums] no SHA256SUMS file - skipped")
        return True
    bad = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            want, rel = line.split(None, 1)
            full = os.path.join(ROOT, rel.lstrip("*"))
            if not os.path.exists(full):
                print("  MISSING %s" % rel)
                bad += 1
                continue
            got = hashlib.sha256(open(full, "rb").read()).hexdigest()
            if got != want:
                print("  CHANGED %s" % rel)
                bad += 1
    print("[checksums] %d file(s) failed" % bad)
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true",
                    help="use the looser tolerance meant for a fresh run")
    ap.add_argument("--results", default=os.path.join(ROOT, "results"),
                    help="directory holding the result files (default: results/)")
    ap.add_argument("--checksums", action="store_true", help="also verify expected/SHA256SUMS")
    args = ap.parse_args()

    tol_col = "tol_recompute" if args.recompute else "tol_archive"
    table = os.path.join(ROOT, "expected", "expected_results.csv")
    rows = list(csv.DictReader(open(table, encoding="utf-8")))

    print("mode      : %s" % ("recompute" if args.recompute else "archive"))
    print("results   : %s" % args.results)
    print("expected  : %d values from %s" % (len(rows), os.path.relpath(table, ROOT)))
    print("")

    fails, missing, printed = [], [], []
    for row in rows:
        val, err = read_value(row, args.results)
        if val is None:
            missing.append((row["id"], err))
            printed.append("  MISS %-26s %s" % (row["id"], err))
            continue
        want = float(row["value"])
        tol = float(row[tol_col])
        ok = abs(float(val) - want) <= tol
        if not ok:
            fails.append((row["id"], want, float(val), tol))
        printed.append("  %s %-26s %-13.6g %s%s"
                       % ("OK  " if ok else "FAIL", row["id"], float(val),
                          row["manuscript_location"],
                          "" if ok else "  (delta %.2e)" % (float(val) - want)))

    for line in printed:
        print(line)

    print("")
    for rid, want, got, tol in fails:
        print("FAIL %s: expected %.10g, got %.10g (tol %.0e)" % (rid, want, got, tol))
    for rid, err in missing:
        print("MISS %s: %s" % (rid, err))

    ok_all = not fails and not missing
    if args.checksums:
        ok_all = check_checksums() and ok_all

    print("")
    print("RESULT: %d passed, %d failed, %d unreadable" % (len(rows) - len(fails) - len(missing), len(fails), len(missing)))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
