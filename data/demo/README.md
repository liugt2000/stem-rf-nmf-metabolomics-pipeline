# Demo dataset (synthetic)

You are looking at **fake data**. Nothing here is a result.

## Why it exists

The real cohort cannot be redistributed (see `../AVAILABILITY.md`), which would
otherwise leave a reader with no way to check that the code runs at all. This
directory closes that gap: it reproduces the *shape* of the two input files so that
every loader, filter, cross-validation loop and plotting call can be exercised on
any machine.

## What it is

- `exp_download_express.csv` — 400 metabolites × 60 samples, 320 of them level
  `B(i)`, columns exactly as in the real matrix.
- `crf.csv` — one row per sample: 12 CG, 16 SCD, 16 MCI, 16 AD, with ages drawn
  from group-specific distributions and education drawn from all eight labels
  (including `Elementary School`, so the corrected coding path is exercised).
- `make_demo_data.py` — the generator, seed 20261209. Re-run it to regenerate the
  files byte for byte.

Ten metabolites carry a stage-graded signal and forty carry an age load, purely so
that the classifiers and the residualization have something to act on instead of
returning chance.

## What it is for

```bash
python run_all.py --preset demo --data data/demo --out results_demo
```

This runs a fast subset of the code — the classifier comparison, NMF subtyping and
the metabolite–clinical correlation — into `results_demo/`, leaving `results/`
untouched. Use it to confirm your environment before you request the real data.

## What it is not for

Do not compare any demo number with the manuscript. A demo accuracy of, say, 40%
says nothing about the 47.4% headline: different n, different features, signal
injected by a random number generator. `verify.py --results results_demo` is
expected to fail, and failing is the correct behaviour.
