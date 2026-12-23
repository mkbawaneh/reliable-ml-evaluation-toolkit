# Reliable ML Evaluation Toolkit — Starter v0.2

A small, inspectable Python project for evaluating **binary multi-label classification** predictions using per-label AUROC, average precision (AP), prevalence, and macro averages. This project intentionally contains **no trained model, no patient images, and no thesis data**.

## What it does

- Checks input shapes, numeric validity, binary ground-truth labels, and score range.
- Computes per-label AUROC and AP through scikit-learn.
- Marks undefined metrics as `null` (`None` in Python) rather than inventing values.
- Reports how many labels contributed to each macro average.
- Includes deterministic synthetic data and small unit tests.

## Environment and commands

**Where:** a terminal on your own computer, in the extracted project directory. Tested in an isolated container with Python 3.13.5, NumPy 2.3.5, scikit-learn 1.8.0. Not yet tested on your Mac.

macOS or Linux:

```bash
cd /path/to/reliable_ml_evaluation_toolkit
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py
```

Replace `/path/to/` with the actual unzipped directory; do not type it literally. Installation requires package downloads unless dependencies are already available.

**Verification:** `python -m unittest -v` should report all tests as `OK`; `python demo.py` should print `SYNTHETIC DEMO ONLY` and metrics for 14 labels. A failed test means the starter needs investigation before sharing it as a verified portfolio artifact.

## Important methodological limits

- This code uses a **macro unweighted mean across valid labels**, not an average over all 14 if some labels have undefined metrics. Inspect `n_valid_*_labels`.
- AUROC is undefined without both positive and negative observations. AP is marked undefined when there are no positives; all-positive labels have AP=1 but undefined AUROC.
- The scoring array must contain probabilities in [0, 1] (not logits). Do not apply a sigmoid here if the probabilities have already been computed.
- This is an engineering unit-test demonstration, not independent experimental validation, a clinical tool, a model comparison, or evidence of diagnostic accuracy.
- No dataset splitting, bootstrapping, confidence intervals, class calibration, group-level leakage audit, or real benchmark is implemented yet.
- Before using genuine research data, document the source, license, split, version, seed, operating environment, model checkpoint, and evaluation protocol. Never publish private research data or unapproved results.

## Next milestone (not implemented)

Add a CLI for evaluating **approved public** saved test predictions with a manifest and provenance checks. Do not make any claims about research novelty or performance until those experiments are actually executed and reviewed.

## v0.2 additional quality checks

- Exact independently known, non-perfect ranking case (AUROC=0.75, AP=5/6).
- Tied-score baseline (AUROC=0.5 and AP=prevalence=0.5).
- Validation of all-positive/all-negative labels, duplicate label names, non-finite scores, and zero-length arrays.
- Deterministic synthetic demonstration checked on repeated calls.

**Important:** Tests are verification examples only. No calibration, confidence intervals, missing label masks, external benchmark, or model training is implemented. Claims about learned model performance, clinical utility, or superiority remain unsupported.
