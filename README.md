# Reliable ML Evaluation Toolkit — v0.3

An inspectable Python utility for evaluating saved binary multi-label classification predictions using per-label AUROC, average precision (AP), prevalence, and macro averages. The repository contains synthetic examples, not patient images, trained models, or unpublished thesis data.

## Quick start

From the repository directory, create an isolated Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest -v
python make_example.py --output-dir example-data
python cli.py --predictions example-data/predictions.npz --manifest example-data/manifest.json --output report.json
```

On Windows, use the virtual environment's `Scripts\python.exe` instead of activating the POSIX environment. The synthetic example directory and the report must not already exist; use fresh output names when repeating the demonstration.

The hand-constructed example contains four synthetic samples and three labels. Expected macro AUROC = 0.75 (one valid label) and macro AP = 11/12 (two valid labels). The all-negative label has both metrics represented as JSON `null`; the all-positive label has AP=1 and undefined AUROC.

The original v0.2 Python API remains available in `metrics.py`. Run `python demo.py` for its separate deterministic synthetic example.

## Input contract (schema version 1)

The NPZ file must contain exactly these four arrays:

| Key | Shape | Type |
| --- | --- | --- |
| y_true | (N, L) | Binary numeric 0/1 |
| y_score | (N, L) | Real numeric probabilities in [0, 1] |
| label_names | (L,) | Unique, nonempty, trimmed Unicode strings |
| sample_ids | (N,) | Unique, nonempty, trimmed Unicode strings |

N and L must be positive. The input producer must ensure the rows and columns correspond to the provided identifiers and label names. The tool checks shapes, uniqueness and value validity; it cannot establish semantic alignment of externally supplied arrays. It does not accept object arrays/pickle or logits. The archive is limited to 64 MiB on disk and 256 MiB uncompressed; the JSON manifest is limited to 64 KiB. These are simple size guards, not a sandbox for hostile archives. Only evaluate trusted, authorized input.

The manifest must be a UTF-8 JSON object, with these fields (no additional keys except optional `dataset_license` for synthetic input):

```json
{
  "schema_version": 1,
  "data_kind": "synthetic",
  "dataset_source": "Description of the synthetic generator",
  "dataset_version": "1",
  "split": "synthetic_demo",
  "model_id": "No model; synthetic demonstration",
  "score_type": "probability",
  "prediction_sha256": "REPLACE_WITH_ACTUAL_64_CHARACTER_LOWERCASE_HEX_SHA256"
}
```

For approved public data, set `data_kind` to `public` and include a nonempty `dataset_license` documenting the applicable license or usage terms. Public availability is not equivalent to permission to redistribute. The example generator computes the actual SHA-256 automatically. For an approved external file, compute the hash of that file and record its genuine metadata; do not label private research data as public.

The CLI verifies the SHA-256 of the exact bytes it evaluates and checks the manifest structure and allowed values. This detects mismatch or corruption relative to the declared hash; it does not authenticate the source, prove authorization, or independently verify provenance claims.

## Report and failure behavior

The strict JSON report includes schema and tool versions, Python and dependency versions, declared provenance, verified prediction checksum, methodological limits, and metrics including valid-label counts. Sample identifiers and raw predictions are not copied into the report; label names and user-supplied manifest strings are included, so review these before any sharing.

On invalid input or an existing output path, the CLI exits with a nonzero code and a diagnostic on stderr. It refuses to overwrite existing files. Do not treat failed/partial output from an interrupted or failed write as valid.

## Methodological limits

- Macro means are unweighted across **valid labels**, not necessarily all labels. Inspect both valid-label counts.
- AUROC is undefined unless both classes are present. This toolkit explicitly marks AP undefined when positives are absent; AP is 1 when all observations are positive. These are declared evaluation conventions.
- Use probabilities in [0, 1], not logits; the tool checks range and declaration, not actual probability calibration.
- No dataset splitting, leakage audit, patient-level grouping, calibration, confidence intervals, missing-label masks, training, or external benchmark is implemented.
- Unit tests and synthetic examples are engineering verification, not proof of clinical utility, research novelty or model superiority.
- Do not upload private research material, patient data, credentials, or unapproved results. Before use in research, establish authorized source data, split, sample alignment, model revision and evaluation protocol independently.

## Verification history

v0.2 was verified on macOS / Apple Silicon by the owner (Python 3.13.9, NumPy 2.5.5, scikit-learn 1.10.0, all 11 original tests passed), documented in [issue #1](https://github.com/mkbawaneh/reliable-ml-evaluation-toolkit/issues/1).

v0.3 adds CLI acceptance tests and a GitHub Actions workflow for Python 3.12 and 3.13. Review actual workflow results before claiming CI success. This branch is a release candidate, not a released version or externally validated research artifact.
