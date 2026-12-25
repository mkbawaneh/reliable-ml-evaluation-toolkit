"""Create a small synthetic, non-clinical example with known expected metrics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def make_example(directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=False)
    predictions = directory / "predictions.npz"
    manifest = directory / "manifest.json"
    np.savez(
        predictions,
        y_true=np.array([[0, 0, 1], [0, 0, 1], [1, 0, 1], [1, 0, 1]]),
        y_score=np.array([[0.1, 0.2, 0.1], [0.4, 0.3, 0.3],
                          [0.35, 0.2, 0.6], [0.8, 0.4, 0.8]]),
        label_names=np.array(["mixed", "all_negative", "all_positive"]),
        sample_ids=np.array(["synthetic-1", "synthetic-2", "synthetic-3", "synthetic-4"]),
    )
    manifest.write_text(json.dumps({
        "schema_version": 1,
        "data_kind": "synthetic",
        "dataset_source": "Hand-constructed example in make_example.py",
        "dataset_version": "1",
        "split": "synthetic_demo",
        "model_id": "No model; manually assigned synthetic probabilities",
        "score_type": "probability",
        "prediction_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
    }, indent=2) + "\n", encoding="utf-8")
    return predictions, manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        make_example(args.output_dir)
    except OSError as exc:
        parser.error(str(exc))
    print("SYNTHETIC EXAMPLE ONLY")
