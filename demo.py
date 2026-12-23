"""Run a reproducible synthetic demonstration. NOT research/clinical results."""

import json
import numpy as np

from metrics import evaluate_multilabel


def main() -> None:
    rng = np.random.default_rng(seed=2026)
    samples, n_labels = 64, 14
    probabilities = rng.uniform(0.10, 0.65, size=n_labels)
    labels = (rng.random((samples, n_labels)) < probabilities).astype(int)
    scores = np.clip(0.20 + 0.60 * labels + rng.normal(0, 0.20, (samples, n_labels)), 0, 1)
    labels[:, -1] = 0  # Demonstrate treatment of an undefined label metric.
    result = evaluate_multilabel(labels, scores)
    print("SYNTHETIC DEMO ONLY — no medical data, model training, or clinical claims")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
