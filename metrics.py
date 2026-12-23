"""Small, inspectable multilabel classification evaluation utility.

Designed for binary ground-truth labels and predicted probabilities.
This utility does not train a model or validate clinical performance.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate_multilabel(
    y_true: np.ndarray,
    y_score: np.ndarray,
    label_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return per-label AUROC/AP and macro averages (valid labels only).

    A label with no positives has undefined AP and AUROC (represented by None).
    A label with no negatives has undefined AUROC but AP=1 for valid scores.
    Macro means exclude undefined values and report the number included.
    """
    labels = np.asarray(y_true)
    scores = np.asarray(y_score)
    if labels.ndim != 2 or scores.ndim != 2 or labels.shape != scores.shape:
        raise ValueError("y_true and y_score must be 2D arrays with identical shapes")
    if labels.shape[0] == 0 or labels.shape[1] == 0:
        raise ValueError("At least one sample and one label are required")
    if not np.all(np.isfinite(labels)) or not np.all(np.isfinite(scores)):
        raise ValueError("Inputs may not contain NaN or infinite values")
    if not np.all(np.logical_or(labels == 0, labels == 1)):
        raise ValueError("Ground-truth labels must be binary 0/1 values")
    if not np.all(np.logical_and(scores >= 0, scores <= 1)):
        raise ValueError("Scores must be probabilities within [0, 1]")
    n_samples, n_labels = labels.shape
    if label_names is None:
        names = [f"label_{index + 1}" for index in range(n_labels)]
    else:
        names = list(label_names)
        if len(names) != n_labels or any(not isinstance(n, str) or not n for n in names):
            raise ValueError("label_names must contain one nonempty string per label")
        if len(set(names)) != len(names):
            raise ValueError("label_names must be unique")

    rows: list[dict[str, Any]] = []
    valid_auroc: list[float] = []
    valid_ap: list[float] = []
    for col, name in enumerate(names):
        target = labels[:, col].astype(int)
        score = scores[:, col].astype(float)
        positive = int(target.sum())
        negative = n_samples - positive
        auroc = float(roc_auc_score(target, score)) if positive and negative else None
        ap = float(average_precision_score(target, score)) if positive else None
        if auroc is not None:
            valid_auroc.append(auroc)
        if ap is not None:
            valid_ap.append(ap)
        rows.append({
            "label": name,
            "positives": positive,
            "negatives": negative,
            "prevalence": positive / n_samples,
            "auroc": auroc,
            "average_precision": ap,
        })

    return {
        "n_samples": n_samples,
        "n_labels": n_labels,
        "macro_auroc": float(np.mean(valid_auroc)) if valid_auroc else None,
        "macro_average_precision": float(np.mean(valid_ap)) if valid_ap else None,
        "n_valid_auroc_labels": len(valid_auroc),
        "n_valid_ap_labels": len(valid_ap),
        "per_label": rows,
    }
