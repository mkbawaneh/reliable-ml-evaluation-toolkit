"""Evaluate saved binary multi-label predictions with declared provenance."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import re
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

from metrics import evaluate_multilabel

TOOL_VERSION = "0.3.0"
MAX_NPZ_BYTES = 64 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 256 * 1024 * 1024
MAX_MANIFEST_BYTES = 64 * 1024
ARRAY_NAMES = {"y_true", "y_score", "label_names", "sample_ids"}
REQUIRED_FIELDS = {
    "schema_version", "data_kind", "dataset_source", "dataset_version",
    "split", "model_id", "score_type", "prediction_sha256",
}
TEXT_FIELDS = {"dataset_source", "dataset_version", "split", "model_id"}


def read_bounded(path: Path, limit: int) -> bytes:
    with path.open("rb") as file:
        data = file.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{path.name}: file exceeds {limit} bytes")
    return data


def unique_json_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def reject_json_constant(value):
    raise ValueError(f"non-standard JSON constant: {value}")


def nonempty_text(value):
    return isinstance(value, str) and bool(value) and value == value.strip()


def load_manifest(path: Path) -> dict:
    try:
        manifest = json.loads(
            read_bounded(path, MAX_MANIFEST_BYTES).decode("utf-8"),
            object_pairs_hook=unique_json_object, parse_constant=reject_json_constant,
        )
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("manifest must be valid UTF-8 JSON") from exc
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be a JSON object")
    missing = REQUIRED_FIELDS - manifest.keys()
    unknown = manifest.keys() - (REQUIRED_FIELDS | {"dataset_license"})
    if missing:
        raise ValueError("missing manifest fields: " + ", ".join(sorted(missing)))
    if unknown:
        raise ValueError("unsupported manifest fields: " + ", ".join(sorted(unknown)))
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
        raise ValueError("schema_version must be integer 1")
    if manifest["data_kind"] not in ("synthetic", "public"):
        raise ValueError("data_kind must be synthetic or public")
    for key in TEXT_FIELDS:
        if not nonempty_text(manifest[key]):
            raise ValueError(f"{key} must be a nonempty trimmed string")
    if manifest["data_kind"] == "public" and not nonempty_text(manifest.get("dataset_license")):
        raise ValueError("public data requires dataset_license")
    if "dataset_license" in manifest and not nonempty_text(manifest["dataset_license"]):
        raise ValueError("dataset_license must be a nonempty trimmed string")
    if manifest["score_type"] != "probability":
        raise ValueError("score_type must be probability; logits are not accepted")
    digest = manifest["prediction_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("prediction_sha256 must be 64 lowercase hexadecimal characters")
    return manifest


def read_names(array: np.ndarray, count: int, key: str) -> list[str]:
    if array.ndim != 1 or len(array) != count or array.dtype.kind != "U":
        raise ValueError(f"{key} must be a 1D Unicode string array of length {count}")
    names = array.tolist()
    if not all(nonempty_text(name) for name in names):
        raise ValueError(f"{key} must contain nonempty trimmed strings")
    if len(set(names)) != len(names):
        raise ValueError(f"{key} must be unique")
    return names


def evaluate_files(predictions: Path, manifest_path: Path) -> dict:
    manifest = load_manifest(manifest_path)
    data = read_bounded(predictions, MAX_NPZ_BYTES)
    digest = hashlib.sha256(data).hexdigest()
    if digest != manifest["prediction_sha256"]:
        raise ValueError("prediction SHA-256 checksum mismatch")
    # Hash and evaluate the same byte snapshot; reject ambiguous archive members.
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            expected = {name + ".npy" for name in ARRAY_NAMES}
            if len(members) != len(expected) or {m.filename for m in members} != expected:
                raise ValueError("NPZ must contain exactly y_true, y_score, label_names, sample_ids")
            if sum(m.file_size for m in members) > MAX_UNCOMPRESSED_BYTES:
                raise ValueError("NPZ uncompressed size exceeds limit")
            if any(m.flag_bits & 1 for m in members):
                raise ValueError("encrypted NPZ members are not supported")
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            y_true = archive["y_true"]
            y_score = archive["y_score"]
            label_names = archive["label_names"]
            sample_ids = archive["sample_ids"]
    except (zipfile.BadZipFile, EOFError, OSError, RuntimeError, NotImplementedError) as exc:
        raise ValueError("invalid or unsupported NPZ archive") from exc
    if not all(isinstance(value, np.ndarray) for value in (y_true, y_score, label_names, sample_ids)):
        raise ValueError("NPZ members must be NumPy arrays")
    if y_true.ndim != 2 or y_score.ndim != 2 or y_true.shape != y_score.shape:
        raise ValueError("y_true and y_score must be 2D arrays with identical shapes")
    if y_true.dtype.kind not in "biuf" or y_score.dtype.kind not in "biuf":
        raise ValueError("y_true and y_score must contain real numeric values")
    labels = read_names(label_names, y_true.shape[1], "label_names")
    read_names(sample_ids, y_true.shape[0], "sample_ids")
    metrics = evaluate_multilabel(y_true, y_score, labels)
    return {
        "report_schema_version": 1,
        "tool_version": TOOL_VERSION,
        "software": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "scikit-learn": version("scikit-learn"),
            "scipy": version("scipy"),
        },
        "provenance": manifest,
        "integrity": {"prediction_sha256": digest, "checksum_verified": True},
        "limitations": [
            "Declared provenance and file integrity only; source claims are not independently verified.",
            "Sample and label alignment is the input producer's responsibility.",
            "No clinical validation, model training, or independent performance benchmark.",
            "Macro averages exclude undefined label metrics; inspect valid-label counts.",
        ],
        "metrics": metrics,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=TOOL_VERSION)
    parser.add_argument("--predictions", type=Path, required=True, help="NPZ file")
    parser.add_argument("--manifest", type=Path, required=True, help="Provenance JSON")
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    args = parser.parse_args(argv)
    try:
        report = evaluate_files(args.predictions, args.manifest)
        payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        # Exclusive creation protects both input files and existing reports.
        with args.output.open("x", encoding="utf-8") as file:
            file.write(payload)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Evaluation report written: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
