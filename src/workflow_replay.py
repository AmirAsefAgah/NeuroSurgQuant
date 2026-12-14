"""CPU replay of saved PitVis workflow predictions on the original metric scales."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

# PitVis step IDs after the organizer exclusions. The legacy scorer still uses
# all 15 slots below to reproduce Table 3 on its original scale.
STEP_IDS = (*range(1, 11), 12, 14)
STEP_EXCLUDED = (-1, 11, 13)
VALIDATION_LENGTHS = {"01": 6816, "12": 4471, "21": 5453, "24": 7034, "25": 4151}
MODEL_TAGS = tuple(
    f"{architecture}_cond{condition}"
    for architecture in ("convnext_lstm", "liquid_s4", "mstcn_pp", "swin_arst")
    for condition in (0, 1)
)
LEGACY_SLOTS = tuple(range(15))
TOLERANCE = 0.00001
MODES = ("raw", "tsf")
METRIC_NAMES = ("macro_f1", "edit_score", "f1_10", "f1_25", "f1_50")
REFERENCE_METRICS = (
    "raw_macro_f1", "raw_edit_score", "raw_f1_25",
    "tsf_macro_f1", "tsf_edit_score", "tsf_f1_10", "tsf_f1_25", "tsf_f1_50",
)
REPLAY_METADATA = (
    "scoring_protocol", "model_tag", "aggregation", "case_id", "n_videos", "n_rows",
    "raw_outside_step_vocab", "tsf_outside_step_vocab",
)
EXCEPTION_FIELDS = ("kind", "model_tag", "case_id", "artifact", "detail")
ORGANIZER_METRICS = ("organizer_macro_f1", "organizer_edit", "organizer_step_score")
STEP_AUDIT_FIELDS = (
    "prediction_source", "model_tag", "sequence", "aggregation", "case_id", "n_videos",
    "n_scored_rows", "n_outside_step_vocab", "fixed_12_macro_f1", *ORGANIZER_METRICS,
)


def load_saved_predictions(predictions_dir: Path):
    """Validate complete NPZ inventory, lengths, encodings and shared ground truth."""
    expected_names = {f"{model}_preds.npz" for model in MODEL_TAGS}
    actual_names = {path.name for path in predictions_dir.glob("*_preds.npz")}
    if expected_names != actual_names:
        raise ValueError(
            f"Prediction inventory differs. Missing {sorted(expected_names - actual_names)}. "
            f"Unexpected {sorted(actual_names - expected_names)}."
        )

    expected_keys = {
        f"v{case_id}_{kind}" for case_id in VALIDATION_LENGTHS for kind in ("true", *MODES)
    }
    models = {}
    ground_truth = {}
    for model in MODEL_TAGS:
        path = predictions_dir / f"{model}_preds.npz"
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != expected_keys or len(archive.files) != len(expected_keys):
                raise ValueError(f"{path.name} has an unexpected or duplicate prediction key")
            for case_id, expected_length in VALIDATION_LENGTHS.items():
                arrays = {}
                for kind in ("true", *MODES):
                    key = f"v{case_id}_{kind}"
                    labels = archive[key]
                    allowed_ids = STEP_IDS if kind == "true" else LEGACY_SLOTS
                    if labels.shape != (expected_length,) or labels.dtype.kind not in "iu":
                        raise ValueError(
                            f"{path.name}:{key} must contain {expected_length} integer labels"
                        )
                    if not np.isin(labels, allowed_ids).all():
                        raise ValueError(f"{path.name}:{key} contains an unexpected step code")
                    arrays[kind] = labels
                expected_truth = ground_truth.setdefault(case_id, arrays["true"])
                if not np.array_equal(arrays["true"], expected_truth):
                    raise ValueError(f"{path.name}: ground truth differs for case {case_id}")
                models[model, case_id] = (arrays["raw"], arrays["tsf"])
    return ground_truth, models


def _runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
    if not labels.size:
        return []
    boundaries = [0, *(np.flatnonzero(labels[1:] != labels[:-1]) + 1).tolist(), len(labels)]
    return [(int(labels[start]), start, stop) for start, stop in zip(boundaries, boundaries[1:])]


def _edit_distance(reference: list[int], prediction: list[int]) -> int:
    previous_row = list(range(len(reference) + 1))
    for index, predicted_id in enumerate(prediction, start=1):
        row = [index]
        for column, reference_id in enumerate(reference, start=1):
            row.append(min(row[-1] + 1, previous_row[column] + 1,
                           previous_row[column - 1] + (predicted_id != reference_id)))
        previous_row = row
    return previous_row[-1]


def _segment_f1(reference_runs, predicted_runs, threshold: float) -> float:
    reference_by_class = defaultdict(list)
    for index, (class_id, start, stop) in enumerate(reference_runs):
        reference_by_class[class_id].append((index, start, stop))

    claimed = set()
    for class_id, start, stop in predicted_runs:
        best_index = None
        best_iou = 0.0
        for index, ref_start, ref_stop in reference_by_class[class_id]:
            if index in claimed or stop <= ref_start or ref_stop <= start:
                continue
            intersection = min(ref_stop, stop) - max(ref_start, start)
            union = max(ref_stop, stop) - min(ref_start, start)
            iou = intersection / union
            if iou > best_iou:
                best_index, best_iou = index, iou
        if best_index is not None and best_iou >= threshold:
            claimed.add(best_index)

    denominator = len(reference_runs) + len(predicted_runs)
    return 100.0 * (2 * len(claimed) / denominator) if denominator else 100.0


def _validate_pair(reference: np.ndarray, prediction: np.ndarray):
    if reference.ndim != 1 or reference.shape != prediction.shape:
        raise ValueError("Reference and prediction must be aligned label vectors")


def _macro_f1(reference: np.ndarray, prediction: np.ndarray, class_ids: tuple[int, ...]):
    f1_by_class = []
    for class_id in class_ids:
        reference_present = reference == class_id
        prediction_present = prediction == class_id
        denominator = int(reference_present.sum()) + int(prediction_present.sum())
        true_positive = int((reference_present & prediction_present).sum())
        f1_by_class.append(2 * true_positive / denominator if denominator else 0.0)
    return float(np.mean(f1_by_class))


def _normalized_edit(reference_runs, predicted_runs) -> float:
    reference_order = [class_id for class_id, _, _ in reference_runs]
    predicted_order = [class_id for class_id, _, _ in predicted_runs]
    longer = max(len(reference_order), len(predicted_order))
    distance = _edit_distance(reference_order, predicted_order)
    return 1.0 - distance / longer if longer else 1.0


def score_sequence(reference: np.ndarray, prediction: np.ndarray, class_ids: tuple[int, ...]):
    """Calculate one video's fixed-class Macro-F1, normalized Edit and segment F1."""
    _validate_pair(reference, prediction)
    reference_runs, predicted_runs = _runs(reference), _runs(prediction)
    return {
        "macro_f1": _macro_f1(reference, prediction, class_ids),
        "edit_score": 100.0 * _normalized_edit(reference_runs, predicted_runs),
        "f1_10": _segment_f1(reference_runs, predicted_runs, 0.10),
        "f1_25": _segment_f1(reference_runs, predicted_runs, 0.25),
        "f1_50": _segment_f1(reference_runs, predicted_runs, 0.50),
    }


def _organizer_pair(reference: np.ndarray, prediction: np.ndarray):
    _validate_pair(reference, prediction)
    valid = ~np.isin(reference, tuple(STEP_EXCLUDED))
    if not valid.any():
        raise ValueError("The organizer score is undefined without eligible reference rows")
    return reference[valid], prediction[valid]


def score_organizer_steps(reference: np.ndarray, prediction: np.ndarray) -> dict:
    """Mirror the organizer step helper at b1cb307629d2cdf566893f0752d475629427f44d."""
    reference, prediction = _organizer_pair(reference, prediction)
    class_ids = tuple(np.union1d(reference, prediction))
    macro = _macro_f1(reference, prediction, class_ids)
    edit = _normalized_edit(_runs(reference), _runs(prediction))
    return {"organizer_macro_f1": macro, "organizer_edit": edit,
            "organizer_step_score": (macro + edit) / 2}


def score_repaired_steps(reference_original_ids: np.ndarray, predicted_dense_ids: np.ndarray) -> dict:
    """Score original reference IDs against independently inferred 0–11 dense outputs."""
    _validate_pair(reference_original_ids, predicted_dense_ids)
    n_classes = len(STEP_IDS)
    if predicted_dense_ids.dtype.kind not in "iu" or not np.isin(predicted_dense_ids, range(n_classes)).all():
        raise ValueError(f"Repaired predictions must use the {n_classes} dense step IDs (0 to {n_classes - 1})")
    if not np.isin(reference_original_ids, (*STEP_IDS, *STEP_EXCLUDED)).all():
        raise ValueError("Unknown original reference step code")
    prediction = np.asarray(STEP_IDS)[predicted_dense_ids.astype(np.intp)]
    reference, compact_prediction = _organizer_pair(reference_original_ids, prediction)
    return {
        "n_scored_rows": len(reference),
        "fixed_12_macro_f1": _macro_f1(reference, compact_prediction, STEP_IDS),
        **score_organizer_steps(reference, compact_prediction),
    }


def _saved_step_evaluation(model: str, mode: str, case_id: str,
                           reference: np.ndarray, prediction: np.ndarray):
    cleaned_reference, cleaned_prediction = _organizer_pair(reference, prediction)
    return {
        "prediction_source": "legacy_saved_class_ids", "model_tag": model, "sequence": mode,
        "aggregation": "video", "case_id": case_id, "n_videos": 1,
        "n_scored_rows": len(cleaned_reference),
        "n_outside_step_vocab": int((~np.isin(cleaned_prediction, STEP_IDS)).sum()),
        "fixed_12_macro_f1": _macro_f1(cleaned_reference, cleaned_prediction, STEP_IDS),
        **score_organizer_steps(cleaned_reference, cleaned_prediction),
    }


def _load_reference_scores(table3: Path, predictions_dir: Path):
    with table3.open(encoding="utf-8-sig", newline="") as handle:
        table_rows = list(csv.DictReader(handle))
    table_lookup = {row["model_tag"]: row for row in table_rows}
    if set(table_lookup) != set(MODEL_TAGS) or len(table_rows) != len(MODEL_TAGS):
        raise ValueError("Table 3 must contain one entry for each legacy model")

    for model in MODEL_TAGS:
        json_path = predictions_dir / f"{model}_metrics.json"
        with json_path.open(encoding="utf-8-sig") as handle:
            checkpoint_metrics = json.load(handle)
        for source, row in ((table3.name, table_lookup[model]), (json_path.name, checkpoint_metrics)):
            if row["model_tag"] != model or int(row["n_train"]) != 19 or int(row["n_val"]) != 5:
                raise ValueError(f"{source} contains unexpected legacy cohort metadata for {model}")
            values = {metric: float(row[metric]) for metric in REFERENCE_METRICS}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"{source} contains a nonfinite reference score for {model}")
            yield model, source, values


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]):
    temporary_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                prefix=path.stem + "-", suffix=".tmp", delete=False) as handle:
            temporary_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def replay(predictions_dir: Path, table3: Path, output_dir: Path) -> dict:
    ground_truth, models = load_saved_predictions(predictions_dir)
    reference_scores = list(_load_reference_scores(table3, predictions_dir))
    metric_fields = tuple(f"{mode}_{metric}" for mode in MODES for metric in METRIC_NAMES)
    aggregate_rows = {}
    rows = []
    exceptions = []
    step_evaluation_rows = []
    for model in MODEL_TAGS:
        model_rows = []
        model_step_rows = {mode: [] for mode in MODES}
        for case_id, n_rows in VALIDATION_LENGTHS.items():
            row = {
                "scoring_protocol": "legacy_15_slot_audit", "model_tag": model,
                "aggregation": "video", "case_id": case_id, "n_videos": 1, "n_rows": n_rows,
            }
            for mode, predicted in zip(MODES, models[model, case_id]):
                metrics = score_sequence(ground_truth[case_id], predicted, LEGACY_SLOTS)
                row.update({f"{mode}_{metric}": value for metric, value in metrics.items()})
                model_step_rows[mode].append(
                    _saved_step_evaluation(model, mode, case_id, ground_truth[case_id], predicted)
                )
                outside = predicted[~np.isin(predicted, STEP_IDS)]
                row[f"{mode}_outside_step_vocab"] = outside.size
                if outside.size:
                    codes, counts = np.unique(outside, return_counts=True)
                    detail = ", ".join(
                        f"ID {code}: {count} rows" for code, count in zip(codes, counts)
                    )
                    exceptions.append({
                        "kind": "legacy_prediction_outside_repaired_step_vocabulary",
                        "model_tag": model, "case_id": case_id,
                        "artifact": f"{model}_preds.npz",
                        "detail": f"Saved {mode} contains {detail}. Retained for the 15-slot audit.",
                    })
            model_rows.append(row)

        aggregate = {
            "scoring_protocol": "legacy_15_slot_audit", "model_tag": model,
            "aggregation": "equal_video_mean", "case_id": "", "n_videos": len(model_rows),
            "n_rows": sum(row["n_rows"] for row in model_rows),
            **{f"{mode}_outside_step_vocab": sum(row[f"{mode}_outside_step_vocab"] for row in model_rows)
               for mode in MODES},
            **{metric: float(np.mean([row[metric] for row in model_rows])) for metric in metric_fields},
        }
        aggregate_rows[model] = aggregate
        rows.extend([*model_rows, aggregate])
        for mode, step_rows in model_step_rows.items():
            step_evaluation_rows.extend(step_rows)
            step_evaluation_rows.append({
                "prediction_source": "legacy_saved_class_ids", "model_tag": model,
                "sequence": mode, "aggregation": "equal_video_mean", "case_id": "",
                "n_videos": len(step_rows),
                "n_scored_rows": sum(row["n_scored_rows"] for row in step_rows),
                "n_outside_step_vocab": sum(row["n_outside_step_vocab"] for row in step_rows),
                **{metric: float(np.mean([row[metric] for row in step_rows]))
                   for metric in ("fixed_12_macro_f1", *ORGANIZER_METRICS)},
            })

    comparison = []
    for model, source, values in reference_scores:
        for metric, expected in values.items():
            actual = aggregate_rows[model][metric]
            delta = actual - expected
            matches = abs(delta) <= TOLERANCE
            comparison.append({
                "model_tag": model, "reference": source, "metric": metric,
                "replayed": actual, "reported": expected, "delta": delta,
                "tolerance": TOLERANCE, "within_tolerance": matches,
            })
            if not matches:
                exceptions.append({
                    "kind": "replay_reference_mismatch", "model_tag": model, "case_id": "",
                    "artifact": source,
                    "detail": f"{metric} replayed {actual:.15g}, reported {expected:.15g}, "
                              f"delta {delta:+.15g}. Used the saved sequence verbatim.",
                })

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "legacy_replay.csv", (*REPLAY_METADATA, *metric_fields), rows)
    _write_csv(output_dir / "legacy_comparison.csv", (
        "model_tag", "reference", "metric", "replayed", "reported", "delta",
        "tolerance", "within_tolerance",
    ), comparison)
    _write_csv(output_dir / "replay_exceptions.csv", EXCEPTION_FIELDS, exceptions)
    _write_csv(output_dir / "step_evaluation.csv", STEP_AUDIT_FIELDS, step_evaluation_rows)

    return {
        "models": len(MODEL_TAGS), "videos": len(VALIDATION_LENGTHS),
        "reference_rows": sum(VALIDATION_LENGTHS.values()),
        "raw_comparisons": sum(row["metric"].startswith("raw_") for row in comparison),
        "raw_mismatches": sum(row["metric"].startswith("raw_") and not row["within_tolerance"]
                              for row in comparison),
        "saved_tsf_comparisons": sum(row["metric"].startswith("tsf_") for row in comparison),
        "saved_tsf_mismatches": sum(row["metric"].startswith("tsf_") and not row["within_tolerance"]
                                    for row in comparison),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--table3", type=Path, help="Legacy Table 3 CSV, if outside predictions directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    table3 = args.table3 or args.predictions_dir / "table3_workflow_benchmark_25videos.csv"
    summary = replay(args.predictions_dir, table3, args.output_dir)
    print(json.dumps(summary, indent=2))
    if summary["raw_mismatches"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
