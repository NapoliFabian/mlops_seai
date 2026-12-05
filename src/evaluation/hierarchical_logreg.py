#!/usr/bin/env python3
"""Evaluate a hierarchical Logistic Regression model.

IMPORTANT ROUTING BEHAVIOUR:
    1. Predict category_level_1 for every test example.
    2. Route each example to the specialist selected by that PREDICTED
       category_level_1.
    3. Predict category_level_2 with that specialist.

Ground-truth category_level_1 is used only to calculate evaluation metrics;
never to select a level-2 model during inference/evaluation.
"""

from __future__ import annotations

import argparse
import json
import pickle
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate hierarchical Logistic Regression. Level-2 specialists "
            "are selected using the predicted level-1 category."
        )
    )
    parser.add_argument(
        "--x-test",
        default="data/processed/TF_IDF/X_test_tfidf.npz",
        help="Existing sparse TF-IDF test matrix (.npz).",
    )
    parser.add_argument(
        "--labels-dir",
        default="data/processed/Labels",
        help="Directory containing encoded test labels.",
    )
    parser.add_argument(
        "--encoders-dir",
        default="models/label_encoders",
        help="Directory containing fitted LabelEncoder pickle files.",
    )
    parser.add_argument(
        "--model-dir",
        default="models/hierarchical_logreg",
        help="Directory produced by hierarchical_logreg.py training.",
    )
    parser.add_argument(
        "--reports-dir",
        default="reports/hierarchical_logreg/evaluation",
        help="Directory in which evaluation reports are saved.",
    )
    parser.add_argument(
        "--disable-mlflow",
        action="store_true",
        help="Do not log metrics and reports to DagsHub MLflow.",
    )
    return parser.parse_args()


# -----------------------------------------------------------------------------
# INPUT LOADING
# -----------------------------------------------------------------------------

def load_pickle(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("rb") as file:
        return pickle.load(file)


def load_inputs(args: argparse.Namespace):
    x_path = Path(args.x_test)
    labels_dir = Path(args.labels_dir)
    encoders_dir = Path(args.encoders_dir)
    model_dir = Path(args.model_dir)

    required = [
        x_path,
        labels_dir / "y_test_category_level_1.npy",
        labels_dir / "y_test_category_level_2.npy",
        encoders_dir / "category_level_1_encoder.pkl",
        encoders_dir / "category_level_2_encoder.pkl",
        model_dir / "level1_classifier.joblib",
        model_dir / "metadata.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required evaluation inputs are missing:\n  - "
            + "\n  - ".join(missing)
        )

    print("\n========== DATA LOADING ==========")
    X_test = sparse.load_npz(x_path).tocsr().astype(np.float32)
    y_level_1 = np.load(
        labels_dir / "y_test_category_level_1.npy", allow_pickle=False
    ).astype(np.int64).ravel()
    y_level_2 = np.load(
        labels_dir / "y_test_category_level_2.npy", allow_pickle=False
    ).astype(np.int64).ravel()

    encoder_level_1 = load_pickle(
        encoders_dir / "category_level_1_encoder.pkl"
    )
    encoder_level_2 = load_pickle(
        encoders_dir / "category_level_2_encoder.pkl"
    )

    with (model_dir / "metadata.json").open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if X_test.shape[0] != len(y_level_1) or X_test.shape[0] != len(y_level_2):
        raise ValueError(
            "Row-count mismatch between TF-IDF and test labels: "
            f"X={X_test.shape[0]}, level_1={len(y_level_1)}, "
            f"level_2={len(y_level_2)}. Check the split/featurization row order."
        )

    if np.any(y_level_1 < -1) or np.any(y_level_2 < -1):
        raise ValueError("Encoded labels may use -1 for missing values only.")
    if np.any(y_level_1 >= len(encoder_level_1.classes_)):
        raise ValueError("Test category_level_1 contains an unknown encoded ID.")
    if np.any(y_level_2 >= len(encoder_level_2.classes_)):
        raise ValueError("Test category_level_2 contains an unknown encoded ID.")

    expected_features = int(metadata.get("n_features", -1))
    if expected_features != X_test.shape[1]:
        raise ValueError(
            "TF-IDF feature dimension differs from training: "
            f"model expects {expected_features}, test matrix has {X_test.shape[1]}. "
            "Regenerate train/test TF-IDF with the same fitted vectorizer and "
            "retrain the hierarchical classifiers."
        )

    metadata_level_1 = metadata.get("level_1", {}).get("classes", [])
    encoder_level_1_names = [str(v) for v in encoder_level_1.classes_]
    if metadata_level_1 and metadata_level_1 != encoder_level_1_names:
        raise ValueError(
            "The category_level_1 encoder does not match the encoder used "
            "when the hierarchical model was trained."
        )

    # Validate that the global level-2 label encoder still matches the IDs/names
    # recorded for each specialist during training.
    encoder_level_2_names = [str(v) for v in encoder_level_2.classes_]
    for branch in metadata.get("level_2", {}).get("branches", {}).values():
        for child in branch.get("child_classes", []):
            child_id = int(child["id"])
            child_name = str(child["name"])
            if child_id < 0 or child_id >= len(encoder_level_2_names):
                raise ValueError(
                    f"Invalid level-2 class ID {child_id} in model metadata."
                )
            if encoder_level_2_names[child_id] != child_name:
                raise ValueError(
                    "The category_level_2 encoder does not match the encoder "
                    "used when the hierarchical model was trained. "
                    f"ID {child_id}: metadata={child_name!r}, "
                    f"encoder={encoder_level_2_names[child_id]!r}."
                )

    print(
        f"[LOAD] X_test={X_test.shape} | "
        f"valid level_1 labels={(y_level_1 >= 0).sum():,}/{len(y_level_1):,} | "
        f"valid level_2 labels={(y_level_2 >= 0).sum():,}/{len(y_level_2):,}"
    )
    print(
        f"[LOAD] level_1 classes={len(encoder_level_1.classes_)} | "
        f"level_2 classes={len(encoder_level_2.classes_)}"
    )

    return (
        X_test,
        y_level_1,
        y_level_2,
        encoder_level_1,
        encoder_level_2,
        metadata,
    )


# -----------------------------------------------------------------------------
# PREDICTION: ROUTE BY THE PREDICTED PARENT CATEGORY
# -----------------------------------------------------------------------------

def predict_hierarchically(
    X_test: sparse.csr_matrix,
    model_dir: Path,
    metadata: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Predict level 1, then route each row by predicted level-1 ID.

    This function deliberately does not accept y_level_1: the ground-truth
    parent labels cannot accidentally be used for specialist selection.
    """
    print("\n========== HIERARCHICAL INFERENCE ==========")

    primary_model = joblib.load(model_dir / "level1_classifier.joblib")
    y_pred_level_1 = primary_model.predict(X_test).astype(np.int64)
    primary_probabilities = primary_model.predict_proba(X_test)

    # sklearn's predict() chooses the maximum-probability class. Locate that
    # class in classes_ so the confidence also works with non-contiguous IDs.
    primary_class_to_column = {
        int(class_id): column
        for column, class_id in enumerate(primary_model.classes_)
    }
    p_predicted_parent = np.asarray(
        [
            primary_probabilities[row, primary_class_to_column[int(parent_id)]]
            for row, parent_id in enumerate(y_pred_level_1)
        ],
        dtype=np.float64,
    )

    n_rows = X_test.shape[0]
    y_pred_level_2 = np.full(n_rows, -1, dtype=np.int64)
    p_predicted_child = np.zeros(n_rows, dtype=np.float64)
    routed_branch_status = np.full(n_rows, "unavailable", dtype=object)

    branches = metadata.get("level_2", {}).get("branches", {})
    if not branches:
        raise ValueError("No level-2 branch metadata found in model metadata.json.")

    # Critical: groups are formed from y_pred_level_1, NOT the true test labels.
    for predicted_parent_id in np.unique(y_pred_level_1):
        row_mask = y_pred_level_1 == predicted_parent_id
        parent_key = str(int(predicted_parent_id))

        if parent_key not in branches:
            warnings.warn(
                f"No specialist metadata for predicted parent ID {parent_key}; "
                "these rows will receive no level-2 prediction."
            )
            continue

        branch_info = branches[parent_key]
        # The training script stores both branch_key and a project-relative
        # model_path. Resolve through the known artifact layout so a custom
        # --model-dir also works and we do not duplicate the directory prefix.
        branch_key = branch_info.get("branch_key")
        if branch_key:
            branch_model_path = (
                model_dir / "branches" / branch_key / "classifier.joblib"
            )
        else:
            relative_model_path = Path(branch_info["model_path"])
            branch_model_path = (
                relative_model_path
                if relative_model_path.is_absolute()
                else Path.cwd() / relative_model_path
            )
        if not branch_model_path.is_file():
            raise FileNotFoundError(
                f"Specialist model for predicted parent "
                f"'{branch_info.get('parent_name', parent_key)}' not found: "
                f"{branch_model_path}"
            )

        branch_artifact = joblib.load(branch_model_path)
        model_type = branch_artifact.get("model_type")
        X_branch = X_test[row_mask]
        row_indices = np.flatnonzero(row_mask)

        if model_type == "logistic_regression":
            specialist = branch_artifact.get("model")
            if specialist is None:
                raise ValueError(f"Missing LogisticRegression object in {branch_model_path}")

            child_predictions = specialist.predict(X_branch).astype(np.int64)
            child_probabilities = specialist.predict_proba(X_branch)
            child_class_to_column = {
                int(class_id): column
                for column, class_id in enumerate(specialist.classes_)
            }
            child_confidence = np.asarray(
                [
                    child_probabilities[row, child_class_to_column[int(child_id)]]
                    for row, child_id in enumerate(child_predictions)
                ],
                dtype=np.float64,
            )

            y_pred_level_2[row_indices] = child_predictions
            p_predicted_child[row_indices] = child_confidence
            routed_branch_status[row_indices] = "logistic_regression"

        elif model_type == "constant":
            constant_class_id = int(branch_artifact["constant_class_id"])
            y_pred_level_2[row_indices] = constant_class_id
            p_predicted_child[row_indices] = 1.0
            routed_branch_status[row_indices] = "constant"

        elif model_type == "unavailable":
            # Keep -1 and zero confidence; no child labels were available to train.
            routed_branch_status[row_indices] = "unavailable"

        else:
            raise ValueError(
                f"Unknown specialist model_type={model_type!r} in {branch_model_path}"
            )

        print(
            f"[ROUTE] predicted parent={branch_info.get('parent_name', parent_key)} "
            f"| rows={len(row_indices):,} | specialist={model_type}"
        )

    return {
        "y_pred_level_1": y_pred_level_1,
        "y_pred_level_2": y_pred_level_2,
        "p_predicted_parent": p_predicted_parent,
        "p_predicted_child": p_predicted_child,
        "p_joint_path": p_predicted_parent * p_predicted_child,
        "routed_branch_status": routed_branch_status,
    }


# -----------------------------------------------------------------------------
# METRICS / REPORTS
# -----------------------------------------------------------------------------

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int):
    class_ids = np.arange(n_classes, dtype=np.int64)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(
                y_true, y_pred, labels=class_ids, average="macro", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true, y_pred, labels=class_ids, average="macro", zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true, y_pred, labels=class_ids, average="macro", zero_division=0
            )
        ),
        "precision_weighted": float(
            precision_score(
                y_true, y_pred, labels=class_ids, average="weighted", zero_division=0
            )
        ),
        "recall_weighted": float(
            recall_score(
                y_true, y_pred, labels=class_ids, average="weighted", zero_division=0
            )
        ),
        "f1_weighted": float(
            f1_score(
                y_true, y_pred, labels=class_ids, average="weighted", zero_division=0
            )
        ),
        "n_test": int(len(y_true)),
        "n_classes": int(n_classes),
    }


def save_classification_report(
    output_dir: Path,
    stem: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    class_ids = list(range(len(class_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=class_ids,
        target_names=class_names,
        zero_division=0,
    )

    with (output_dir / f"{stem}.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    (output_dir / f"{stem}.txt").write_text(report_text, encoding="utf-8")
    return report


def save_confusion_matrix(
    output_dir: Path,
    stem: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> None:
    """Save a confusion matrix and preserve missing predictions as a column."""
    n_classes = len(class_names)
    no_prediction_id = n_classes
    y_pred_for_cm = np.where(y_pred < 0, no_prediction_id, y_pred)
    labels = list(range(n_classes + 1))
    matrix = confusion_matrix(y_true, y_pred_for_cm, labels=labels)
    names = list(class_names) + ["NO_PREDICTION"]
    frame = pd.DataFrame(matrix, index=names, columns=names)
    frame.index.name = "true_label"
    frame.columns.name = "predicted_label"
    frame.to_csv(output_dir / f"{stem}.csv")


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.reports_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_dir)

    (
        X_test,
        y_true_level_1,
        y_true_level_2,
        encoder_level_1,
        encoder_level_2,
        metadata,
    ) = load_inputs(args)

    predictions = predict_hierarchically(
        X_test=X_test,
        model_dir=model_dir,
        metadata=metadata,
    )
    y_pred_level_1 = predictions["y_pred_level_1"]
    y_pred_level_2 = predictions["y_pred_level_2"]

    level_1_names = [str(value) for value in encoder_level_1.classes_]
    level_2_names = [str(value) for value in encoder_level_2.classes_]

    # LEVEL 1: assess only rows with a known ground-truth primary label.
    valid_level_1 = y_true_level_1 >= 0
    if not valid_level_1.any():
        raise ValueError("No valid category_level_1 labels available in the test set.")

    level_1_true_eval = y_true_level_1[valid_level_1]
    level_1_pred_eval = y_pred_level_1[valid_level_1]
    level_1_metrics = calculate_metrics(
        level_1_true_eval,
        level_1_pred_eval,
        len(level_1_names),
    )
    save_classification_report(
        output_dir,
        "classification_report_level1",
        level_1_true_eval,
        level_1_pred_eval,
        level_1_names,
    )
    save_confusion_matrix(
        output_dir,
        "confusion_matrix_level1",
        level_1_true_eval,
        level_1_pred_eval,
        level_1_names,
    )

    # LEVEL 2 END-TO-END: routing above was performed using predicted level 1.
    # For a fully hierarchical assessment, require both true labels to exist.
    valid_hierarchy = (y_true_level_1 >= 0) & (y_true_level_2 >= 0)
    if not valid_hierarchy.any():
        raise ValueError(
            "No test rows have both category_level_1 and category_level_2 labels."
        )

    level_2_true_eval = y_true_level_2[valid_hierarchy]
    level_2_pred_eval = y_pred_level_2[valid_hierarchy]
    level_2_metrics = calculate_metrics(
        level_2_true_eval,
        level_2_pred_eval,
        len(level_2_names),
    )
    save_classification_report(
        output_dir,
        "classification_report_level2_end_to_end",
        level_2_true_eval,
        level_2_pred_eval,
        level_2_names,
    )
    save_confusion_matrix(
        output_dir,
        "confusion_matrix_level2_end_to_end",
        level_2_true_eval,
        level_2_pred_eval,
        level_2_names,
    )

    # A strict hierarchical prediction is correct only when both levels match.
    hierarchy_exact_match = (
        (y_pred_level_1[valid_hierarchy] == y_true_level_1[valid_hierarchy])
        & (y_pred_level_2[valid_hierarchy] == y_true_level_2[valid_hierarchy])
    )
    hierarchy_accuracy = float(np.mean(hierarchy_exact_match))

    # Diagnostic: child performance on examples whose PREDICTED parent happened
    # to be correct. This still uses predicted-parent routing; the ground truth
    # is only used after prediction to form the diagnostic subset.
    correct_parent_route = (
        valid_hierarchy
        & (y_pred_level_1 == y_true_level_1)
    )
    if correct_parent_route.any():
        child_accuracy_given_correct_route = float(
            accuracy_score(
                y_true_level_2[correct_parent_route],
                y_pred_level_2[correct_parent_route],
            )
        )
    else:
        child_accuracy_given_correct_route = None

    routing_status = predictions["routed_branch_status"]
    routed_valid = valid_hierarchy
    branch_available = routing_status != "unavailable"
    routing_coverage = float(np.mean(branch_available[routed_valid]))

    # Per-predicted-parent diagnostics. Rows are grouped by the parent actually
    # predicted by the first-stage model, not by their true parent label.
    branch_rows = []
    for parent_id, parent_name in enumerate(level_1_names):
        selected = valid_hierarchy & (y_pred_level_1 == parent_id)
        if not selected.any():
            continue
        branch_rows.append(
            {
                "predicted_parent_id": int(parent_id),
                "predicted_parent": parent_name,
                "n_routed_test_samples": int(selected.sum()),
                "true_parent_accuracy_within_routed_group": float(
                    accuracy_score(
                        y_true_level_1[selected],
                        y_pred_level_1[selected],
                    )
                ),
                "child_accuracy_with_predicted_parent_routing": float(
                    accuracy_score(
                        y_true_level_2[selected],
                        y_pred_level_2[selected],
                    )
                ),
                "specialist_status": str(routing_status[np.flatnonzero(selected)[0]]),
            }
        )
    pd.DataFrame(branch_rows).to_csv(
        output_dir / "per_predicted_parent_metrics.csv", index=False
    )

    metrics = {
        "level_1": level_1_metrics,
        "level_2_end_to_end_predicted_parent_routing": level_2_metrics,
        "hierarchical": {
            "exact_match_accuracy": hierarchy_accuracy,
            "child_accuracy_given_correct_predicted_parent": (
                child_accuracy_given_correct_route
            ),
            "level_2_routing_coverage": routing_coverage,
            "n_test_with_both_labels": int(valid_hierarchy.sum()),
            "n_test_with_correct_predicted_parent": int(
                correct_parent_route.sum()
            ),
            "n_test_with_unavailable_specialist": int(
                np.sum(routed_valid & ~branch_available)
            ),
            "routing_policy": "predicted_category_level_1_only",
        },
    }

    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    # Save row-aligned predictions for error analysis.
    predictions_frame = pd.DataFrame(
        {
            "test_row_index": np.arange(len(y_true_level_1)),
            "true_category_level_1_id": y_true_level_1,
            "pred_category_level_1_id": y_pred_level_1,
            "true_category_level_2_id": y_true_level_2,
            "pred_category_level_2_id": y_pred_level_2,
            "true_category_level_1": [
                level_1_names[value] if value >= 0 else None
                for value in y_true_level_1
            ],
            "pred_category_level_1": [
                level_1_names[value] for value in y_pred_level_1
            ],
            "true_category_level_2": [
                level_2_names[value] if value >= 0 else None
                for value in y_true_level_2
            ],
            "pred_category_level_2": [
                level_2_names[value] if 0 <= value < len(level_2_names) else None
                for value in y_pred_level_2
            ],
            "p_predicted_parent": predictions["p_predicted_parent"],
            "p_predicted_child_given_parent": predictions["p_predicted_child"],
            "p_joint_path": predictions["p_joint_path"],
            "routed_specialist_status": routing_status,
            "level_1_correct": y_pred_level_1 == y_true_level_1,
            "level_2_correct": y_pred_level_2 == y_true_level_2,
            "hierarchy_exact_match": (
                (y_pred_level_1 == y_true_level_1)
                & (y_pred_level_2 == y_true_level_2)
                & (y_true_level_1 >= 0)
                & (y_true_level_2 >= 0)
            ),
        }
    )
    predictions_frame.to_csv(output_dir / "predictions.csv", index=False)

    print("\n========== EVALUATION SUMMARY ==========")
    print(
        f"Level 1 | accuracy={level_1_metrics['accuracy']:.4f} | "
        f"macro-F1={level_1_metrics['f1_macro']:.4f} | "
        f"n={level_1_metrics['n_test']:,}"
    )
    print(
        f"Level 2 E2E | accuracy={level_2_metrics['accuracy']:.4f} | "
        f"macro-F1={level_2_metrics['f1_macro']:.4f} | "
        f"n={level_2_metrics['n_test']:,}"
    )
    print(f"Hierarchical exact-match accuracy={hierarchy_accuracy:.4f}")
    print(f"Level-2 routing coverage={routing_coverage:.2%}")
    print(f"[OUTPUT] Reports saved to {output_dir.resolve()}")

    if not args.disable_mlflow:
        log_to_mlflow(args, metrics, output_dir, metadata)

    return metrics


# -----------------------------------------------------------------------------
# OPTIONAL MLFLOW LOGGING
# -----------------------------------------------------------------------------

def log_to_mlflow(
    args: argparse.Namespace,
    metrics: dict[str, Any],
    reports_dir: Path,
    metadata: dict[str, Any],
) -> None:
    """Log evaluation metrics/reports; do not upload model weights again."""
    try:
        import dagshub
        import mlflow

        dagshub.init(
            repo_owner="NapoliFabian",
            repo_name="mlops_seai",
            mlflow=True,
        )
        mlflow.set_experiment("Experiment: Hierarchical Logistic Regression")

        flat_metrics = {
            "level1_accuracy": metrics["level_1"]["accuracy"],
            "level1_f1_macro": metrics["level_1"]["f1_macro"],
            "level1_f1_weighted": metrics["level_1"]["f1_weighted"],
            "level2_e2e_accuracy": metrics[
                "level_2_end_to_end_predicted_parent_routing"
            ]["accuracy"],
            "level2_e2e_f1_macro": metrics[
                "level_2_end_to_end_predicted_parent_routing"
            ]["f1_macro"],
            "level2_e2e_f1_weighted": metrics[
                "level_2_end_to_end_predicted_parent_routing"
            ]["f1_weighted"],
            "hierarchical_exact_match_accuracy": metrics["hierarchical"][
                "exact_match_accuracy"
            ],
            "level2_routing_coverage": metrics["hierarchical"][
                "level_2_routing_coverage"
            ],
        }

        params = {
            "model_family": metadata.get("model_family", "hierarchical_logreg"),
            "n_features": int(metadata.get("n_features", -1)),
            "routing_policy": "predicted_category_level_1_only",
            **{
                f"train_{key}": value
                for key, value in metadata.get("hyperparameters", {}).items()
                if value is not None
            },
        }

        with mlflow.start_run(run_name="Hierarchical Logistic Regression - Evaluation"):
            mlflow.log_params(params)
            mlflow.log_metrics(flat_metrics)
            mlflow.log_artifacts(str(reports_dir), artifact_path="evaluation")

        print("[MLFLOW] Evaluation metrics and reports logged successfully.")
    except Exception as exc:  # Evaluation should remain usable if remote logging fails.
        print(f"[MLFLOW][WARNING] Could not log evaluation to MLflow: {exc}")


def main() -> None:
    args = parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
