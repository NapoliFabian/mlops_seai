#!/usr/bin/env python3
"""Train a two-level hierarchical Logistic Regression text classifier.

Level 1:
    One LogisticRegression model predicts category_level_1 from the existing
    TF-IDF feature matrix.

Level 2:
    One specialist classifier is trained for each level-1 category. Each
    specialist predicts category_level_2 using only examples belonging to
    that parent category.

The parent category is represented by selecting the corresponding specialist
(model routing), rather than appending its ID as a feature. Within a specialist
training set the parent category is constant, so a parent-ID feature would be
constant and would add no predictive information.

All artifacts are saved under models/hierarchical_logreg/ to avoid modifying
or mixing with other model directories.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import unicodedata
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a hierarchical Logistic Regression classifier."
    )
    parser.add_argument(
        "--x-train",
        default="data/processed/TF_IDF/X_train_tfidf.npz",
        help="Existing sparse TF-IDF training matrix (.npz).",
    )
    parser.add_argument(
        "--labels-dir",
        default="data/processed/Labels",
        help="Directory containing encoded training target arrays.",
    )
    parser.add_argument(
        "--encoders-dir",
        default="models/label_encoders",
        help="Directory containing the fitted LabelEncoder pickle files.",
    )
    parser.add_argument(
        "--output-dir",
        default="models/hierarchical_logreg",
        help="Dedicated output directory for this model family.",
    )
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=2000)
    parser.add_argument(
        "--solver",
        choices=["lbfgs", "saga", "liblinear"],
        default="lbfgs",
    )
    parser.add_argument(
        "--class-weight",
        choices=["none", "balanced"],
        default="none",
        help="Class weighting applied to the primary and specialist models.",
    )
    parser.add_argument("--seed", type=int, default=42)

    # MLflow / DagsHub tracking.
    parser.add_argument(
        "--experiment-name",
        default="Experiment: Hierarchical Logistic Regression",
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--dagshub-repo-owner",
        default="NapoliFabian",
        help="DagsHub repository owner.",
    )
    parser.add_argument(
        "--dagshub-repo-name",
        default="mlops_seai",
        help="DagsHub repository name.",
    )
    parser.add_argument(
        "--disable-mlflow",
        action="store_true",
        help="Disable MLflow/DagsHub tracking for this run.",
    )
    return parser.parse_args()


def initialize_mlflow(args: argparse.Namespace) -> Any:
    """Initialize DagsHub tracking and select the MLflow experiment."""
    try:
        import dagshub
        import mlflow
    except ImportError as exc:
        raise ImportError(
            "MLflow tracking is enabled, but 'mlflow' or 'dagshub' is not "
            "installed. Install them with: pip install mlflow dagshub. "
            "Alternatively, pass --disable-mlflow to train without tracking."
        ) from exc

    dagshub.init(
        repo_owner=args.dagshub_repo_owner,
        repo_name=args.dagshub_repo_name,
        mlflow=True,
    )
    mlflow.set_experiment(args.experiment_name)
    return mlflow


def log_training_to_mlflow(
    mlflow: Any,
    report: dict[str, Any],
    args: argparse.Namespace,
    x_train: sparse.csr_matrix,
    y_level_1: np.ndarray,
    y_level_2: np.ndarray,
) -> None:
    """Log training configuration, diagnostics and saved model artifacts."""
    primary = report["level_1"]
    branches = report["level_2"]

    # Primary-level diagnostic metric (measured on training data, not validation).
    mlflow.log_metric(
        "train_accuracy_level1_diagnostic",
        float(primary["train_accuracy_diagnostic_only"]),
    )

    # Sample-weighted aggregate of specialist training accuracies.
    valid_branch_results = [
        branch
        for branch in branches
        if branch["train_accuracy_diagnostic_only"] is not None
        and branch["n_samples"] > 0
    ]
    total_level2_samples = sum(item["n_samples"] for item in valid_branch_results)
    if total_level2_samples > 0:
        weighted_level2_accuracy = sum(
            float(item["train_accuracy_diagnostic_only"]) * item["n_samples"]
            for item in valid_branch_results
        ) / total_level2_samples
        mlflow.log_metric(
            "train_accuracy_level2_weighted_diagnostic",
            float(weighted_level2_accuracy),
        )

    mlflow.log_metrics(
        {
            "n_train_rows": float(x_train.shape[0]),
            "n_tfidf_features": float(x_train.shape[1]),
            "n_valid_level1_labels": float(np.sum(y_level_1 >= 0)),
            "n_valid_level2_labels": float(np.sum(y_level_2 >= 0)),
            "n_level2_branches": float(report["total_level_2_models"]),
            "n_logistic_regression_branches": float(
                report["logistic_regression_branches"]
            ),
            "n_constant_branches": float(report["constant_branches"]),
            "n_unavailable_branches": float(report["unavailable_branches"]),
        }
    )

    # Per-parent metrics make it possible to inspect branch-specific behaviour.
    for branch in branches:
        accuracy = branch["train_accuracy_diagnostic_only"]
        if accuracy is None:
            continue
        metric_key = (
            f"train_accuracy_level2_parent_{branch['parent_id']:03d}_"
            f"{slugify(branch['parent_name'])}"
        )
        mlflow.log_metric(metric_key, float(accuracy))
        mlflow.log_metric(
            f"n_samples_parent_{branch['parent_id']:03d}",
            float(branch["n_samples"]),
        )

    # DVC remains the canonical model/output versioning mechanism. MLflow stores
    # a copy of the complete trained hierarchy as run artifacts for inspection.
    output_dir = Path(args.output_dir)
    mlflow.log_artifacts(str(output_dir), artifact_path="hierarchical_logreg")

    mlflow.set_tag("model_family", "hierarchical_logistic_regression")
    mlflow.set_tag("feature_source", "existing_tfidf_sparse_matrix")
    mlflow.set_tag("training_metrics_type", "training_diagnostics_not_validation")


def load_label_encoder(path: Path, target_name: str) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Label encoder not found for {target_name}: {path}")
    with path.open("rb") as file:
        return pickle.load(file)


def load_inputs(args: argparse.Namespace) -> tuple[
    sparse.csr_matrix, np.ndarray, np.ndarray, Any, Any
]:
    x_path = Path(args.x_train)
    labels_dir = Path(args.labels_dir)
    encoders_dir = Path(args.encoders_dir)

    required_paths = [
        x_path,
        labels_dir / "y_train_category_level_1.npy",
        labels_dir / "y_train_category_level_2.npy",
        encoders_dir / "category_level_1_encoder.pkl",
        encoders_dir / "category_level_2_encoder.pkl",
    ]
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required training inputs are missing:\n  - " + "\n  - ".join(missing)
        )

    print("[LOAD] Loading TF-IDF matrix...")
    x_train = sparse.load_npz(x_path).tocsr().astype(np.float32)
    y_level_1 = np.load(
        labels_dir / "y_train_category_level_1.npy",
        allow_pickle=False,
    ).astype(np.int64)
    y_level_2 = np.load(
        labels_dir / "y_train_category_level_2.npy",
        allow_pickle=False,
    ).astype(np.int64)

    encoder_level_1 = load_label_encoder(
        encoders_dir / "category_level_1_encoder.pkl",
        "category_level_1",
    )
    encoder_level_2 = load_label_encoder(
        encoders_dir / "category_level_2_encoder.pkl",
        "category_level_2",
    )

    if x_train.shape[0] != len(y_level_1) or x_train.shape[0] != len(y_level_2):
        raise ValueError(
            "Row-count mismatch between TF-IDF and encoded labels: "
            f"X={x_train.shape[0]}, level_1={len(y_level_1)}, "
            f"level_2={len(y_level_2)}. Check that the featurization stage "
            "preserves the original train row order."
        )

    if y_level_1.ndim != 1 or y_level_2.ndim != 1:
        raise ValueError("Encoded label arrays must be one-dimensional.")

    if np.any(y_level_1 < -1) or np.any(y_level_2 < -1):
        raise ValueError("Encoded labels may use -1 for missing values, not values below -1.")

    n_level_1 = len(encoder_level_1.classes_)
    n_level_2 = len(encoder_level_2.classes_)

    if np.any(y_level_1 >= n_level_1):
        raise ValueError("category_level_1 contains IDs outside its LabelEncoder range.")
    if np.any(y_level_2 >= n_level_2):
        raise ValueError("category_level_2 contains IDs outside its LabelEncoder range.")

    print(
        f"[LOAD] X_train={x_train.shape} | "
        f"level_1 classes={n_level_1} | level_2 classes={n_level_2}"
    )
    return x_train, y_level_1, y_level_2, encoder_level_1, encoder_level_2


def make_classifier(args: argparse.Namespace) -> LogisticRegression:
    class_weight = None if args.class_weight == "none" else "balanced"
    return LogisticRegression(
        C=args.C,
        max_iter=args.max_iter,
        solver=args.solver,
        class_weight=class_weight,
        random_state=args.seed,
    )


def slugify(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_value = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", ascii_value).strip("_").lower()
    return slug or "category"


def train_hierarchical_models(
    x_train: sparse.csr_matrix,
    y_level_1: np.ndarray,
    y_level_2: np.ndarray,
    encoder_level_1: Any,
    encoder_level_2: Any,
    args: argparse.Namespace,
) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    branches_dir = output_dir / "branches"
    branches_dir.mkdir(parents=True, exist_ok=True)

    level_1_classes = [str(value) for value in encoder_level_1.classes_]
    level_2_classes = [str(value) for value in encoder_level_2.classes_]

    # ------------------------------------------------------------
    # LEVEL 1: one classifier for all primary categories
    # ------------------------------------------------------------
    primary_mask = y_level_1 >= 0
    if not primary_mask.any():
        raise ValueError("No valid category_level_1 labels found in training data.")

    primary_y = y_level_1[primary_mask]
    primary_classes_present = np.unique(primary_y)
    if len(primary_classes_present) < 2:
        raise ValueError(
            "The primary classifier requires at least two observed classes; "
            f"found {len(primary_classes_present)}."
        )

    print("\n[LEVEL 1] Training primary-category Logistic Regression...")
    primary_model = make_classifier(args)
    primary_model.fit(x_train[primary_mask], primary_y)
    primary_train_accuracy = float(
        primary_model.score(x_train[primary_mask], primary_y)
    )
    joblib.dump(primary_model, output_dir / "level1_classifier.joblib")

    primary_summary = {
        "n_samples": int(primary_mask.sum()),
        "n_classes": int(len(primary_classes_present)),
        "train_accuracy_diagnostic_only": primary_train_accuracy,
        "classes": [
            {
                "id": int(class_id),
                "name": level_1_classes[int(class_id)],
                "samples": int(np.sum(primary_y == class_id)),
            }
            for class_id in primary_classes_present
        ],
    }

    print(
        f"[LEVEL 1] samples={int(primary_mask.sum()):,} | "
        f"classes={len(primary_classes_present)} | "
        f"train accuracy (diagnostic)={primary_train_accuracy:.4f}"
    )

    # ------------------------------------------------------------
    # LEVEL 2: one specialist per primary category
    # ------------------------------------------------------------
    branches: dict[str, Any] = {}
    branch_summaries: list[dict[str, Any]] = []

    print("\n[LEVEL 2] Training one specialist per primary category...")

    for parent_id, parent_name in enumerate(level_1_classes):
        branch_mask = (y_level_1 == parent_id) & (y_level_2 >= 0)
        branch_y = y_level_2[branch_mask]
        child_class_ids = np.unique(branch_y)

        branch_key = f"{parent_id:03d}_{slugify(parent_name)}"
        branch_dir = branches_dir / branch_key
        branch_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"\n[BRANCH] {parent_name} (id={parent_id}) | "
            f"samples={int(branch_mask.sum()):,} | "
            f"subcategories={len(child_class_ids)}"
        )

        if len(child_class_ids) == 0:
            # Keep metadata for all parents; inference can report no available child model.
            branch_artifact = {
                "model_type": "unavailable",
                "parent_id": int(parent_id),
                "parent_name": parent_name,
                "child_class_ids": [],
            }
            joblib.dump(branch_artifact, branch_dir / "classifier.joblib")
            branch_status = "unavailable"
            train_accuracy = None

        elif len(child_class_ids) == 1:
            # LogisticRegression cannot fit a single-class target. Store a constant predictor.
            only_child_id = int(child_class_ids[0])
            branch_artifact = {
                "model_type": "constant",
                "parent_id": int(parent_id),
                "parent_name": parent_name,
                "child_class_ids": [only_child_id],
                "constant_class_id": only_child_id,
            }
            joblib.dump(branch_artifact, branch_dir / "classifier.joblib")
            branch_status = "constant"
            train_accuracy = 1.0
            print(
                f"[BRANCH] Only one subcategory: "
                f"{level_2_classes[only_child_id]}. Using constant predictor."
            )

        else:
            branch_model = make_classifier(args)
            branch_model.fit(x_train[branch_mask], branch_y)
            train_accuracy = float(
                branch_model.score(x_train[branch_mask], branch_y)
            )
            branch_artifact = {
                "model_type": "logistic_regression",
                "parent_id": int(parent_id),
                "parent_name": parent_name,
                "child_class_ids": [int(value) for value in child_class_ids],
                "model": branch_model,
            }
            joblib.dump(branch_artifact, branch_dir / "classifier.joblib")
            branch_status = "logistic_regression"

        child_counts = {
            str(int(child_id)): int(np.sum(branch_y == child_id))
            for child_id in child_class_ids
        }
        branch_info = {
            "parent_id": int(parent_id),
            "parent_name": parent_name,
            "branch_key": branch_key,
            "model_path": str((branch_dir / "classifier.joblib").as_posix()),
            "status": branch_status,
            "n_samples": int(branch_mask.sum()),
            "n_subcategories": int(len(child_class_ids)),
            "child_class_ids": [int(value) for value in child_class_ids],
            "child_classes": [
                {
                    "id": int(child_id),
                    "name": level_2_classes[int(child_id)],
                    "samples": child_counts[str(int(child_id))],
                }
                for child_id in child_class_ids
            ],
            "train_accuracy_diagnostic_only": train_accuracy,
        }
        branches[str(parent_id)] = branch_info
        branch_summaries.append(branch_info)

        if train_accuracy is not None:
            print(
                f"[BRANCH] status={branch_status} | "
                f"train accuracy (diagnostic)={train_accuracy:.4f}"
            )
        else:
            print(f"[BRANCH] status={branch_status}")

    # ------------------------------------------------------------
    # METADATA / REPRODUCIBILITY
    # ------------------------------------------------------------
    metadata = {
        "model_family": "hierarchical_logistic_regression",
        "feature_source": "existing TF-IDF sparse matrix",
        "feature_file": str(Path(args.x_train).as_posix()),
        "n_features": int(x_train.shape[1]),
        "n_training_rows": int(x_train.shape[0]),
        "missing_label_value": -1,
        "conditioning": (
            "Each level-2 classifier is specialized to one level-1 category. "
            "The parent category is represented by branch selection, not an "
            "additional feature, because it is constant within that branch."
        ),
        "level_1": {
            "classifier_path": "level1_classifier.joblib",
            "classes": level_1_classes,
            "training": primary_summary,
        },
        "level_2": {
            "branches": branches,
        },
        "hyperparameters": {
            "C": args.C,
            "max_iter": args.max_iter,
            "solver": args.solver,
            "class_weight": args.class_weight,
            "random_state": args.seed,
        },
    }

    with (output_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    # A concise training report that can be tracked by DVC and inspected easily.
    report = {
        "level_1": primary_summary,
        "level_2": branch_summaries,
        "total_level_2_models": len(branch_summaries),
        "logistic_regression_branches": sum(
            item["status"] == "logistic_regression" for item in branch_summaries
        ),
        "constant_branches": sum(
            item["status"] == "constant" for item in branch_summaries
        ),
        "unavailable_branches": sum(
            item["status"] == "unavailable" for item in branch_summaries
        ),
    }
    with (output_dir / "training_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print("\n[OUTPUT] Hierarchical models saved to:")
    print(f"         {output_dir.resolve()}")
    print("[OUTPUT] Main model: level1_classifier.joblib")
    print(f"[OUTPUT] Specialist models: {branches_dir}")
    print("[OUTPUT] Metadata: metadata.json")
    print("[OUTPUT] Summary: training_summary.json")

    return report


def main() -> None:
    args = parse_args()
    if args.C <= 0:
        raise ValueError("--C must be greater than zero.")
    if args.max_iter <= 0:
        raise ValueError("--max-iter must be greater than zero.")

    mlflow = None if args.disable_mlflow else initialize_mlflow(args)

    def run_training() -> None:
        (
            x_train,
            y_level_1,
            y_level_2,
            encoder_level_1,
            encoder_level_2,
        ) = load_inputs(args)

        if mlflow is not None:
            mlflow.log_params(
                {
                    "model_family": "hierarchical_logistic_regression",
                    "C": args.C,
                    "max_iter": args.max_iter,
                    "solver": args.solver,
                    "class_weight": args.class_weight,
                    "random_state": args.seed,
                    "n_tfidf_features": x_train.shape[1],
                    "n_train_rows": x_train.shape[0],
                    "n_level1_classes_in_encoder": len(encoder_level_1.classes_),
                    "n_level2_classes_in_encoder": len(encoder_level_2.classes_),
                    "feature_file": str(Path(args.x_train).as_posix()),
                }
            )

        report = train_hierarchical_models(
            x_train=x_train,
            y_level_1=y_level_1,
            y_level_2=y_level_2,
            encoder_level_1=encoder_level_1,
            encoder_level_2=encoder_level_2,
            args=args,
        )

        if mlflow is not None:
            log_training_to_mlflow(
                mlflow=mlflow,
                report=report,
                args=args,
                x_train=x_train,
                y_level_1=y_level_1,
                y_level_2=y_level_2,
            )

    if mlflow is None:
        run_training()
    else:
        run_name = f"HierarchicalLogReg_C{args.C}_{args.solver}"
        with mlflow.start_run(run_name=run_name):
            mlflow.set_tag("project", "mlops_seai")
            mlflow.set_tag("hierarchy", "category_level_1_to_category_level_2")
            run_training()


if __name__ == "__main__":
    main()
