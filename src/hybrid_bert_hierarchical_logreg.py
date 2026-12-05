#!/usr/bin/env python3
"""Evaluate a hybrid BERT -> hierarchical Logistic Regression classifier.

Pipeline:
    1. BERT predicts category_level_1 from (title, content).
    2. The predicted parent ID selects the matching TF-IDF Logistic Regression
       specialist to predict category_level_2.

The script also evaluates the original hierarchical Logistic Regression
pipeline and an oracle-routing diagnostic (ground-truth parent used only to
estimate specialist performance when routing is perfect).

Expected project artifacts:
    models/bert_base_multioutput/
        encoder/
        tokenizer/
        classification_heads.pt
        model_config.json
    models/hierarchical_logreg/
        level1_classifier.joblib
        metadata.json
        branches/<branch_key>/classifier.joblib
    data/interim/split/test.csv
    data/processed/TF_IDF/X_test_tfidf.npz
    data/processed/Labels/y_test_category_level_{1,2}.npy
    models/label_encoders/category_level_{1,2}_encoder.pkl
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from models.bert import load_bert_classifier  # noqa: E402


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate BERT category_level_1 routing with hierarchical "
            "TF-IDF Logistic Regression specialists for category_level_2."
        )
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=Path("data/interim/split/test.csv"),
    )
    parser.add_argument(
        "--tfidf-test",
        type=Path,
        default=Path("data/processed/TF_IDF/X_test_tfidf.npz"),
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=Path("data/processed/Labels"),
    )
    parser.add_argument(
        "--encoders-dir",
        type=Path,
        default=Path("models/label_encoders"),
    )
    parser.add_argument(
        "--bert-model-dir",
        type=Path,
        default=Path("models/bert_base_multioutput"),
        help="Directory created by save_bert_artifacts().",
    )
    parser.add_argument(
        "--hierarchical-model-dir",
        type=Path,
        default=Path("models/hierarchical_logreg"),
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports/hybrid_bert_hierarchical_logreg/evaluation"),
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CUDA FP16 autocast for BERT inference when CUDA is available.",
    )
    parser.add_argument(
        "--disable-mlflow",
        action="store_true",
        help="Do not initialize DagsHub/MLflow tracking.",
    )
    return parser.parse_args()


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------


def resolve_project_path(path: Path) -> Path:
    """Resolve relative CLI paths against the repository root."""
    return path if path.is_absolute() else ROOT_DIR / path


def load_pickle(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required pickle file not found: {path}")
    with path.open("rb") as file:
        return pickle.load(file)


def load_inputs(args: argparse.Namespace):
    test_csv = resolve_project_path(args.test_csv)
    tfidf_path = resolve_project_path(args.tfidf_test)
    labels_dir = resolve_project_path(args.labels_dir)
    encoders_dir = resolve_project_path(args.encoders_dir)
    hierarchy_dir = resolve_project_path(args.hierarchical_model_dir)

    required = [
        test_csv,
        tfidf_path,
        labels_dir / "y_test_category_level_1.npy",
        labels_dir / "y_test_category_level_2.npy",
        encoders_dir / "category_level_1_encoder.pkl",
        encoders_dir / "category_level_2_encoder.pkl",
        hierarchy_dir / "level1_classifier.joblib",
        hierarchy_dir / "metadata.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required hybrid-evaluation inputs are missing:\n  - "
            + "\n  - ".join(missing)
        )

    print("\n========== TEST DATA LOADING ==========")
    dataframe = pd.read_csv(test_csv)
    X_tfidf = sparse.load_npz(tfidf_path).tocsr().astype(np.float32)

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

    n_rows = len(dataframe)
    if not (X_tfidf.shape[0] == len(y_level_1) == len(y_level_2) == n_rows):
        raise ValueError(
            "Row-count mismatch. The test CSV, TF-IDF matrix and label arrays "
            "must preserve exactly the same row order and number of samples. "
            f"CSV={n_rows}, TF-IDF={X_tfidf.shape[0]}, "
            f"level1={len(y_level_1)}, level2={len(y_level_2)}."
        )

    for name, values, encoder in (
        ("category_level_1", y_level_1, encoder_level_1),
        ("category_level_2", y_level_2, encoder_level_2),
    ):
        if np.any(values < -1) or np.any(values >= len(encoder.classes_)):
            raise ValueError(
                f"Invalid encoded IDs in {name}; -1 is the only allowed "
                "missing-label value."
            )

    metadata_path = hierarchy_dir / "metadata.json"
    with metadata_path.open("r", encoding="utf-8") as file:
        hierarchy_metadata = json.load(file)

    expected_features = int(hierarchy_metadata.get("n_features", -1))
    if expected_features != X_tfidf.shape[1]:
        raise ValueError(
            "TF-IDF dimension mismatch: hierarchical specialists expect "
            f"{expected_features} features, test matrix has {X_tfidf.shape[1]}."
        )

    encoder_level_1_names = [str(value) for value in encoder_level_1.classes_]
    encoder_level_2_names = [str(value) for value in encoder_level_2.classes_]

    metadata_level_1 = hierarchy_metadata.get("level_1", {}).get("classes", [])
    if metadata_level_1 and metadata_level_1 != encoder_level_1_names:
        raise ValueError(
            "The category_level_1 encoder differs from the encoder used to "
            "train the hierarchical Logistic Regression model."
        )

    for branch in hierarchy_metadata.get("level_2", {}).get("branches", {}).values():
        for child in branch.get("child_classes", []):
            child_id = int(child["id"])
            child_name = str(child["name"])
            if child_id < 0 or child_id >= len(encoder_level_2_names):
                raise ValueError(f"Invalid category_level_2 ID {child_id} in metadata.")
            if encoder_level_2_names[child_id] != child_name:
                raise ValueError(
                    "The category_level_2 encoder differs from the hierarchy "
                    f"metadata for ID {child_id}: {child_name!r} vs "
                    f"{encoder_level_2_names[child_id]!r}."
                )

    print(
        f"[LOAD] CSV={n_rows:,} rows | TF-IDF={X_tfidf.shape} | "
        f"level1 classes={len(encoder_level_1.classes_)} | "
        f"level2 classes={len(encoder_level_2.classes_)}"
    )
    print(
        f"[LOAD] labeled level1={(y_level_1 >= 0).sum():,} | "
        f"labeled level2={(y_level_2 >= 0).sum():,} | "
        f"both labels={((y_level_1 >= 0) & (y_level_2 >= 0)).sum():,}"
    )

    return (
        dataframe,
        X_tfidf,
        y_level_1,
        y_level_2,
        encoder_level_1,
        encoder_level_2,
        hierarchy_metadata,
    )


# -----------------------------------------------------------------------------
# BERT inference: predict ONLY category_level_1
# -----------------------------------------------------------------------------

@torch.inference_mode()
def predict_level1_with_bert(
    dataframe: pd.DataFrame,
    bert_model_dir: Path,
    batch_size: int,
    device: torch.device,
    use_fp16: bool,
) -> tuple[np.ndarray, np.ndarray, dict]:
    print("\n========== BERT LEVEL-1 INFERENCE ==========")

    model, tokenizer, model_config = load_bert_classifier(
        model_dir=bert_model_dir,
        device=device,
    )

    title_col = model_config.get("title_col", "title")
    text_col = model_config.get("text_col", "content")
    max_length = int(model_config.get("max_length", 512))

    for column in (title_col, text_col):
        if column not in dataframe.columns:
            raise ValueError(
                f"Column {column!r} required by BERT was not found in test CSV. "
                f"Available columns: {list(dataframe.columns)}"
            )

    titles = dataframe[title_col].fillna("").astype(str).tolist()
    contents = dataframe[text_col].fillna("").astype(str).tolist()

    predictions: list[np.ndarray] = []
    confidences: list[np.ndarray] = []
    model.eval()

    for start in range(0, len(titles), batch_size):
        end = min(start + batch_size, len(titles))
        encoded = tokenizer(
            titles[start:end],
            contents[start:end],
            padding="max_length",
            truncation="only_second",
            max_length=max_length,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        token_type_ids = encoded.get("token_type_ids")
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        else:
            token_type_ids = token_type_ids.to(device)

        amp_context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if use_fp16 and device.type == "cuda"
            else nullcontext()
        )
        with amp_context:
            logits_level_1, _ = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

        probabilities = torch.softmax(logits_level_1.float(), dim=1)
        confidence, predicted = probabilities.max(dim=1)

        predictions.append(predicted.cpu().numpy().astype(np.int64))
        confidences.append(confidence.cpu().numpy().astype(np.float64))

        if start == 0 or end == len(titles) or (start // batch_size) % 100 == 0:
            print(f"[BERT] Processed {end:,}/{len(titles):,} test articles")

    y_pred_level_1 = np.concatenate(predictions)
    p_predicted_parent = np.concatenate(confidences)

    expected_classes = int(model_config["num_classes_level1"])
    if np.any(y_pred_level_1 < 0) or np.any(y_pred_level_1 >= expected_classes):
        raise ValueError("BERT produced a category_level_1 ID outside its head range.")

    print(
        f"[BERT] Predictions completed | "
        f"mean max probability={p_predicted_parent.mean():.4f}"
    )
    return y_pred_level_1, p_predicted_parent, model_config


# -----------------------------------------------------------------------------
# Hierarchical Logistic Regression specialist routing
# -----------------------------------------------------------------------------


def resolve_branch_model_path(model_dir: Path, branch_info: dict[str, Any]) -> Path:
    branch_key = branch_info.get("branch_key")
    if branch_key:
        return model_dir / "branches" / branch_key / "classifier.joblib"

    stored_path = Path(branch_info["model_path"])
    if stored_path.is_absolute():
        return stored_path
    return ROOT_DIR / stored_path


def predict_with_specialists(
    X: sparse.csr_matrix,
    route_parent_ids: np.ndarray,
    model_dir: Path,
    metadata: dict[str, Any],
    n_level2_classes: int,
) -> dict[str, np.ndarray]:
    """Route rows by supplied parent IDs and predict each child category.

    route_parent_ids must contain predicted parent IDs for real inference.
    Ground-truth parent IDs are passed only for the explicitly labeled oracle
    diagnostic in main().
    """
    route_parent_ids = np.asarray(route_parent_ids, dtype=np.int64).ravel()
    if len(route_parent_ids) != X.shape[0]:
        raise ValueError("Parent-routing vector and TF-IDF row count differ.")

    y_pred_level_2 = np.full(X.shape[0], -1, dtype=np.int64)
    p_predicted_child = np.zeros(X.shape[0], dtype=np.float64)
    routed_status = np.full(X.shape[0], "unavailable", dtype=object)

    branches = metadata.get("level_2", {}).get("branches", {})
    if not branches:
        raise ValueError("No level-2 branches found in hierarchical metadata.")

    artifact_cache: dict[int, dict[str, Any]] = {}

    for parent_id in np.unique(route_parent_ids):
        if parent_id < 0:
            continue

        parent_key = str(int(parent_id))
        if parent_key not in branches:
            print(f"[WARN] No specialist metadata for parent ID {parent_id}; leaving -1.")
            continue

        branch_info = branches[parent_key]
        if int(parent_id) not in artifact_cache:
            artifact_path = resolve_branch_model_path(model_dir, branch_info)
            if not artifact_path.is_file():
                raise FileNotFoundError(
                    f"Specialist not found for parent {parent_id}: {artifact_path}"
                )
            artifact_cache[int(parent_id)] = joblib.load(artifact_path)

        artifact = artifact_cache[int(parent_id)]
        model_type = artifact.get("model_type")
        row_mask = route_parent_ids == parent_id
        row_indices = np.flatnonzero(row_mask)
        X_branch = X[row_mask]

        if model_type == "logistic_regression":
            specialist = artifact.get("model")
            if specialist is None:
                raise ValueError(f"Missing LogisticRegression object for parent {parent_id}.")

            child_pred = specialist.predict(X_branch).astype(np.int64)
            child_probabilities = specialist.predict_proba(X_branch)
            class_to_column = {
                int(class_id): column
                for column, class_id in enumerate(specialist.classes_)
            }
            child_confidence = np.asarray(
                [
                    child_probabilities[row, class_to_column[int(class_id)]]
                    for row, class_id in enumerate(child_pred)
                ],
                dtype=np.float64,
            )
            allowed_children = set(int(value) for value in artifact["child_class_ids"])
            invalid_children = set(int(value) for value in np.unique(child_pred)) - allowed_children
            if invalid_children:
                raise ValueError(
                    f"Specialist for parent {parent_id} predicted child IDs not "
                    f"listed in its metadata: {sorted(invalid_children)}"
                )

            y_pred_level_2[row_indices] = child_pred
            p_predicted_child[row_indices] = child_confidence
            routed_status[row_indices] = "logistic_regression"

        elif model_type == "constant":
            child_id = int(artifact["constant_class_id"])
            if child_id < 0 or child_id >= n_level2_classes:
                raise ValueError(f"Invalid constant child class ID {child_id}.")
            y_pred_level_2[row_indices] = child_id
            p_predicted_child[row_indices] = 1.0
            routed_status[row_indices] = "constant"

        elif model_type == "unavailable":
            routed_status[row_indices] = "unavailable"

        else:
            raise ValueError(
                f"Unknown specialist model_type={model_type!r} for parent {parent_id}."
            )

        print(
            f"[ROUTE] parent={branch_info.get('parent_name', parent_key)} | "
            f"rows={len(row_indices):,} | specialist={model_type}"
        )

    return {
        "y_pred_level_2": y_pred_level_2,
        "p_predicted_child": p_predicted_child,
        "routed_status": routed_status,
    }


def predict_level1_with_logreg(
    X: sparse.csr_matrix,
    model_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    primary_path = model_dir / "level1_classifier.joblib"
    primary_model = joblib.load(primary_path)

    predictions = primary_model.predict(X).astype(np.int64)
    probabilities = primary_model.predict_proba(X)
    class_to_column = {
        int(class_id): column
        for column, class_id in enumerate(primary_model.classes_)
    }
    confidence = np.asarray(
        [probabilities[row, class_to_column[int(class_id)]]
         for row, class_id in enumerate(predictions)],
        dtype=np.float64,
    )
    return predictions, confidence


# -----------------------------------------------------------------------------
# Metrics and reports
# -----------------------------------------------------------------------------


def calculate_metrics(
    y_true_all: np.ndarray,
    y_pred_all: np.ndarray,
    n_classes: int,
    valid_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    if valid_mask is None:
        valid_mask = y_true_all >= 0
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool) & (y_true_all >= 0)

    y_true = y_true_all[valid_mask]
    y_pred = y_pred_all[valid_mask]
    if len(y_true) == 0:
        raise ValueError("No labeled samples available for the requested metric.")

    labels = np.arange(n_classes, dtype=np.int64)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "precision_weighted": float(
            precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "n_test": int(len(y_true)),
        "n_no_prediction": int(np.sum(y_pred < 0)),
        "n_classes": int(n_classes),
    }


def save_task_report(
    reports_dir: Path,
    stem: str,
    y_true_all: np.ndarray,
    y_pred_all: np.ndarray,
    class_names: list[str],
    valid_mask: np.ndarray | None = None,
) -> None:
    if valid_mask is None:
        valid_mask = y_true_all >= 0
    else:
        valid_mask = np.asarray(valid_mask, dtype=bool) & (y_true_all >= 0)

    y_true = y_true_all[valid_mask]
    y_pred = y_pred_all[valid_mask]
    class_ids = np.arange(len(class_names), dtype=np.int64)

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

    with (reports_dir / f"{stem}.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    (reports_dir / f"{stem}.txt").write_text(report_text, encoding="utf-8")

    # Add a dedicated NO_PREDICTION column for specialists that are unavailable.
    n_classes = len(class_names)
    y_pred_cm = np.where(y_pred < 0, n_classes, y_pred)
    matrix = confusion_matrix(
        y_true,
        y_pred_cm,
        labels=np.arange(n_classes + 1),
    )
    cm_names = list(class_names) + ["NO_PREDICTION"]
    cm_frame = pd.DataFrame(matrix, index=cm_names, columns=cm_names)
    cm_frame.index.name = "true_label"
    cm_frame.columns.name = "predicted_label"
    cm_frame.to_csv(reports_dir / f"{stem}_confusion_matrix.csv")


def label_names(ids: np.ndarray, classes: np.ndarray) -> list[str | None]:
    names = [str(value) for value in classes]
    return [names[int(value)] if 0 <= int(value) < len(names) else None for value in ids]


def maybe_log_mlflow(
    args: argparse.Namespace,
    metrics: dict[str, Any],
    reports_dir: Path,
    bert_model_dir: Path,
    hierarchy_dir: Path,
) -> None:
    import dagshub
    import mlflow

    dagshub.init(repo_owner="NapoliFabian", repo_name="mlops_seai", mlflow=True)
    mlflow.set_experiment("Experiment: Hybrid BERT + Hierarchical LogReg")

    with mlflow.start_run(run_name="hybrid_bert_hierarchical_logreg"):
        mlflow.log_params(
            {
                "architecture": "BERT_level1+Hierarchical_LogReg_level2",
                "bert_model_dir": str(bert_model_dir),
                "hierarchical_model_dir": str(hierarchy_dir),
                "batch_size": int(args.batch_size),
                "fp16_inference": bool(args.fp16),
                "routing": "BERT_predicted_category_level_1",
            }
        )

        flat_metrics: dict[str, float] = {}
        for section_name, section in metrics.items():
            if not isinstance(section, dict):
                continue
            for key, value in section.items():
                if isinstance(value, (int, float)) and value is not None:
                    flat_metrics[f"{section_name}_{key}"] = float(value)
        if flat_metrics:
            mlflow.log_metrics(flat_metrics)

        mlflow.set_tags(
            {
                "model_family": "hybrid_transformer_and_hierarchical_logistic_regression",
                "dataset": "MN-DS",
                "level_1_model": "BERT",
                "level_2_model": "TF-IDF hierarchical Logistic Regression",
            }
        )
        mlflow.log_artifacts(str(reports_dir), artifact_path="evaluation_reports")
        print(f"[MLflow] Run completed: {mlflow.active_run().info.run_id}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")

    reports_dir = resolve_project_path(args.reports_dir)
    bert_model_dir = resolve_project_path(args.bert_model_dir)
    hierarchy_dir = resolve_project_path(args.hierarchical_model_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = bool(args.fp16 and device.type == "cuda")
    print(f"[DEVICE] {device} | fp16={use_fp16}")

    (
        dataframe,
        X_tfidf,
        y_true_level_1,
        y_true_level_2,
        encoder_level_1,
        encoder_level_2,
        hierarchy_metadata,
    ) = load_inputs(args)

    # Verify BERT's head dimensions and the shared category ID mappings.
    print("\n========== BERT MODEL LOADING ==========")
    y_pred_bert_level_1, p_bert_parent, bert_config = predict_level1_with_bert(
        dataframe=dataframe,
        bert_model_dir=bert_model_dir,
        batch_size=args.batch_size,
        device=device,
        use_fp16=use_fp16,
    )

    n_level1 = len(encoder_level_1.classes_)
    n_level2 = len(encoder_level_2.classes_)
    if int(bert_config["num_classes_level1"]) != n_level1:
        raise ValueError(
            "BERT category_level_1 head size does not match the label encoder: "
            f"BERT={bert_config['num_classes_level1']}, encoder={n_level1}."
        )
    if int(bert_config["num_classes_level2"]) != n_level2:
        raise ValueError(
            "BERT category_level_2 head size does not match the label encoder: "
            f"BERT={bert_config['num_classes_level2']}, encoder={n_level2}."
        )

    if len(y_pred_bert_level_1) != X_tfidf.shape[0]:
        raise ValueError("BERT predictions and TF-IDF matrix have different row counts.")

    # Baseline: original hierarchical Logistic Regression predicts the parent,
    # then routes each row to the corresponding existing specialist.
    print("\n========== ORIGINAL HIERARCHICAL LOGREG BASELINE ==========")
    y_pred_lr_level_1, p_lr_parent = predict_level1_with_logreg(
        X=X_tfidf,
        model_dir=hierarchy_dir,
    )

    if np.any(y_pred_lr_level_1 < 0) or np.any(y_pred_lr_level_1 >= n_level1):
        raise ValueError("Hierarchical LR primary model produced invalid parent IDs.")

    print("\n========== HYBRID: BERT -> LOGREG SPECIALISTS ==========")
    hybrid_children = predict_with_specialists(
        X=X_tfidf,
        route_parent_ids=y_pred_bert_level_1,
        model_dir=hierarchy_dir,
        metadata=hierarchy_metadata,
        n_level2_classes=n_level2,
    )
    y_pred_hybrid_level_2 = hybrid_children["y_pred_level_2"]
    p_hybrid_child = hybrid_children["p_predicted_child"]
    hybrid_status = hybrid_children["routed_status"]

    print("\n========== BASELINE: LOGREG -> LOGREG SPECIALISTS ==========")
    baseline_children = predict_with_specialists(
        X=X_tfidf,
        route_parent_ids=y_pred_lr_level_1,
        model_dir=hierarchy_dir,
        metadata=hierarchy_metadata,
        n_level2_classes=n_level2,
    )
    y_pred_baseline_level_2 = baseline_children["y_pred_level_2"]
    baseline_status = baseline_children["routed_status"]

    # Oracle diagnostic: route using the true parent category. This is NOT a
    # deployable prediction; it estimates specialist quality with perfect routing.
    print("\n========== ORACLE ROUTING DIAGNOSTIC (NOT DEPLOYABLE) ==========")
    oracle_children = predict_with_specialists(
        X=X_tfidf,
        route_parent_ids=y_true_level_1,
        model_dir=hierarchy_dir,
        metadata=hierarchy_metadata,
        n_level2_classes=n_level2,
    )
    y_pred_oracle_level_2 = oracle_children["y_pred_level_2"]

    valid_level1 = y_true_level_1 >= 0
    valid_level2 = y_true_level_2 >= 0
    valid_both = valid_level1 & valid_level2

    metrics: dict[str, Any] = {
        "bert_level_1": calculate_metrics(
            y_true_level_1, y_pred_bert_level_1, n_level1, valid_level1
        ),
        "hierarchical_logreg_level_1": calculate_metrics(
            y_true_level_1, y_pred_lr_level_1, n_level1, valid_level1
        ),
        "hybrid_bert_logreg_level_2": calculate_metrics(
            y_true_level_2, y_pred_hybrid_level_2, n_level2, valid_level2
        ),
        "hierarchical_logreg_level_2": calculate_metrics(
            y_true_level_2, y_pred_baseline_level_2, n_level2, valid_level2
        ),
        "oracle_logreg_level_2_diagnostic": calculate_metrics(
            y_true_level_2, y_pred_oracle_level_2, n_level2, valid_both
        ),
    }

    exact_match_bert_hybrid = float(
        np.mean(
            (y_pred_bert_level_1[valid_both] == y_true_level_1[valid_both])
            & (y_pred_hybrid_level_2[valid_both] == y_true_level_2[valid_both])
        )
    )
    exact_match_lr_hierarchical = float(
        np.mean(
            (y_pred_lr_level_1[valid_both] == y_true_level_1[valid_both])
            & (y_pred_baseline_level_2[valid_both] == y_true_level_2[valid_both])
        )
    )

    bert_correct_route = valid_both & (y_pred_bert_level_1 == y_true_level_1)
    child_accuracy_given_correct_bert_route = (
        float(
            accuracy_score(
                y_true_level_2[bert_correct_route],
                y_pred_hybrid_level_2[bert_correct_route],
            )
        )
        if bert_correct_route.any()
        else None
    )

    hybrid_coverage = float(np.mean(hybrid_status[valid_level2] != "unavailable"))
    baseline_coverage = float(np.mean(baseline_status[valid_level2] != "unavailable"))

    metrics["hierarchical_summary"] = {
        "hybrid_bert_logreg_exact_match_accuracy": exact_match_bert_hybrid,
        "baseline_logreg_exact_match_accuracy": exact_match_lr_hierarchical,
        "hybrid_level2_routing_coverage": hybrid_coverage,
        "baseline_level2_routing_coverage": baseline_coverage,
        "hybrid_level2_accuracy_given_correct_bert_parent": (
            child_accuracy_given_correct_bert_route
        ),
        "n_test_with_both_labels": int(valid_both.sum()),
        "n_test_with_valid_level1": int(valid_level1.sum()),
        "n_test_with_valid_level2": int(valid_level2.sum()),
        "routing_policy": "BERT_predicted_category_level_1_for_hybrid",
        "oracle_policy": "ground_truth_category_level_1_for_diagnostic_only",
    }

    # Reports retain all classes from the fitted encoders for comparable macro-F1.
    level1_names = [str(value) for value in encoder_level_1.classes_]
    level2_names = [str(value) for value in encoder_level_2.classes_]

    save_task_report(
        reports_dir, "bert_level1", y_true_level_1,
        y_pred_bert_level_1, level1_names, valid_level1,
    )
    save_task_report(
        reports_dir, "hierarchical_logreg_level1", y_true_level_1,
        y_pred_lr_level_1, level1_names, valid_level1,
    )
    save_task_report(
        reports_dir, "hybrid_bert_logreg_level2", y_true_level_2,
        y_pred_hybrid_level_2, level2_names, valid_level2,
    )
    save_task_report(
        reports_dir, "hierarchical_logreg_level2", y_true_level_2,
        y_pred_baseline_level_2, level2_names, valid_level2,
    )
    save_task_report(
        reports_dir, "oracle_logreg_level2_diagnostic", y_true_level_2,
        y_pred_oracle_level_2, level2_names, valid_both,
    )

    metrics_path = reports_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    predictions_frame = pd.DataFrame(
        {
            "test_row_index": np.arange(len(y_true_level_1)),
            "true_category_level_1_id": y_true_level_1,
            "pred_bert_category_level_1_id": y_pred_bert_level_1,
            "pred_logreg_category_level_1_id": y_pred_lr_level_1,
            "true_category_level_2_id": y_true_level_2,
            "pred_hybrid_category_level_2_id": y_pred_hybrid_level_2,
            "pred_hierarchical_logreg_category_level_2_id": y_pred_baseline_level_2,
            "pred_oracle_category_level_2_id": y_pred_oracle_level_2,
            "true_category_level_1": label_names(y_true_level_1, encoder_level_1.classes_),
            "pred_bert_category_level_1": label_names(y_pred_bert_level_1, encoder_level_1.classes_),
            "pred_logreg_category_level_1": label_names(y_pred_lr_level_1, encoder_level_1.classes_),
            "true_category_level_2": label_names(y_true_level_2, encoder_level_2.classes_),
            "pred_hybrid_category_level_2": label_names(y_pred_hybrid_level_2, encoder_level_2.classes_),
            "pred_hierarchical_logreg_category_level_2": label_names(y_pred_baseline_level_2, encoder_level_2.classes_),
            "p_bert_predicted_parent": p_bert_parent,
            "p_logreg_predicted_parent": p_lr_parent,
            "p_hybrid_predicted_child_given_parent": p_hybrid_child,
            "p_hybrid_joint_path": p_bert_parent * p_hybrid_child,
            "hybrid_specialist_status": hybrid_status,
            "baseline_specialist_status": baseline_status,
            "level1_correct_bert": y_pred_bert_level_1 == y_true_level_1,
            "level1_correct_logreg": y_pred_lr_level_1 == y_true_level_1,
            "level2_correct_hybrid": y_pred_hybrid_level_2 == y_true_level_2,
            "level2_correct_hierarchical_logreg": y_pred_baseline_level_2 == y_true_level_2,
            "hybrid_exact_match": (
                valid_both
                & (y_pred_bert_level_1 == y_true_level_1)
                & (y_pred_hybrid_level_2 == y_true_level_2)
            ),
        }
    )
    predictions_frame.to_csv(reports_dir / "predictions.csv", index=False)

    print("\n========== RESULTS ==========")
    for key in (
        "bert_level_1",
        "hierarchical_logreg_level_1",
        "hybrid_bert_logreg_level_2",
        "hierarchical_logreg_level_2",
        "oracle_logreg_level_2_diagnostic",
    ):
        result = metrics[key]
        print(
            f"{key:38s} | accuracy={result['accuracy']:.4f} | "
            f"macro-F1={result['f1_macro']:.4f} | "
            f"weighted-F1={result['f1_weighted']:.4f} | "
            f"n={result['n_test']:,}"
        )

    print(f"Hybrid exact match: {exact_match_bert_hybrid:.4f}")
    print(f"Original hierarchy exact match: {exact_match_lr_hierarchical:.4f}")
    print(f"Hybrid routing coverage: {hybrid_coverage:.2%}")
    print(f"Reports saved to: {reports_dir}")

    if not args.disable_mlflow:
        maybe_log_mlflow(
            args=args,
            metrics=metrics,
            reports_dir=reports_dir,
            bert_model_dir=bert_model_dir,
            hierarchy_dir=hierarchy_dir,
        )


if __name__ == "__main__":
    main()
