import json
import pickle
import sys
from pathlib import Path

import dagshub
import mlflow
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


# ============================================================
# PROJECT PATHS AND CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR / "src"))

from models.mlp import MultiOutputMLP


DATA_DIR = ROOT_DIR / "data/processed/TF_IDF"
MODEL_DIR = ROOT_DIR / "models"
ENCODER_DIR = MODEL_DIR / "label_encoders"
REPORT_DIR = ROOT_DIR / "reports/mlp_tfidf"

MODEL_PATH = MODEL_DIR / "mlp_tfidf_independent_multioutput.pt"
BATCH_SIZE = 128

TARGETS = (
    "category_level_1",
    "category_level_2",
)


# ============================================================
# MLFLOW INITIALIZATION
# ============================================================

def initialize_mlflow():
    dagshub.init(
        repo_owner="NapoliFabian",
        repo_name="mlops_seai",
        mlflow=True,
    )

    mlflow.set_experiment("Experiment: MLP")


# ============================================================
# DEVICE AND FILE LOADING
# ============================================================

def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    return device


def load_test_features(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Test feature matrix not found: {path}")

    if path.suffix != ".npz":
        raise ValueError("Expected a sparse TF-IDF matrix in .npz format.")

    return sparse.load_npz(path).tocsr()


def load_checkpoint(model_path: Path, device: torch.device):
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    try:
        checkpoint = torch.load(
            model_path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(model_path, map_location=device)

    required_keys = {"model_state_dict", "model_config"}
    missing_keys = required_keys.difference(checkpoint.keys())

    if missing_keys:
        raise ValueError(
            f"Invalid checkpoint. Missing keys: {sorted(missing_keys)}"
        )

    stored_config = dict(checkpoint["model_config"])

    # Keep only parameters accepted by MultiOutputMLP.__init__
    allowed_keys = {
        "input_dim",
        "num_classes_level1",
        "num_classes_level2",
        "hidden_dims",
        "dropout",
    }

    missing_config = allowed_keys.difference(stored_config.keys())

    if missing_config:
        raise ValueError(
            f"Invalid model configuration. Missing keys: "
            f"{sorted(missing_config)}"
        )

    model_config = {
        key: stored_config[key]
        for key in allowed_keys
    }

    model_config["hidden_dims"] = tuple(model_config["hidden_dims"])

    model = MultiOutputMLP(**model_config)
    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    return model, checkpoint, model_config


def load_test_labels(X_test):
    y_columns = []

    for target in TARGETS:
        y_path = DATA_DIR / f"y_test_{target}.npy"
        if not y_path.exists():
            raise FileNotFoundError(y_path)

        y_target = np.load(y_path).ravel()
        if len(y_target) != X_test.shape[0]:
            raise ValueError(f"{target}: feature/label length mismatch.")

        mask_path = DATA_DIR / f"test_mask_{target}.npy"
        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        test_mask = np.load(mask_path).astype(bool).ravel()
        if len(test_mask) != len(y_target):
            raise ValueError(f"{target}: test mask length mismatch.")

        if not np.array_equal(test_mask, y_target != -1):
            raise ValueError(f"{target}: inconsistent test mask.")

        y_columns.append(y_target)

    return np.column_stack(y_columns).astype(np.int64)


def load_label_encoders():
    encoders = {}

    for target in TARGETS:
        encoder_path = ENCODER_DIR / f"{target}_encoder.pkl"
        if not encoder_path.exists():
            raise FileNotFoundError(
                f"LabelEncoder not found: {encoder_path}"
            )

        with encoder_path.open("rb") as file:
            encoders[target] = pickle.load(file)

    return encoders


# ============================================================
# BATCHED PREDICTION
# ============================================================

def predict_in_batches(model, X, batch_size: int, device: torch.device):
    """Predict both targets without densifying the complete sparse matrix."""

    predictions_level1 = []
    predictions_level2 = []

    model.eval()
    with torch.no_grad():
        for start in range(0, X.shape[0], batch_size):
            end = min(start + batch_size, X.shape[0])

            X_batch = X[start:end].toarray().astype(
                np.float32,
                copy=False,
            )
            X_batch = torch.from_numpy(X_batch).to(device)

            logits_level1, logits_level2 = model(X_batch)

            predictions_level1.append(
                torch.argmax(logits_level1, dim=1).cpu().numpy()
            )
            predictions_level2.append(
                torch.argmax(logits_level2, dim=1).cpu().numpy()
            )

    return np.column_stack(
        [
            np.concatenate(predictions_level1),
            np.concatenate(predictions_level2),
        ]
    ).astype(np.int64)


# ============================================================
# TARGET EVALUATION AND REPORT GENERATION
# ============================================================

def calculate_metrics(y_true, y_pred, n_classes: int):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y_true, y_pred, average="macro", zero_division=0
            )
        ),
        "precision_weighted": float(
            precision_score(
                y_true, y_pred, average="weighted", zero_division=0
            )
        ),
        "recall_weighted": float(
            recall_score(
                y_true, y_pred, average="weighted", zero_division=0
            )
        ),
        "f1_weighted": float(
            f1_score(
                y_true, y_pred, average="weighted", zero_division=0
            )
        ),
        "n_test": int(len(y_true)),
        "n_classes": int(n_classes),
    }


def save_target_reports(target, y_true, y_pred, encoder):
    class_names = encoder.classes_

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=class_names,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=class_names,
        target_names=class_names,
        zero_division=0,
    )

    report_txt_path = REPORT_DIR / f"classification_report_{target}.txt"
    report_json_path = REPORT_DIR / f"classification_report_{target}.json"

    report_txt_path.write_text(report_text, encoding="utf-8")
    with report_json_path.open("w", encoding="utf-8") as file:
        json.dump(report_dict, file, ensure_ascii=False, indent=4)

    cm = confusion_matrix(y_true, y_pred, labels=class_names)

    figure_size = (
        max(10, len(class_names) * 0.7),
        max(8, len(class_names) * 0.6),
    )
    fig, ax = plt.subplots(figsize=figure_size)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    )
    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        values_format="d",
        colorbar=True,
    )
    ax.set_title(f"MultiOutput MLP - TF-IDF - {target}")
    plt.tight_layout()

    cm_png_path = REPORT_DIR / f"confusion_matrix_{target}.png"
    fig.savefig(cm_png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    cm_csv_path = REPORT_DIR / f"confusion_matrix_{target}.csv"
    np.savetxt(cm_csv_path, cm, delimiter=",", fmt="%d")

    print(f"\n========== {target.upper()} ==========")
    print(report_text)

    return report_dict, [
        report_txt_path,
        report_json_path,
        cm_png_path,
        cm_csv_path,
    ]


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():
    if BATCH_SIZE < 1:
        raise ValueError("BATCH_SIZE must be positive.")

    initialize_mlflow()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()

    print("\nLoading TF-IDF test features...")
    X_test = load_test_features(DATA_DIR / "X_test_tfidf.npz")
    print(f"Test samples: {X_test.shape[0]}")
    print(f"TF-IDF features: {X_test.shape[1]}")

    print("\nLoading test labels and label encoders...")
    y_test = load_test_labels(X_test)
    encoders = load_label_encoders()

    # The joint metric requires both target labels to be available.
    valid_mask = np.all(y_test != -1, axis=1)
    X_valid = X_test[valid_mask]
    y_true_encoded = y_test[valid_mask]
    excluded_samples = int((~valid_mask).sum())

    if len(y_true_encoded) == 0:
        raise ValueError("No test samples have both target labels available.")

    print(f"Valid test samples: {len(y_true_encoded)}")
    print(f"Excluded samples: {excluded_samples}")

    # Check that all valid encoded labels are compatible with their encoders.
    for i, target in enumerate(TARGETS):
        n_classes = len(encoders[target].classes_)
        target_labels = y_true_encoded[:, i]
        if np.any(target_labels < 0) or np.any(target_labels >= n_classes):
            raise ValueError(
                f"{target}: test labels are outside the LabelEncoder range."
            )

    print("\nLoading trained MLP checkpoint...")
    model, checkpoint, model_config = load_checkpoint(MODEL_PATH, device)

    if checkpoint.get("targets") is not None:
        if tuple(checkpoint["targets"]) != TARGETS:
            raise ValueError(
                "Target order in checkpoint does not match evaluation targets."
            )

    if model_config["input_dim"] != X_test.shape[1]:
        raise ValueError(
            "Input dimension mismatch: model expects "
            f"{model_config['input_dim']} features, but test data has "
            f"{X_test.shape[1]}."
        )

    print("\nGenerating predictions...")
    y_pred_encoded = predict_in_batches(
        model=model,
        X=X_valid,
        batch_size=BATCH_SIZE,
        device=device,
    )

    if y_pred_encoded.shape != y_true_encoded.shape:
        raise ValueError(
            "Prediction/label matrix shape mismatch: "
            f"{y_pred_encoded.shape} != {y_true_encoded.shape}."
        )

    # Verify that predicted class indices can be decoded.
    all_metrics = {}
    all_reports = {}
    evaluation_artifacts = []

    for i, target in enumerate(TARGETS):
        encoder = encoders[target]
        n_classes = len(encoder.classes_)

        y_true_target = encoder.inverse_transform(y_true_encoded[:, i])
        y_pred_target_encoded = y_pred_encoded[:, i]

        if np.any(y_pred_target_encoded < 0) or np.any(
            y_pred_target_encoded >= n_classes
        ):
            raise ValueError(
                f"{target}: model predictions are outside the class range."
            )

        y_pred_target = encoder.inverse_transform(y_pred_target_encoded)

        all_metrics[target] = calculate_metrics(
            y_true_target,
            y_pred_target,
            n_classes=n_classes,
        )

        report_dict, target_artifacts = save_target_reports(
            target=target,
            y_true=y_true_target,
            y_pred=y_pred_target,
            encoder=encoder,
        )
        all_reports[target] = report_dict
        evaluation_artifacts.extend(target_artifacts)

    # Exact match: both target predictions must be correct for a sample.
    exact_match_accuracy = float(
        np.mean(np.all(y_true_encoded == y_pred_encoded, axis=1))
    )

    print("\n========== JOINT RESULTS ==========")
    print(f"Exact Match Accuracy: {exact_match_accuracy:.4f}")

    # --------------------------------------------------------
    # SAVE CONSOLIDATED REPORTS
    # --------------------------------------------------------

    metrics_path = REPORT_DIR / "metrics.json"
    metrics_payload = {
        "targets": all_metrics,
        "exact_match_accuracy": exact_match_accuracy,
        "n_test": int(len(y_true_encoded)),
        "excluded_missing_labels": excluded_samples,
        "n_features": int(X_valid.shape[1]),
    }
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics_payload, file, ensure_ascii=False, indent=4)

    reports_path = REPORT_DIR / "classification_report.json"
    with reports_path.open("w", encoding="utf-8") as file:
        json.dump(all_reports, file, ensure_ascii=False, indent=4)

    evaluation_artifacts.extend([metrics_path, reports_path])

    # --------------------------------------------------------
    # MLFLOW LOGGING
    # --------------------------------------------------------

    with mlflow.start_run(run_name="evaluation_mlp_tfidf_multioutput"):
        params = {
            "algorithm": "MultiOutputMLP",
            "representation": "TF-IDF",
            "targets": ",".join(TARGETS),
            "model_file": MODEL_PATH.name,
            "input_dim": int(model_config["input_dim"]),
            "hidden_dims": ",".join(map(str, model_config["hidden_dims"])),
            "num_classes_category_level_1": int(
                model_config["num_classes_level1"]
            ),
            "num_classes_category_level_2": int(
                model_config["num_classes_level2"]
            ),
            "dropout": float(model_config["dropout"]),
            "batch_size_inference": BATCH_SIZE,
        }

        # These fields are present for a run trained with validation;
        # they may be absent or None when training used val_size=0.
        if checkpoint.get("best_epoch") is not None:
            params["best_epoch"] = int(checkpoint["best_epoch"])
        if checkpoint.get("best_validation_loss") is not None:
            params["best_validation_loss"] = float(
                checkpoint["best_validation_loss"]
            )

        mlflow.log_params(params)
        mlflow.set_tags({
            "model_family": "Neural Network",
            "model_type": "MultiOutputMLP",
            "feature_extraction": "TF-IDF",
            "prediction_targets": ",".join(TARGETS),
            "dataset": "MN-DS",
            "evaluation_stage": "test",
        })

        mlflow_metrics = {
            "exact_match_accuracy": exact_match_accuracy,
            "n_test": float(len(y_true_encoded)),
            "excluded_missing_labels": float(excluded_samples),
            "n_features": float(X_valid.shape[1]),
        }
        for target, target_metrics in all_metrics.items():
            for metric_name, value in target_metrics.items():
                mlflow_metrics[f"{target}_{metric_name}"] = float(value)

        mlflow.log_metrics(mlflow_metrics)

        for artifact_path in evaluation_artifacts:
            mlflow.log_artifact(
                str(artifact_path),
                artifact_path="evaluation_reports",
            )

        print(
            "\nMLflow evaluation run completed: "
            f"{mlflow.active_run().info.run_id}"
        )

    print("\nMultiOutput MLP evaluation completed successfully.")
    print(f"Reports saved in: {REPORT_DIR}")


if __name__ == "__main__":
    main()
