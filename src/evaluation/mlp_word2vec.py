import json
import logging
import argparse
import sys

from pathlib import Path
import dagshub
import numpy as np
import pandas as pd
import torch

import mlflow
import mlflow.pytorch

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

import joblib


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

# Same import convention used by the training script.
sys.path.insert(0, str(ROOT_DIR / "src"))

from models.mlp import MultiOutputMLP


# ============================================================
# CONFIGURATION
# ============================================================

FEATURE_DIR = ROOT_DIR / "data" / "processed" / "Word2Vec"
LABEL_DIR = ROOT_DIR / "data" / "processed" / "Labels"

MODEL_DIR = ROOT_DIR / "models"
ENCODER_DIR = MODEL_DIR / "label_encoders"

MODEL_PATH = MODEL_DIR / "mlp_word2vec_independent_multioutput.pt"

REPORT_DIR = (
    ROOT_DIR / "reports" / "mlp_word2vec" / "evaluation"
)

TARGETS = [
    "category_level_1",
    "category_level_2",
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 64

MLFLOW_EXPERIMENT = "Experiment: MLP Word2Vec"
MLFLOW_RUN_NAME = "evaluation_mlp_word2vec_multioutput"


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# DIRECTORY SETUP
# ============================================================

def create_directories():

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for target in TARGETS:

        (REPORT_DIR / target).mkdir(
            parents=True,
            exist_ok=True,
        )


# ============================================================
# DEVICE
# ============================================================

def get_device():

    logger.info(
        f"Using device: {DEVICE}"
    )

    if torch.cuda.is_available():

        logger.info(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    return DEVICE

def initialize_mlflow():

    dagshub.init(
        repo_owner="NapoliFabian",
        repo_name="mlops_seai",
        mlflow=True,
    )

    mlflow.set_experiment(
        MLFLOW_EXPERIMENT
    )
# ============================================================
# LOAD TEST FEATURES
# ============================================================

def load_test_features(feature_path):

    logger.info(
        "Loading Word2Vec test features..."
    )

    if not feature_path.exists():
        raise FileNotFoundError(feature_path)

    X_test = np.load(
        feature_path,
        allow_pickle=False,
    )

    if X_test.ndim != 2:
        raise ValueError(
            f"Expected a 2D matrix, got {X_test.shape}"
        )

    if not np.issubdtype(X_test.dtype, np.number):
        raise TypeError(
            "Word2Vec features must be numeric."
        )

    if not np.isfinite(X_test).all():
        raise ValueError(
            "Word2Vec features contain NaN or infinite values."
        )

    X_test = X_test.astype(
        np.float32,
        copy=False,
    )

    logger.info(
        f"Test samples: {X_test.shape[0]}"
    )

    logger.info(
        f"Embedding dimension: {X_test.shape[1]}"
    )

    return X_test


# ============================================================
# LOAD TEST LABELS
# ============================================================

def load_test_labels(X_test):

    logger.info(
        "Loading test labels..."
    )

    y_columns = []

    for target in TARGETS:

        label_path = (
            LABEL_DIR / f"y_test_{target}.npy"
        )

        if not label_path.exists():
            raise FileNotFoundError(label_path)

        y = np.load(
            label_path,
            allow_pickle=False,
        ).ravel()

        y = y.astype(
            np.int64,
            copy=False,
        )

        if len(y) != len(X_test):
            raise ValueError(
                f"{target}: feature/label length mismatch."
            )

        valid_count = int(np.sum(y != -1))
        missing_count = int(np.sum(y == -1))

        logger.info(
            f"{target}: {valid_count} valid, "
            f"{missing_count} missing."
        )

        y_columns.append(y)

    return np.column_stack(y_columns)


# ============================================================
# LOAD LABEL ENCODERS
# ============================================================

def load_label_encoders():

    logger.info(
        "Loading label encoders..."
    )

    encoders = {}

    for target in TARGETS:

        encoder_path = (
            ENCODER_DIR / f"{target}_encoder.pkl"
        )

        if not encoder_path.exists():
            raise FileNotFoundError(encoder_path)

        encoders[target] = joblib.load(
            encoder_path
        )

        logger.info(
            f"{target}: "
            f"{len(encoders[target].classes_)} classes"
        )

    return encoders


# ============================================================
# LOAD MODEL
# ============================================================

def load_model(input_dim, device):

    logger.info(
        "Loading trained Word2Vec MLP..."
    )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    model_config = checkpoint["model_config"]

    if model_config["input_dim"] != input_dim:
        raise ValueError(
            f"Model expects {model_config['input_dim']} features, "
            f"but received {input_dim}."
        )

    model = MultiOutputMLP(
        input_dim=model_config["input_dim"],
        hidden_dims=tuple(model_config["hidden_dims"]),
        num_classes_level1=model_config["num_classes_level1"],
        num_classes_level2=model_config["num_classes_level2"],
        dropout=model_config["dropout"],
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    logger.info(
        "Model loaded successfully."
    )

    return model, checkpoint


# ============================================================
# PREDICTION
# ============================================================

def predict_in_batches(
    model,
    X,
    device,
    batch_size=BATCH_SIZE,
):

    logger.info(
        "Generating predictions..."
    )

    predictions_level_1 = []
    predictions_level_2 = []

    with torch.no_grad():

        for start in range(0, len(X), batch_size):

            end = min(
                start + batch_size,
                len(X),
            )

            X_batch = torch.from_numpy(
                np.asarray(
                    X[start:end],
                    dtype=np.float32,
                )
            ).to(device)

            output_level_1, output_level_2 = model(
                X_batch
            )

            pred_level_1 = torch.argmax(
                output_level_1,
                dim=1,
            )

            pred_level_2 = torch.argmax(
                output_level_2,
                dim=1,
            )

            predictions_level_1.append(
                pred_level_1.cpu().numpy()
            )

            predictions_level_2.append(
                pred_level_2.cpu().numpy()
            )

    predictions = {
        "category_level_1": np.concatenate(
            predictions_level_1
        ),
        "category_level_2": np.concatenate(
            predictions_level_2
        ),
    }

    logger.info(
        "Predictions completed."
    )

    return predictions


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    n_classes,
):

    metrics = {

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision_macro": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "recall_macro": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "f1_macro": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "precision_weighted": float(
            precision_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),

        "recall_weighted": float(
            recall_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),

        "f1_weighted": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),

        "n_test": int(len(y_true)),

        "n_classes": int(n_classes),
    }

    return metrics


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

def generate_classification_report(
    target,
    y_true,
    y_pred,
    encoder,
):

    logger.info(
        f"Generating classification report for {target}..."
    )

    class_names = encoder.classes_

    labels = np.arange(
        len(class_names)
    )

    # --------------------------------------------------------
    # JSON-compatible classification report
    # --------------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    # --------------------------------------------------------
    # Text report
    # --------------------------------------------------------

    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        zero_division=0,
    )

    # --------------------------------------------------------
    # CSV report: keep existing nested structure
    # --------------------------------------------------------

    report_df = pd.DataFrame(
        report
    ).transpose()

    csv_path = (
        REPORT_DIR /
        target /
        "classification_report.csv"
    )

    report_df.to_csv(
        csv_path,
        index=True,
    )

    # --------------------------------------------------------
    # Individual JSON report (same convention as other models)
    # --------------------------------------------------------

    json_path = (
        REPORT_DIR /
        f"classification_report_{target}.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4,
        )

    # --------------------------------------------------------
    # Individual TXT report
    # --------------------------------------------------------

    txt_path = (
        REPORT_DIR /
        f"classification_report_{target}.txt"
    )

    with txt_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write(report_text)

    return report


# ============================================================
# CONFUSION MATRIX
# ============================================================

def generate_confusion_matrix(
    target,
    y_true,
    y_pred,
    encoder,
):

    logger.info(
        f"Generating confusion matrix for {target}..."
    )

    class_names = encoder.classes_

    labels = np.arange(
        len(class_names)
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    # --------------------------------------------------------
    # Save numerical matrix
    # --------------------------------------------------------

    cm_df = pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names,
    )

    csv_path = (
        REPORT_DIR /
        target /
        "confusion_matrix.csv"
    )

    cm_df.to_csv(csv_path)

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(
            max(12, len(class_names) * 0.35),
            max(10, len(class_names) * 0.30),
        )
    )

    sns.heatmap(
        cm,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        annot=False,
        fmt="d",
        ax=ax,
    )

    ax.set_title(
        f"Word2Vec MLP - Confusion Matrix - {target}"
    )

    ax.set_xlabel(
        "Predicted label"
    )

    ax.set_ylabel(
        "True label"
    )

    ax.tick_params(
        axis="x",
        rotation=90,
        labelsize=7,
    )

    ax.tick_params(
        axis="y",
        rotation=0,
        labelsize=7,
    )

    fig.tight_layout()

    png_path = (
        REPORT_DIR /
        target /
        "confusion_matrix.png"
    )

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    return cm


# ============================================================
# EXACT MATCH
# ============================================================

def calculate_exact_match(
    y_true,
    y_pred,
):

    return float(
        np.mean(
            np.all(
                y_true == y_pred,
                axis=1,
            )
        )
    )


# ============================================================
# SAVE CONSOLIDATED METRICS
# ============================================================

def save_metrics(
    all_metrics,
    exact_match_accuracy,
    n_test,
    excluded_samples,
):

    metrics_path = (
        REPORT_DIR / "metrics.json"
    )

    # Same structure used by the other evaluation scripts.
    payload = {

        "targets": all_metrics,

        "exact_match_accuracy": exact_match_accuracy,

        "n_test": int(n_test),

        "excluded_missing_labels": int(excluded_samples),
    }

    with metrics_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=4,
        )

    logger.info(
        f"Metrics saved to {metrics_path}"
    )


# ============================================================
# SAVE CONSOLIDATED CLASSIFICATION REPORTS
# ============================================================

def save_classification_reports(all_reports):

    report_path = (
        REPORT_DIR / "classification_report.json"
    )

    # Same structure used by the other evaluation scripts.
    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            all_reports,
            file,
            ensure_ascii=False,
            indent=4,
        )

    logger.info(
        f"Classification reports saved to {report_path}"
    )


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(
    X_test,
    y_test,
    predictions,
    encoders,
):

    logger.info(
        "Starting multi-output evaluation..."
    )

    # --------------------------------------------------------
    # FILTER VALID SAMPLES
    # --------------------------------------------------------

    valid_mask = np.all(
        y_test != -1,
        axis=1,
    )

    y_true_encoded = y_test[valid_mask]

    y_pred_encoded = np.column_stack([
        predictions["category_level_1"],
        predictions["category_level_2"],
    ])[valid_mask]

    excluded_samples = int(
        len(y_test) - len(y_true_encoded)
    )

    n_test = len(y_true_encoded)

    if n_test == 0:
        raise ValueError(
            "No samples with both valid test labels."
        )

    logger.info(
        f"Total test samples: {len(y_test)}"
    )

    logger.info(
        f"Valid test samples: {n_test}"
    )

    logger.info(
        f"Excluded test samples: {excluded_samples}"
    )

    if y_pred_encoded.shape != y_true_encoded.shape:
        raise ValueError(
            "Prediction/label matrix shape mismatch."
        )

    # --------------------------------------------------------
    # EVALUATE EACH TARGET
    # --------------------------------------------------------

    all_metrics = {}
    all_reports = {}

    for i, target in enumerate(TARGETS):

        logger.info(
            f"Evaluating {target}..."
        )

        encoder = encoders[target]

        y_true = y_true_encoded[:, i]
        y_pred = y_pred_encoded[:, i]

        n_classes = len(
            encoder.classes_
        )

        # Metrics
        metrics = calculate_metrics(
            y_true,
            y_pred,
            n_classes=n_classes,
        )

        all_metrics[target] = metrics

        # Classification report
        report = generate_classification_report(
            target,
            y_true,
            y_pred,
            encoder,
        )

        all_reports[target] = report

        # Confusion matrix
        generate_confusion_matrix(
            target,
            y_true,
            y_pred,
            encoder,
        )

        logger.info(
            f"{target} metrics:"
        )

        for metric_name, value in metrics.items():

            logger.info(
                f"{metric_name}: {value:.4f}"
            )

    # --------------------------------------------------------
    # JOINT METRIC
    # --------------------------------------------------------

    exact_match_accuracy = calculate_exact_match(
        y_true_encoded,
        y_pred_encoded,
    )

    logger.info(
        f"Exact Match Accuracy: {exact_match_accuracy:.4f}"
    )

    return (
        all_metrics,
        all_reports,
        exact_match_accuracy,
        excluded_samples,
        n_test,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Evaluate Word2Vec Multi-Output MLP"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Inference batch size",
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        raise ValueError(
            "Batch size must be positive."
        )

    create_directories()

    device = get_device()

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    X_test = load_test_features(
        FEATURE_DIR / "X_test_word2vec.npy"
    )

    y_test = load_test_labels(
        X_test
    )

    encoders = load_label_encoders()

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model, checkpoint = load_model(
        input_dim=X_test.shape[1],
        device=device,
    )

    # --------------------------------------------------------
    # MLFLOW SETUP
    # --------------------------------------------------------

    initialize_mlflow()

    with mlflow.start_run(
        run_name=MLFLOW_RUN_NAME
    ):

        # ----------------------------------------------------
        # PARAMETERS
        # ----------------------------------------------------

        mlflow.log_params({

            "model": "MultiOutputMLP",

            "representation": "Word2Vec",

            "feature_extraction": "Word2Vec Skip-gram",

            "embedding_dim": X_test.shape[1],

            "batch_size": args.batch_size,

            "test_samples": len(X_test),

            "best_epoch": checkpoint["best_epoch"],

            "best_validation_loss": checkpoint[
                "best_validation_loss"
            ],
        })

        # ----------------------------------------------------
        # PREDICTIONS
        # ----------------------------------------------------

        predictions = predict_in_batches(
            model=model,
            X=X_test,
            device=device,
            batch_size=args.batch_size,
        )

        # ----------------------------------------------------
        # EVALUATION
        # ----------------------------------------------------

        (
            all_metrics,
            all_reports,
            exact_match_accuracy,
            excluded_samples,
            n_test,
        ) = evaluate_model(
            X_test=X_test,
            y_test=y_test,
            predictions=predictions,
            encoders=encoders,
        )

        # ----------------------------------------------------
        # SAVE CONSOLIDATED METRICS
        # ----------------------------------------------------

        save_metrics(
            all_metrics=all_metrics,
            exact_match_accuracy=exact_match_accuracy,
            n_test=n_test,
            excluded_samples=excluded_samples,
        )

        # ----------------------------------------------------
        # SAVE CONSOLIDATED CLASSIFICATION REPORTS
        # ----------------------------------------------------

        save_classification_reports(
            all_reports
        )

        # ----------------------------------------------------
        # MLFLOW METRICS
        # ----------------------------------------------------

        mlflow_metrics = {

            "exact_match_accuracy": exact_match_accuracy,

            "n_test": float(n_test),

            "excluded_missing_labels": float(excluded_samples),

            "test_samples": float(len(X_test)),
        }

        for target, metrics in all_metrics.items():

            for metric_name, value in metrics.items():

                mlflow_metrics[
                    f"{target}_{metric_name}"
                ] = float(value)

        mlflow.log_metrics(
            mlflow_metrics
        )

        # ----------------------------------------------------
        # MLFLOW TAGS
        # ----------------------------------------------------

        mlflow.set_tags({

            "model_family": "Neural Network",

            "model_type": "MultiOutputMLP",

            "feature_extraction": "Word2Vec",

            "prediction_targets": ",".join(TARGETS),

            "dataset": "MN-DS",

            "evaluation_stage": "test",
        })

        # ----------------------------------------------------
        # MLFLOW ARTIFACTS
        # ----------------------------------------------------

        mlflow.log_artifacts(
            str(REPORT_DIR),
            artifact_path="evaluation_reports",
        )

        logger.info(
            f"MLflow run completed: "
            f"{mlflow.active_run().info.run_id}"
        )

    logger.info(
        "Word2Vec MLP evaluation completed successfully."
    )

    logger.info(
        f"Reports saved in: {REPORT_DIR}"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()