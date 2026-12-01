import json
import pickle
from pathlib import Path

import dagshub
import mlflow
import numpy as np
import matplotlib.pyplot as plt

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
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data/processed/Word2Vec"
MODEL_DIR = ROOT_DIR / "models"
ENCODER_DIR = ROOT_DIR / "models/label_encoders"
REPORT_DIR = ROOT_DIR / "reports/logistic_word2vec"

MODEL_PATH = MODEL_DIR / "logistic_word2vec_multioutput.pkl"

TARGETS = [
    "category_level_1",
    "category_level_2",
]


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(X_test, y_true_encoded, y_pred_encoded):

    all_metrics = {}
    all_reports = {}

    for i, target in enumerate(TARGETS):

        print(f"\n========== {target.upper()} ==========")

        # ----------------------------------------------------
        # Load LabelEncoder
        # ----------------------------------------------------

        encoder_path = ENCODER_DIR / f"{target}_encoder.pkl"

        if not encoder_path.exists():
            raise FileNotFoundError(
                f"LabelEncoder not found: {encoder_path}"
            )

        with encoder_path.open("rb") as file:
            encoder = pickle.load(file)

        # ----------------------------------------------------
        # Predictions for current target
        # ----------------------------------------------------

        y_true_target = y_true_encoded[:, i]
        y_pred_target = y_pred_encoded[:, i]

        # Convert encoded labels back to original categories
        y_true = encoder.inverse_transform(y_true_target)
        y_pred = encoder.inverse_transform(y_pred_target)

        class_names = encoder.classes_

        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        metrics = {
            "accuracy": float(
                accuracy_score(y_true, y_pred)
            ),

            "precision_macro": float(
                precision_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0
                )
            ),

            "recall_macro": float(
                recall_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0
                )
            ),

            "f1_macro": float(
                f1_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0
                )
            ),

            "precision_weighted": float(
                precision_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),

            "recall_weighted": float(
                recall_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),

            "f1_weighted": float(
                f1_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0
                )
            ),

            "n_test": int(len(y_true)),
            "n_classes": int(len(class_names)),
        }

        all_metrics[target] = metrics

        # ----------------------------------------------------
        # Classification report
        # ----------------------------------------------------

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

        all_reports[target] = report_dict

        report_path = REPORT_DIR / f"classification_report_{target}.txt"

        with report_path.open("w", encoding="utf-8") as file:
            file.write(report_text)

        # ----------------------------------------------------
        # Confusion matrix
        # ----------------------------------------------------

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=class_names,
        )

        fig, ax = plt.subplots(
            figsize=(
                max(10, len(class_names) * 0.7),
                max(8, len(class_names) * 0.6)
            )
        )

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

        ax.set_title(
            f"Logistic Regression - Word2Vec - {target}"
        )

        plt.tight_layout()

        cm_path = REPORT_DIR / f"confusion_matrix_{target}.png"

        plt.savefig(
            cm_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close(fig)

        np.savetxt(
            REPORT_DIR / f"confusion_matrix_{target}.csv",
            cm,
            delimiter=",",
            fmt="%d",
        )

        # ----------------------------------------------------
        # Print results
        # ----------------------------------------------------

        print("\nMetrics:")

        for metric, value in metrics.items():
            print(f"{metric}: {value}")

        print("\nClassification report:")
        print(report_text)

    return all_metrics, all_reports


# ============================================================
# MAIN
# ============================================================

def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Initialize DagsHub and MLflow
    # --------------------------------------------------------

    dagshub.init(
        repo_owner="NapoliFabian",
        repo_name="mlops_seai",
        mlflow=True
    )

    mlflow.set_experiment("Experiment: Logistic Regression")

    # --------------------------------------------------------
    # Load test features
    # --------------------------------------------------------

    print("Loading Word2Vec test features...")

    X_test_path = DATA_DIR / "X_test_word2vec.npy"

    if not X_test_path.exists():
        raise FileNotFoundError(X_test_path)

    X_test = np.load(
        X_test_path,
        allow_pickle=False,
    )

    # --------------------------------------------------------
    # Load test labels and masks
    # --------------------------------------------------------

    y_test_columns = []
    test_masks = []

    for target in TARGETS:

        y_test_path = DATA_DIR / f"y_test_{target}.npy"
        mask_path = DATA_DIR / f"test_mask_{target}.npy"

        if not y_test_path.exists():
            raise FileNotFoundError(y_test_path)

        if not mask_path.exists():
            raise FileNotFoundError(mask_path)

        y_test = np.load(y_test_path)
        test_mask = np.load(mask_path).astype(bool)

        if len(y_test) != X_test.shape[0]:
            raise ValueError(
                f"{target}: feature/label length mismatch."
            )

        if len(test_mask) != len(y_test):
            raise ValueError(
                f"{target}: label/mask length mismatch."
            )

        if not np.array_equal(test_mask, y_test != -1):
            raise ValueError(
                f"{target}: inconsistent test mask."
            )

        y_test_columns.append(y_test)
        test_masks.append(test_mask)

    # Combine both target arrays into one matrix
    y_test_matrix = np.column_stack(y_test_columns)

    # --------------------------------------------------------
    # Joint filtering
    # --------------------------------------------------------

    # Keep only samples where BOTH targets are available
    valid_mask = np.all(y_test_matrix != -1, axis=1)

    X_valid = X_test[valid_mask]
    y_true_encoded = y_test_matrix[valid_mask]

    excluded_samples = int((~valid_mask).sum())

    if len(y_true_encoded) == 0:
        raise ValueError(
            "No valid test samples remaining after joint filtering."
        )

    print(f"\nTotal test samples: {len(X_test)}")
    print(f"Valid test samples: {len(y_true_encoded)}")
    print(f"Excluded samples: {excluded_samples}")
    print(f"Number of features: {X_valid.shape[1]}")

    # --------------------------------------------------------
    # Load MultiOutput model
    # --------------------------------------------------------

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    print("\nGenerating predictions...")

    y_pred_encoded = model.predict(X_valid)

    if y_pred_encoded.shape != y_true_encoded.shape:
        raise ValueError(
            f"Prediction shape mismatch: expected "
            f"{y_true_encoded.shape}, got {y_pred_encoded.shape}"
        )

    # --------------------------------------------------------
    # Exact match accuracy
    # --------------------------------------------------------

    exact_match_accuracy = float(
        np.mean(
            np.all(
                y_true_encoded == y_pred_encoded,
                axis=1
            )
        )
    )

    print(f"\nExact Match Accuracy: {exact_match_accuracy:.4f}")

    # --------------------------------------------------------
    # Evaluate individual targets
    # --------------------------------------------------------

    all_metrics, all_reports = evaluate_model(
        X_valid,
        y_true_encoded,
        y_pred_encoded,
    )

    # --------------------------------------------------------
    # Save consolidated JSON files
    # --------------------------------------------------------

    metrics_output = {
        "targets": all_metrics,
        "exact_match_accuracy": exact_match_accuracy,
        "n_test": int(len(y_true_encoded)),
        "excluded_missing_labels": excluded_samples,
    }

    metrics_path = REPORT_DIR / "metrics.json"

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(
            metrics_output,
            file,
            ensure_ascii=False,
            indent=4,
        )

    reports_path = REPORT_DIR / "classification_report.json"

    with reports_path.open("w", encoding="utf-8") as file:
        json.dump(
            all_reports,
            file,
            ensure_ascii=False,
            indent=4,
        )

    # --------------------------------------------------------
    # MLflow logging
    # --------------------------------------------------------

    print("\nLogging evaluation to MLflow...")

    with mlflow.start_run(
        run_name="evaluation_logistic_word2vec_multioutput"
    ):

        # Parameters
        mlflow.log_params({
            "algorithm": "MultiOutputClassifier",
            "base_estimator": "LogisticRegression",
            "representation": "Word2Vec",
            "targets": ", ".join(TARGETS),
            "n_test": len(y_true_encoded),
            "excluded_missing_labels": excluded_samples,
            "n_features": X_valid.shape[1],
        })

        # Metrics
        mlflow.log_metric(
            "exact_match_accuracy",
            exact_match_accuracy
        )

        for target, metrics in all_metrics.items():

            for metric_name, value in metrics.items():

                mlflow.log_metric(
                    f"{target}_{metric_name}",
                    value
                )

        # Tags
        mlflow.set_tags({
            "model_type": "multi_output",
            "feature_extraction": "Word2Vec",
            "task": "multi_output_classification",
            "evaluation": "test",
        })

        # Log evaluation artifacts
        artifact_files = [
            metrics_path,
            reports_path,
        ]

        for target in TARGETS:

            artifact_files.extend([
                REPORT_DIR / f"classification_report_{target}.txt",
                REPORT_DIR / f"confusion_matrix_{target}.png",
                REPORT_DIR / f"confusion_matrix_{target}.csv",
            ])

        for artifact_path in artifact_files:
            mlflow.log_artifact(
                str(artifact_path),
                artifact_path="evaluation_reports"
            )

    print("\nWord2Vec evaluation completed.")
    print(f"Reports saved in: {REPORT_DIR}")
    print("Metrics and artifacts logged to MLflow.")


if __name__ == "__main__":
    main()