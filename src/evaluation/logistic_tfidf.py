import json
import pickle
from pathlib import Path

import dagshub
import mlflow

import numpy as np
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
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data/processed/TF_IDF"
MODEL_DIR = ROOT_DIR / "models"
ENCODER_DIR = ROOT_DIR / "models/label_encoders"
REPORT_DIR = ROOT_DIR / "reports/logistic_tfidf"

TARGETS = [
    "category_level_1",
    "category_level_2",
]


# ============================================================
# MLFLOW INITIALIZATION
# ============================================================

def initialize_mlflow():

    dagshub.init(
        repo_owner="NapoliFabian",
        repo_name="mlops_seai",
        mlflow=True,
    )

    mlflow.set_experiment(
        "Experiment: Logistic Regression"
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(X_test):

    print("\n========== MULTI-OUTPUT EVALUATION ==========")

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model_path = MODEL_DIR / "logistic_tfidf_multioutput.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    with model_path.open("rb") as file:
        model = pickle.load(file)

    # --------------------------------------------------------
    # LOAD TEST LABELS
    # --------------------------------------------------------

    y_test_columns = []

    for target in TARGETS:

        y_test_path = DATA_DIR / f"y_test_{target}.npy"

        if not y_test_path.exists():
            raise FileNotFoundError(y_test_path)

        y_test_target = np.load(y_test_path)

        if len(y_test_target) != X_test.shape[0]:
            raise ValueError(
                f"{target}: feature/label length mismatch."
            )

        # Check individual test mask
        mask_path = DATA_DIR / f"test_mask_{target}.npy"

        test_mask = np.load(mask_path).astype(bool)

        if not np.array_equal(
            test_mask,
            y_test_target != -1
        ):
            raise ValueError(
                f"{target}: inconsistent test mask."
            )

        y_test_columns.append(y_test_target)

    # Combine both targets
    y_test = np.column_stack(y_test_columns)

    # --------------------------------------------------------
    # FILTER VALID SAMPLES
    # --------------------------------------------------------

    # A sample is valid only if both labels are available
    valid_mask = np.all(y_test != -1, axis=1)

    X_valid = X_test[valid_mask]
    y_true_encoded = y_test[valid_mask]

    excluded_samples = len(y_test) - len(y_true_encoded)

    if len(y_true_encoded) == 0:
        raise ValueError(
            "No samples with both valid test labels."
        )

    print(f"Valid test samples: {len(y_true_encoded)}")
    print(f"Excluded samples: {excluded_samples}")

    # --------------------------------------------------------
    # LOAD LABEL ENCODERS
    # --------------------------------------------------------

    encoders = {}

    for target in TARGETS:

        encoder_path = ENCODER_DIR / f"{target}_encoder.pkl"

        if not encoder_path.exists():
            raise FileNotFoundError(
                f"LabelEncoder not found: {encoder_path}"
            )

        with encoder_path.open("rb") as file:
            encoders[target] = pickle.load(file)

    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

    # One prediction call for both targets
    y_pred_encoded = model.predict(X_valid)

    if y_pred_encoded.shape != y_true_encoded.shape:
        raise ValueError(
            "Prediction/label matrix shape mismatch."
        )

    all_metrics = {}
    all_reports = {}

    # --------------------------------------------------------
    # EVALUATE EACH TARGET
    # --------------------------------------------------------

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    for i, target in enumerate(TARGETS):

        print(f"\n========== {target.upper()} ==========")

        encoder = encoders[target]

        # Extract target-specific predictions
        y_true_target_encoded = y_true_encoded[:, i]
        y_pred_target_encoded = y_pred_encoded[:, i]

        # Convert encoded labels into original categories
        y_true = encoder.inverse_transform(
            y_true_target_encoded
        )

        y_pred = encoder.inverse_transform(
            y_pred_target_encoded
        )

        class_names = encoder.classes_

        # ----------------------------------------------------
        # METRICS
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
            "n_classes": int(len(class_names)),
        }

        all_metrics[target] = metrics

        # ----------------------------------------------------
        # CLASSIFICATION REPORT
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

        # Save text report
        report_path = (
            REPORT_DIR / f"classification_report_{target}.txt"
        )

        with report_path.open("w", encoding="utf-8") as file:
            file.write(report_text)

        # Save JSON report
        report_json_path = (
            REPORT_DIR / f"classification_report_{target}.json"
        )

        with report_json_path.open("w", encoding="utf-8") as file:
            json.dump(
                report_dict,
                file,
                ensure_ascii=False,
                indent=4,
            )

        # ----------------------------------------------------
        # CONFUSION MATRIX
        # ----------------------------------------------------

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=class_names,
        )

        fig, ax = plt.subplots(
            figsize=(
                max(10, len(class_names) * 0.7),
                max(8, len(class_names) * 0.6),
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
            f"MultiOutput Logistic Regression - TF-IDF - {target}"
        )

        plt.tight_layout()

        cm_path = (
            REPORT_DIR / f"confusion_matrix_{target}.png"
        )

        plt.savefig(
            cm_path,
            dpi=200,
            bbox_inches="tight",
        )

        plt.close(fig)

        # Save numerical confusion matrix
        cm_csv_path = (
            REPORT_DIR / f"confusion_matrix_{target}.csv"
        )

        np.savetxt(
            cm_csv_path,
            cm,
            delimiter=",",
            fmt="%d",
        )

        # ----------------------------------------------------
        # PRINT RESULTS
        # ----------------------------------------------------

        print(report_text)

    # --------------------------------------------------------
    # JOINT PREDICTION METRIC
    # --------------------------------------------------------

    # Percentage of samples for which BOTH predictions are correct
    exact_match = np.all(
        y_true_encoded == y_pred_encoded,
        axis=1,
    )

    exact_match_accuracy = float(np.mean(exact_match))

    print("\n========== JOINT RESULTS ==========")
    print(
        f"Exact Match Accuracy: {exact_match_accuracy:.4f}"
    )

    return (
        all_metrics,
        all_reports,
        exact_match_accuracy,
        excluded_samples,
        len(y_true_encoded),
        X_valid.shape[1],
        model,
        model_path,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    # Initialize DagsHub MLflow
    initialize_mlflow()

    print("Loading TF-IDF test features...")

    X_test_path = DATA_DIR / "X_test_tfidf.npz"

    if not X_test_path.exists():
        raise FileNotFoundError(X_test_path)

    X_test = sparse.load_npz(X_test_path)

    # --------------------------------------------------------
    # EVALUATE MODEL
    # --------------------------------------------------------

    (
        all_metrics,
        all_reports,
        exact_match_accuracy,
        excluded_samples,
        n_test,
        n_features,
        model,
        model_path,
    ) = evaluate_model(X_test)

    # --------------------------------------------------------
    # SAVE CONSOLIDATED JSON FILES
    # --------------------------------------------------------

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    metrics_path = REPORT_DIR / "metrics.json"

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "targets": all_metrics,
                "exact_match_accuracy": exact_match_accuracy,
                "n_test": n_test,
                "excluded_missing_labels": excluded_samples,
            },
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
    # MLFLOW LOGGING
    # --------------------------------------------------------

    run_name = "evaluation_logistic_tfidf_multioutput"

    with mlflow.start_run(run_name=run_name):

        # Parameters
        mlflow.log_params({
            "algorithm": "MultiOutputClassifier",
            "base_estimator": "LogisticRegression",
            "representation": "TF-IDF",
            "targets": ",".join(TARGETS),
            "model_file": model_path.name,
            "solver": model.estimators_[0].solver,
            "penalty": model.estimators_[0].penalty,
        })

        # Tags
        mlflow.set_tags({
            "model_family": "MultiOutputClassifier",
            "base_model": "LogisticRegression",
            "feature_extraction": "TF-IDF",
            "prediction_targets": ",".join(TARGETS),
            "dataset": "MN-DS",
            "evaluation_stage": "test",
        })

        # Metrics
        mlflow_metrics = {
            "exact_match_accuracy": exact_match_accuracy,
            "n_test": float(n_test),
            "excluded_missing_labels": float(excluded_samples),
            "n_features": float(n_features),
        }

        # Add target-specific metrics
        for target, metrics in all_metrics.items():

            for metric_name, value in metrics.items():

                mlflow_metrics[
                    f"{target}_{metric_name}"
                ] = float(value)

        mlflow.log_metrics(mlflow_metrics)

        # ----------------------------------------------------
        # LOG ARTIFACTS
        # ----------------------------------------------------

        mlflow.log_artifacts(
            str(REPORT_DIR),
            artifact_path="evaluation_reports",
        )

        print(
            f"\nMLflow evaluation run completed: "
            f"{mlflow.active_run().info.run_id}"
        )

    print("\nMultiOutput TF-IDF evaluation completed.")
    print(f"Reports saved in: {REPORT_DIR}")


if __name__ == "__main__":
    main()