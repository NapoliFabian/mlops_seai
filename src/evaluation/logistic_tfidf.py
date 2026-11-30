import json
import pickle
from pathlib import Path

import joblib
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
MODEL_DIR = ROOT_DIR / "models/"
ENCODER_DIR = ROOT_DIR / "models/label_encoders"
REPORT_DIR = ROOT_DIR / "reports/logistic_tfidf"

TARGETS = [
    "category_level_1",
    "category_level_2",
]


# ============================================================
# EVALUATION
# ============================================================

def evaluate_target(X_test, target: str):

    print(f"\n========== {target.upper()} ==========")

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model_path = MODEL_DIR / f"logistic_tfidf_{target}.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = joblib.load(model_path)

    # --------------------------------------------------------
    # Load labels and mask
    # --------------------------------------------------------

    y_test = np.load(DATA_DIR / f"y_test_{target}.npy")
    test_mask = np.load(
        DATA_DIR / f"test_mask_{target}.npy"
    ).astype(bool)

    if len(y_test) != X_test.shape[0]:
        raise ValueError(f"{target}: feature/label length mismatch.")

    if not np.array_equal(test_mask, y_test != -1):
        raise ValueError(f"{target}: inconsistent test mask.")

    X = X_test[test_mask]
    y_true_encoded = y_test[test_mask]

    if len(y_true_encoded) == 0:
        raise ValueError(f"No valid test labels for {target}.")

    # --------------------------------------------------------
    # Load LabelEncoder
    # --------------------------------------------------------

    encoder_path = ENCODER_DIR / f"{target}_encoder.pkl"

    if not encoder_path.exists():
        raise FileNotFoundError(
            f"LabelEncoder not found: {encoder_path}"
        )

    with encoder_path.open("rb") as file:
        encoder = pickle.load(file)

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    y_pred_encoded = model.predict(X)

    # Convert encoded labels back to original category names.
    y_true = encoder.inverse_transform(y_true_encoded)
    y_pred = encoder.inverse_transform(y_pred_encoded)

    class_names = encoder.classes_

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),

        "precision_macro": float(
            precision_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "recall_macro": float(
            recall_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "f1_macro": float(
            f1_score(
                y_true, y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "precision_weighted": float(
            precision_score(
                y_true, y_pred,
                average="weighted",
                zero_division=0
            )
        ),

        "recall_weighted": float(
            recall_score(
                y_true, y_pred,
                average="weighted",
                zero_division=0
            )
        ),

        "f1_weighted": float(
            f1_score(
                y_true, y_pred,
                average="weighted",
                zero_division=0
            )
        ),

        "n_test": int(len(y_true)),
        "n_classes": int(len(class_names)),
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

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

    ax.set_title(f"Logistic Regression - TF-IDF - {target}")
    plt.tight_layout()

    cm_path = REPORT_DIR / f"confusion_matrix_{target}.png"
    plt.savefig(cm_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Also save the numerical confusion matrix.
    np.savetxt(
        REPORT_DIR / f"confusion_matrix_{target}.csv",
        cm,
        delimiter=",",
        fmt="%d",
    )

    # --------------------------------------------------------
    # Save reports
    # --------------------------------------------------------

    return metrics, report_dict, report_text


# ============================================================
# MAIN
# ============================================================

def main():

    print("Loading TF-IDF test features...")

    X_test_path = DATA_DIR / "X_test_tfidf.npz"

    if not X_test_path.exists():
        raise FileNotFoundError(X_test_path)

    X_test = sparse.load_npz(X_test_path)

    all_metrics = {}
    all_reports = {}

    for target in TARGETS:

        metrics, report_dict, report_text = evaluate_target(
            X_test,
            target,
        )

        all_metrics[target] = metrics
        all_reports[target] = report_dict

        # Individual text report
        report_path = REPORT_DIR / f"classification_report_{target}.txt"

        with report_path.open("w", encoding="utf-8") as file:
            file.write(report_text)

        print(f"\n{target} results:")
        print(report_text)

    # --------------------------------------------------------
    # Save consolidated JSON files
    # --------------------------------------------------------

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    with (REPORT_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(
            all_metrics,
            file,
            ensure_ascii=False,
            indent=4,
        )

    with (REPORT_DIR / "classification_report.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            all_reports,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("\nTF-IDF evaluation completed.")
    print(f"Reports saved in: {REPORT_DIR}")


if __name__ == "__main__":
    main()