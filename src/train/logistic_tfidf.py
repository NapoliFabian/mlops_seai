import argparse
import os
import pickle

import dagshub
import mlflow
import mlflow.sklearn

import numpy as np
from scipy import sparse

from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier


TARGETS = ("category_level_1", "category_level_2")


# ============================================================
# TRAINING
# ============================================================

def train_multioutput_model(
    X_train,
    y_train: np.ndarray,
    max_iter: int = 1000,
    random_state: int = 42,
) -> MultiOutputClassifier:

    y_train = np.asarray(y_train)

    if y_train.ndim != 2 or y_train.shape[1] != 2:
        raise ValueError(
            "Expected a label matrix with exactly two columns."
        )

    # Check that both targets contain at least two classes
    for i, target in enumerate(TARGETS):

        unique_classes = np.unique(y_train[:, i])

        if len(unique_classes) < 2:
            raise ValueError(
                f"{target}: need at least 2 classes, "
                f"found {len(unique_classes)}."
            )

    # Base Logistic Regression classifier
    base_model = LogisticRegression(
        max_iter=max_iter,
        random_state=random_state,
    )

    # Multi-output classifier
    model = MultiOutputClassifier(
        estimator=base_model,
    )

    model.fit(X_train, y_train)

    return model


# ============================================================
# ARGUMENT PARSER
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Train a MultiOutput LogisticRegression model on TF-IDF features."
    )

    parser.add_argument(
        "--tfidf-dir",
        type=str,
        default="data/processed/TF_IDF",
    )

    parser.add_argument(
        "--x-train",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--models-dir",
        type=str,
        default="models",
    )

    parser.add_argument(
        "--max-iter",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    return parser.parse_args()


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
# MAIN
# ============================================================

def main():

    args = parse_args()

    # Initialize DagsHub MLflow
    initialize_mlflow()

    # --------------------------------------------------------
    # LOAD TRAINING FEATURES
    # --------------------------------------------------------

    x_train_path = (
        args.x_train
        or os.path.join(
            args.tfidf_dir,
            "X_train_tfidf.npz",
        )
    )

    if not os.path.exists(x_train_path):
        raise FileNotFoundError(
            f"Training TF-IDF matrix not found: {x_train_path}"
        )

    X_train = sparse.load_npz(x_train_path)

    os.makedirs(args.models_dir, exist_ok=True)

    print(f"Training samples: {X_train.shape[0]}")
    print(f"TF-IDF features: {X_train.shape[1]}")

    # --------------------------------------------------------
    # LOAD LABELS
    # --------------------------------------------------------

    y_train_columns = []

    for target in TARGETS:

        y_train_path = os.path.join(
            args.tfidf_dir,
            f"y_train_{target}.npy",
        )

        if not os.path.exists(y_train_path):
            raise FileNotFoundError(
                f"Training labels not found: {y_train_path}"
            )

        y_train_target = np.load(y_train_path)

        if len(y_train_target) != X_train.shape[0]:
            raise ValueError(
                f"{target}: feature/label length mismatch."
            )

        y_train_columns.append(y_train_target)

    # Combine both targets into a single matrix
    y_train = np.column_stack(y_train_columns)

    # --------------------------------------------------------
    # REMOVE SAMPLES WITH MISSING LABELS
    # --------------------------------------------------------

    # A sample is valid only if both labels are available
    valid_mask = np.all(y_train != -1, axis=1)

    X_valid = X_train[valid_mask]
    y_valid = y_train[valid_mask]

    excluded_samples = len(y_train) - len(y_valid)

    if len(y_valid) == 0:
        raise ValueError("No samples with both valid labels.")

    print(f"Valid training samples: {len(y_valid)}")
    print(f"Excluded samples: {excluded_samples}")

    # --------------------------------------------------------
    # TRAIN MODEL
    # --------------------------------------------------------

    print("\n========== MULTI-OUTPUT TRAINING ==========")

    model = train_multioutput_model(
        X_train=X_valid,
        y_train=y_valid,
        max_iter=args.max_iter,
        random_state=args.seed,
    )

    print("Training completed.")

    # --------------------------------------------------------
    # SAVE LOCAL MODEL (DVC)
    # --------------------------------------------------------

    out_path = os.path.join(
        args.models_dir,
        "logistic_tfidf_multioutput.pkl",
    )

    with open(out_path, "wb") as f:
        pickle.dump(model, f)

    print(f"Saved model: {out_path}")

    # --------------------------------------------------------
    # MLFLOW LOGGING
    # --------------------------------------------------------

    run_name = "logistic_tfidf_multioutput"

    with mlflow.start_run(run_name=run_name):

        # Parameters
        mlflow.log_params({
            "algorithm": "MultiOutputClassifier",
            "base_estimator": "LogisticRegression",
            "representation": "TF-IDF",
            "targets": ",".join(TARGETS),
            "max_iter": args.max_iter,
            "random_state": args.seed,
            "solver": model.estimators_[0].solver,
            "penalty": model.estimators_[0].penalty,
        })

        # Tags
        mlflow.set_tags({
            "model_family": "MultiOutputClassifier",
            "base_model": "LogisticRegression",
            "feature_extraction": "TF-IDF",
            "prediction_targets": "category_level_1,category_level_2",
            "dataset": "MN-DS",
        })

        # Training metrics
        mlflow.log_metrics({

            "train_samples": float(len(y_valid)),

            "excluded_missing_labels": float(
                excluded_samples
            ),

            "n_features": float(X_valid.shape[1]),

            "n_classes_category_level_1": float(
                len(model.estimators_[0].classes_)
            ),

            "n_classes_category_level_2": float(
                len(model.estimators_[1].classes_)
            ),

            "n_iterations_category_level_1": float(
                np.max(model.estimators_[0].n_iter_)
            ),

            "n_iterations_category_level_2": float(
                np.max(model.estimators_[1].n_iter_)
            ),
        })

        # Log trained model
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
        )

        print(
            f"MLflow run completed: "
            f"{mlflow.active_run().info.run_id}"
        )

    print("\nMultiOutput LogisticRegression trained successfully.")


if __name__ == "__main__":
    main()