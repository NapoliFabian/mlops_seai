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


def load_feature_matrix(path: str):
    """Load a dense (.npy) or sparse (.npz) feature matrix."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Feature matrix not found: {path}")

    if path.endswith(".npz"):
        return sparse.load_npz(path)

    return np.load(path, allow_pickle=True)


def resolve_label_path(
    primary_dir: str,
    fallback_dir: str,
    filename: str
) -> str | None:
    """Return path from primary_dir if present, otherwise fallback_dir."""
    p1 = os.path.join(primary_dir, filename)

    if os.path.exists(p1):
        return p1

    p2 = os.path.join(fallback_dir, filename)

    if os.path.exists(p2):
        return p2

    return None


def load_training_labels(w2v_dir: str, labels_dir: str):
    """Load and combine training labels for both targets."""

    y_train_columns = []

    for target in TARGETS:
        y_train_path = resolve_label_path(
            w2v_dir,
            labels_dir,
            f"y_train_{target}.npy"
        )

        if y_train_path is None:
            raise FileNotFoundError(
                f"Training labels not found for {target} "
                f"in '{w2v_dir}' or '{labels_dir}'"
            )

        y_train = np.load(y_train_path, allow_pickle=True).ravel()
        y_train_columns.append(y_train)

    return np.column_stack(y_train_columns)


def train_multioutput_model(
    X_train,
    y_train: np.ndarray,
    max_iter: int = 1000,
    random_state: int = 42,
):
    """Train a MultiOutputClassifier with two LogisticRegression estimators."""

    if y_train.ndim != 2 or y_train.shape[1] != len(TARGETS):
        raise ValueError(
            f"Expected y_train with shape (n_samples, {len(TARGETS)}), "
            f"got {y_train.shape}"
        )

    for i, target in enumerate(TARGETS):
        unique_classes = np.unique(y_train[:, i])

        if len(unique_classes) < 2:
            raise ValueError(
                f"Need at least 2 classes for {target}, "
                f"found {len(unique_classes)}: {unique_classes}"
            )

    base_model = LogisticRegression(
        max_iter=max_iter,
        random_state=random_state,
    )

    model = MultiOutputClassifier(base_model)

    model.fit(X_train, y_train)

    return model


def _default_train_matrix_path(w2v_dir: str) -> str:
    candidates = [
        os.path.join(w2v_dir, "X_train.npy"),
        os.path.join(w2v_dir, "X_train_w2v.npy"),
        os.path.join(w2v_dir, "X_train_word2vec.npy"),
        os.path.join(w2v_dir, "X_train.npz"),
    ]

    for path in candidates:
        if os.path.exists(path):
            return path

    return candidates[0]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a MultiOutput LogisticRegression model on Word2Vec features."
    )

    parser.add_argument(
        "--w2v-dir",
        type=str,
        default="data/processed/Word2Vec",
        help="Directory containing Word2Vec features and labels.",
    )

    parser.add_argument(
        "--x-train",
        type=str,
        default=None,
        help="Explicit path to X_train (.npy or .npz).",
    )

    parser.add_argument(
        "--labels-dir",
        type=str,
        default="data/processed/TF_IDF",
        help="Fallback directory for training labels.",
    )

    parser.add_argument(
        "--models-dir",
        type=str,
        default="models",
        help="Directory where the trained model will be saved.",
    )

    parser.add_argument(
        "--max-iter",
        type=int,
        default=1000,
        help="Maximum number of iterations for LogisticRegression.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Initialize DagsHub and MLflow
    dagshub.init(
        repo_owner="NapoliFabian",
        repo_name="mlops_seai",
        mlflow=True
    )

    mlflow.set_experiment("Experiment: Logistic Regression")

    # Load features
    x_train_path = args.x_train or _default_train_matrix_path(args.w2v_dir)

    X_train = load_feature_matrix(x_train_path)

    # Load labels
    y_train = load_training_labels(
        args.w2v_dir,
        args.labels_dir
    )

    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            f"Feature-label mismatch: X_train has {X_train.shape[0]} samples, "
            f"y_train has {y_train.shape[0]} samples."
        )

    # Exclude samples with at least one missing label
    valid_mask = np.all(y_train != -1, axis=1)

    X_train = X_train[valid_mask]
    y_train = y_train[valid_mask]

    excluded_samples = int((~valid_mask).sum())

    if len(y_train) == 0:
        raise ValueError("No valid training samples remaining after filtering.")

    print(f"Training samples: {len(y_train)}")
    print(f"Excluded samples: {excluded_samples}")
    print(f"Features: {X_train.shape[1]}")
    print(f"Targets: {TARGETS}")

    # Train model and log experiment
    with mlflow.start_run(run_name="logistic_word2vec_multioutput"):

        mlflow.log_params({
            "algorithm": "MultiOutputClassifier",
            "base_estimator": "LogisticRegression",
            "representation": "Word2Vec",
            "targets": ", ".join(TARGETS),
            "max_iter": args.max_iter,
            "random_state": args.seed,
            "solver": "lbfgs",
            "penalty": "l2",
            "n_samples": len(y_train),
            "excluded_missing_labels": excluded_samples,
            "n_features": X_train.shape[1],
        })

        # Train
        model = train_multioutput_model(
            X_train=X_train,
            y_train=y_train,
            max_iter=args.max_iter,
            random_state=args.seed,
        )

        # Log class information
        for i, target in enumerate(TARGETS):
            estimator = model.estimators_[i]

            mlflow.log_param(
                f"n_classes_{target}",
                len(estimator.classes_)
            )

            mlflow.log_metric(
                f"n_iterations_{target}",
                int(np.max(estimator.n_iter_))
            )

        # Save model
        os.makedirs(args.models_dir, exist_ok=True)

        out_path = os.path.join(
            args.models_dir,
            "logistic_word2vec_multioutput.pkl"
        )

        with open(out_path, "wb") as f:
            pickle.dump(model, f)

        # Log model to MLflow
        mlflow.sklearn.log_model(
            model,
            artifact_path="model"
        )

        mlflow.log_artifact(out_path)

        mlflow.set_tags({
            "model_type": "multi_output",
            "feature_extraction": "Word2Vec",
            "task": "multi_label_classification",
        })

        print(f"Saved MultiOutput Word2Vec model to: {out_path}")


if __name__ == "__main__":
    main()