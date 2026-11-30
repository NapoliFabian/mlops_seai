import argparse
import os
import pickle
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression


TARGETS = ("category_level_1", "category_level_2")


def train_target_model(
    X_train,
    y_train: np.ndarray,
    max_iter: int = 1000,
    c_value: float = 1.0,
    random_state: int = 42,
) -> LogisticRegression:
    """Train a LogisticRegression model on training features and labels."""
    y_train_1d = np.asarray(y_train).ravel()
    unique_classes = np.unique(y_train_1d)
    if len(unique_classes) < 2:
        raise ValueError(
            f"Need at least 2 classes to train LogisticRegression, found {len(unique_classes)}: {unique_classes}"
        )

    clf = LogisticRegression(
        C=c_value,
        max_iter=max_iter,
        random_state=random_state,
    )
    clf.fit(X_train, y_train_1d)
    return clf


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train LogisticRegression models on TF-IDF features for category_level_1 and category_level_2."
    )
    parser.add_argument(
        "--tfidf-dir",
        type=str,
        default="data/processed/TF_IDF",
        help="Directory containing TF-IDF training matrix and label arrays (default: data/processed/TF_IDF).",
    )
    parser.add_argument(
        "--x-train",
        type=str,
        default=None,
        help="Optional explicit path to X_train_tfidf.npz (overrides --tfidf-dir default).",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="models",
        help="Directory where trained LogisticRegression models will be saved (default: models).",
    )
    parser.add_argument(
        "--c-value",
        type=float,
        default=1.0,
        help="Inverse regularization strength C for LogisticRegression (default: 1.0).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=1000,
        help="Maximum number of iterations for LogisticRegression solver (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    x_train_path = args.x_train or os.path.join(args.tfidf_dir, "X_train_tfidf.npz")
    if not os.path.exists(x_train_path):
        raise FileNotFoundError(f"Training TF-IDF matrix not found: {x_train_path}")

    X_train = sparse.load_npz(x_train_path)
    os.makedirs(args.models_dir, exist_ok=True)

    for target in TARGETS:
        y_train_path = os.path.join(args.tfidf_dir, f"y_train_{target}.npy")
        if not os.path.exists(y_train_path):
            raise FileNotFoundError(f"Training labels not found for {target}: {y_train_path}")

        y_train = np.load(y_train_path, allow_pickle=True)
        model = train_target_model(
            X_train=X_train,
            y_train=y_train,
            max_iter=args.max_iter,
            c_value=args.c_value,
            random_state=args.seed,
        )

        out_path = os.path.join(args.models_dir, f"logistic_tfidf_{target}.pkl")
        with open(out_path, "wb") as f:
            pickle.dump(model, f)
        print(f"Saved TF-IDF LogisticRegression model for '{target}' to: {out_path}")


if __name__ == "__main__":
    main()