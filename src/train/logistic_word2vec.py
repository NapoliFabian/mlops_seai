import argparse
import os
import pickle
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression


TARGETS = ("category_level_1", "category_level_2")


def load_feature_matrix(path: str):
    """Load a dense (.npy) or sparse (.npz) feature matrix."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Feature matrix not found: {path}")
    if path.endswith(".npz"):
        return sparse.load_npz(path)
    return np.load(path, allow_pickle=True)


def resolve_label_path(primary_dir: str, fallback_dir: str, filename: str) -> str | None:
    """Return path from primary_dir if present, otherwise fallback_dir if present."""
    p1 = os.path.join(primary_dir, filename)
    if os.path.exists(p1):
        return p1
    p2 = os.path.join(fallback_dir, filename)
    if os.path.exists(p2):
        return p2
    return None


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
        description="Train LogisticRegression models on Word2Vec features for category_level_1 and category_level_2."
    )
    parser.add_argument(
        "--w2v-dir",
        type=str,
        default="data/processed/Word2Vec",
        help="Directory containing Word2Vec training matrix X_train (default: data/processed/Word2Vec).",
    )
    parser.add_argument(
        "--x-train",
        type=str,
        default=None,
        help="Explicit path to X_train (.npy or .npz). Defaults to X_train.npy or X_train_w2v.npy in --w2v-dir.",
    )
    parser.add_argument(
        "--labels-dir",
        type=str,
        default="data/processed/TF_IDF",
        help="Fallback directory for y_train category label arrays if not in --w2v-dir (default: data/processed/TF_IDF).",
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

    x_train_path = args.x_train or _default_train_matrix_path(args.w2v_dir)
    X_train = load_feature_matrix(x_train_path)
    os.makedirs(args.models_dir, exist_ok=True)

    for target in TARGETS:
        y_train_path = resolve_label_path(args.w2v_dir, args.labels_dir, f"y_train_{target}.npy")
        if y_train_path is None:
            raise FileNotFoundError(
                f"Training labels not found for {target} in '{args.w2v_dir}' or '{args.labels_dir}'"
            )

        y_train = np.load(y_train_path, allow_pickle=True)
        model = train_target_model(
            X_train=X_train,
            y_train=y_train,
            max_iter=args.max_iter,
            c_value=args.c_value,
            random_state=args.seed,
        )

        out_path = os.path.join(args.models_dir, f"logistic_word2vec_{target}.pkl")
        with open(out_path, "wb") as f:
            pickle.dump(model, f)
        print(f"Saved Word2Vec LogisticRegression model for '{target}' to: {out_path}")


if __name__ == "__main__":
    main()