import argparse
import json
import os
import pickle
from typing import Any

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder


LABEL_COLUMNS = ["category_level_1", "category_level_2"]


# ============================================================
# 1. LABEL ENCODING
# ============================================================

def build_label_encoders(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_columns: list[str] = LABEL_COLUMNS,
) -> dict[str, dict[str, Any]]:
    """Fit one LabelEncoder per target using training labels only.

    Missing labels are encoded as -1. A class present in test but absent
    from train raises an error because the encoder must not learn classes
    from the test set.
    """
    encoded: dict[str, dict[str, Any]] = {}

    for col in label_columns:
        for split_name, df in (("train", train_df), ("test", test_df)):
            if col not in df.columns:
                raise ValueError(
                    f"Target column '{col}' is missing from {split_name}. "
                    f"Available columns: {list(df.columns)}"
                )

        train_series = train_df[col]
        test_series = test_df[col]

        train_mask = train_series.notna().to_numpy()
        test_mask = test_series.notna().to_numpy()

        if not train_mask.any():
            raise ValueError(
                f"No non-missing training labels found for '{col}'."
            )

        train_values = train_series.loc[train_mask].astype(str)
        test_values = test_series.loc[test_mask].astype(str)

        encoder = LabelEncoder()
        encoder.fit(train_values)

        unseen_classes = sorted(
            set(test_values.unique()) - set(encoder.classes_)
        )
        if unseen_classes:
            raise ValueError(
                f"Target '{col}' contains classes in the test set that do not "
                f"occur in the training set: {unseen_classes}. "
                "Review the train/test split; do not fit the encoder on test data."
            )

        y_train = np.full(len(train_df), -1, dtype=np.int64)
        y_test = np.full(len(test_df), -1, dtype=np.int64)

        y_train[train_mask] = encoder.transform(train_values)
        y_test[test_mask] = encoder.transform(test_values)

        encoded[col] = {
            "encoder": encoder,
            "y_train": y_train,
            "y_test": y_test,
            "classes": encoder.classes_.tolist(),
        }

        print(
            f"[LABELS] {col}: {len(encoder.classes_)} classes | "
            f"train valid={train_mask.sum()}/{len(train_df)} | "
            f"test valid={test_mask.sum()}/{len(test_df)}"
        )

    return encoded


def save_label_encoders(
    encoded_labels: dict[str, dict[str, Any]],
    output_dir: str,
) -> None:
    """Save each fitted LabelEncoder and a readable class-index mapping."""
    os.makedirs(output_dir, exist_ok=True)

    for col, data in encoded_labels.items():
        encoder_path = os.path.join(output_dir, f"{col}_encoder.pkl")
        with open(encoder_path, "wb") as f:
            pickle.dump(data["encoder"], f)

        mapping = {
            str(index): str(label)
            for index, label in enumerate(data["classes"])
        }
        mapping_path = os.path.join(output_dir, f"{col}_mapping.json")
        with open(mapping_path, "w", encoding="utf-8") as f:
            json.dump(mapping, f, ensure_ascii=False, indent=2)

        print(f"[LABELS] Saved {encoder_path}")


def save_encoded_labels(
    encoded_labels: dict[str, dict[str, Any]],
    output_dir: str,
) -> None:
    """Save encoded targets and validity masks.

    Encoded value -1 means that the original target was missing.
    """
    os.makedirs(output_dir, exist_ok=True)

    for col, data in encoded_labels.items():
        y_train = data["y_train"]
        y_test = data["y_test"]

        np.save(
            os.path.join(output_dir, f"y_train_{col}.npy"),
            y_train,
        )
        np.save(
            os.path.join(output_dir, f"y_test_{col}.npy"),
            y_test,
        )
        np.save(
            os.path.join(output_dir, f"train_mask_{col}.npy"),
            y_train != -1,
        )
        np.save(
            os.path.join(output_dir, f"test_mask_{col}.npy"),
            y_test != -1,
        )

    print(f"[LABELS] Encoded labels and masks saved in {output_dir}")


# ============================================================
# 2. TF-IDF FEATURE EXTRACTION
# ============================================================

def build_tfidf_features(
    norm_train_df: pd.DataFrame,
    norm_test_df: pd.DataFrame,
    text_col: str = "content",
    max_features: int = 5000,
) -> dict[str, Any]:
    """Fit TF-IDF on normalized training text and transform train/test text."""
    for name, df in (
        ("normalized train", norm_train_df),
        ("normalized test", norm_test_df),
    ):
        if text_col not in df.columns:
            raise ValueError(
                f"Text column '{text_col}' not found in {name}. "
                f"Available: {list(df.columns)}"
            )

    train_texts = norm_train_df[text_col].fillna("").astype(str).tolist()
    test_texts = norm_test_df[text_col].fillna("").astype(str).tolist()

    vectorizer = TfidfVectorizer(max_features=max_features)
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)

    return {
        "vectorizer": vectorizer,
        "X_train": X_train,
        "X_test": X_test,
        "feature_names": vectorizer.get_feature_names_out(),
    }


def save_tfidf_outputs(
    tfidf_data: dict[str, Any],
    output_dir: str,
    vectorizer_path: str,
) -> None:
    """Save sparse TF-IDF matrices, vocabulary and fitted vectorizer."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(vectorizer_path) or ".", exist_ok=True)

    sparse.save_npz(
        os.path.join(output_dir, "X_train_tfidf.npz"),
        tfidf_data["X_train"],
    )
    sparse.save_npz(
        os.path.join(output_dir, "X_test_tfidf.npz"),
        tfidf_data["X_test"],
    )
    np.save(
        os.path.join(output_dir, "tfidf_vocab.npy"),
        tfidf_data["feature_names"],
    )

    with open(vectorizer_path, "wb") as f:
        pickle.dump(tfidf_data["vectorizer"], f)

    print(
        f"[TF-IDF] train={tfidf_data['X_train'].shape}, "
        f"test={tfidf_data['X_test'].shape}; vectorizer={vectorizer_path}"
    )


# ============================================================
# 3. WORD2VEC FEATURE EXTRACTION
# ============================================================

def build_word2vec_features(
    norm_train_df: pd.DataFrame,
    norm_test_df: pd.DataFrame,
    text_col: str = "content",
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 2,
    epochs: int = 10,
    workers: int = 1,
    seed: int = 42,
    sg: int = 1,
) -> dict[str, Any]:
    """Train Word2Vec on normalized training text only.

    Each document is represented by the mean of its in-vocabulary word
    embeddings. Documents with no known tokens receive a zero vector.
    """
    for name, df in (
        ("normalized train", norm_train_df),
        ("normalized test", norm_test_df),
    ):
        if text_col not in df.columns:
            raise ValueError(
                f"Text column '{text_col}' not found in {name}. "
                f"Available: {list(df.columns)}"
            )

    train_texts = norm_train_df[text_col].fillna("").astype(str).tolist()
    test_texts = norm_test_df[text_col].fillna("").astype(str).tolist()

    train_sentences = [text.lower().split() for text in train_texts]
    test_sentences = [text.lower().split() for text in test_texts]

    model = Word2Vec(
        sentences=train_sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        seed=seed,
        sg=sg,
        epochs=epochs,
    )

    def document_embeddings(sentences: list[list[str]]) -> np.ndarray:
        embeddings = np.zeros(
            (len(sentences), vector_size),
            dtype=np.float32,
        )

        for row, tokens in enumerate(sentences):
            vectors = [
                model.wv[token]
                for token in tokens
                if token in model.wv
            ]
            if vectors:
                embeddings[row] = np.mean(vectors, axis=0)

        return embeddings

    return {
        "model": model,
        "X_train": document_embeddings(train_sentences),
        "X_test": document_embeddings(test_sentences),
        "vector_size": vector_size,
    }


def save_word2vec_outputs(
    word2vec_data: dict[str, Any],
    output_dir: str,
    model_path: str,
) -> None:
    """Save document vectors and the complete trained Word2Vec model."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)

    np.save(
        os.path.join(output_dir, "X_train_word2vec.npy"),
        word2vec_data["X_train"],
    )
    np.save(
        os.path.join(output_dir, "X_test_word2vec.npy"),
        word2vec_data["X_test"],
    )

    word2vec_data["model"].save(model_path)

    metadata = {
        "vector_size": word2vec_data["vector_size"],
        "train_shape": list(word2vec_data["X_train"].shape),
        "test_shape": list(word2vec_data["X_test"].shape),
        "pooling": "mean",
    }
    metadata_path = os.path.join(output_dir, "word2vec_meta.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"[WORD2VEC] train={word2vec_data['X_train'].shape}, "
        f"test={word2vec_data['X_test'].shape}; model={model_path}"
    )


# ============================================================
# 4. ARGUMENT PARSER
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract TF-IDF and Word2Vec features and encode "
            "category_level_1/category_level_2 labels. "
            "BERT tokenization is performed separately during training "
            "and evaluation."
        )
    )

    # Input datasets
    parser.add_argument(
        "--norm-train",
        default="data/interim/split_normalized/train.csv",
    )
    parser.add_argument(
        "--norm-test",
        default="data/interim/split_normalized/test.csv",
    )

    # Feature output directories
    parser.add_argument(
        "--tfidf-dir",
        default="data/processed/TF_IDF",
    )
    parser.add_argument(
        "--word2vec-dir",
        default="data/processed/Word2Vec",
    )
    parser.add_argument(
        "--labels-dir",
        default="data/processed/Labels",
    )

    # Model artifacts
    parser.add_argument(
        "--vectorizer-path",
        default="models/vectorizer.pkl",
    )
    parser.add_argument(
        "--word2vec-model",
        default="models/word2vec.model",
    )
    parser.add_argument(
        "--label-encoders-dir",
        default="models/label_encoders",
    )

    # Text and labels
    parser.add_argument("--text-col", default="content")

    # TF-IDF
    parser.add_argument("--max-features", type=int, default=5000)

    # Word2Vec
    parser.add_argument("--word2vec-vector-size", type=int, default=100)
    parser.add_argument("--word2vec-window", type=int, default=5)
    parser.add_argument("--word2vec-min-count", type=int, default=2)
    parser.add_argument("--word2vec-epochs", type=int, default=10)
    parser.add_argument("--word2vec-workers", type=int, default=1)
    parser.add_argument("--word2vec-seed", type=int, default=42)
    parser.add_argument(
        "--word2vec-sg",
        type=int,
        choices=[0, 1],
        default=1,
        help="0 = CBOW, 1 = Skip-gram.",
    )

    return parser.parse_args()


# ============================================================
# 5. MAIN
# ============================================================

def main() -> None:
    args = parse_args()

    input_paths = [args.norm_train, args.norm_test]
    for path in input_paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Required input file not found: {path}")

    print("\nLoading normalized datasets...")
    norm_train_df = pd.read_csv(args.norm_train)
    norm_test_df = pd.read_csv(args.norm_test)

    for split_name, df in (
        ("normalized train", norm_train_df),
        ("normalized test", norm_test_df),
    ):
        if args.text_col not in df.columns:
            raise ValueError(
                f"'{args.text_col}' missing from {split_name}. "
                f"Available columns: {list(df.columns)}"
            )

    print(
        f"Train samples: {len(norm_train_df)}\n"
        f"Test samples: {len(norm_test_df)}"
    )

    # --------------------------------------------------------
    # LABEL ENCODING (shared by all feature representations)
    # --------------------------------------------------------
    print("\n========== LABEL ENCODING ==========")

    encoded_labels = build_label_encoders(
        train_df=norm_train_df,
        test_df=norm_test_df,
    )

    save_label_encoders(
        encoded_labels=encoded_labels,
        output_dir=args.label_encoders_dir,
    )

    # Central location used by BERT training/evaluation as well.
    save_encoded_labels(
        encoded_labels=encoded_labels,
        output_dir=args.labels_dir,
    )

    # --------------------------------------------------------
    # TF-IDF
    # --------------------------------------------------------
    print("\n========== TF-IDF ==========")

    tfidf_data = build_tfidf_features(
        norm_train_df=norm_train_df,
        norm_test_df=norm_test_df,
        text_col=args.text_col,
        max_features=args.max_features,
    )
    save_tfidf_outputs(
        tfidf_data=tfidf_data,
        output_dir=args.tfidf_dir,
        vectorizer_path=args.vectorizer_path,
    )

    # Keep labels in the TF-IDF directory for compatibility with existing
    # training/evaluation scripts that expect them beside the feature files.
    save_encoded_labels(encoded_labels, args.tfidf_dir)

    # --------------------------------------------------------
    # WORD2VEC
    # --------------------------------------------------------
    print("\n========== WORD2VEC ==========")

    word2vec_data = build_word2vec_features(
        norm_train_df=norm_train_df,
        norm_test_df=norm_test_df,
        text_col=args.text_col,
        vector_size=args.word2vec_vector_size,
        window=args.word2vec_window,
        min_count=args.word2vec_min_count,
        epochs=args.word2vec_epochs,
        workers=args.word2vec_workers,
        seed=args.word2vec_seed,
        sg=args.word2vec_sg,
    )
    save_word2vec_outputs(
        word2vec_data=word2vec_data,
        output_dir=args.word2vec_dir,
        model_path=args.word2vec_model,
    )

    # Keep labels in the Word2Vec directory for compatibility with existing
    # training/evaluation scripts that expect them beside the feature files.
    save_encoded_labels(encoded_labels, args.word2vec_dir)

    print("\nFeature extraction completed successfully.")
    print("BERT tokenization is intentionally handled in its own pipeline.")


if __name__ == "__main__":
    main()
