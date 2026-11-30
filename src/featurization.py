import argparse
import json
import os
import pickle
from typing import Any
from gensim.models import Word2Vec

import numpy as np
import pandas as pd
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
    """
    Fit one LabelEncoder per target using only the training labels.

    Missing labels are encoded as -1. A class present in test but absent
    from train raises an error because the encoder cannot map an unseen
    class without introducing test information into training.
    """
    encoded = {}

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
            raise ValueError(f"No non-missing training labels found for '{col}'.")

        train_values = train_series.loc[train_mask].astype(str)
        test_values = test_series.loc[test_mask].astype(str)

        encoder = LabelEncoder()
        encoder.fit(train_values)

        unseen_classes = sorted(set(test_values.unique()) - set(encoder.classes_))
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
    """
    Save both encoded targets and validity masks alongside a feature set.

    Encoded value -1 means that the original target was missing.
    """
    os.makedirs(output_dir, exist_ok=True)

    for col, data in encoded_labels.items():
        y_train = data["y_train"]
        y_test = data["y_test"]

        np.save(os.path.join(output_dir, f"y_train_{col}.npy"), y_train)
        np.save(os.path.join(output_dir, f"y_test_{col}.npy"), y_test)

        np.save(
            os.path.join(output_dir, f"train_mask_{col}.npy"),
            y_train != -1,
        )
        np.save(
            os.path.join(output_dir, f"test_mask_{col}.npy"),
            y_test != -1,
        )


# ============================================================
# 2. TF-IDF FEATURE EXTRACTION
# ============================================================

def build_tfidf_features(
    norm_train_df: pd.DataFrame,
    norm_test_df: pd.DataFrame,
    text_col: str = "content",
    max_features: int = 5000,
) -> dict:
    """Fit TF-IDF on normalized training text and transform train/test text."""
    for name, df in (("normalized train", norm_train_df),
                     ("normalized test", norm_test_df)):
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
    tfidf_data: dict,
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
# 3. TOKENIZATION (HUGGING FACE / WORD-INDEX FALLBACK)
# ============================================================

def tokenize_for_deep_models(
    raw_train_df: pd.DataFrame,
    raw_test_df: pd.DataFrame,
    text_col: str = "content",
    model_name: str = "bert-base-uncased",
    max_length: int = 256,
    vocab_size: int = 20000,
) -> dict:
    """Tokenize raw train/test text and retain the tokenizer artifact."""
    for name, df in (("raw train", raw_train_df), ("raw test", raw_test_df)):
        if text_col not in df.columns:
            raise ValueError(
                f"Text column '{text_col}' not found in {name}. "
                f"Available: {list(df.columns)}"
            )

    train_texts = raw_train_df[text_col].fillna("").astype(str).tolist()
    test_texts = raw_test_df[text_col].fillna("").astype(str).tolist()

    output = {
        "tokenizer_backend": "transformers",
        "model_name": model_name,
        "max_length": max_length,
    }

    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name)

        train_enc = tokenizer(
            train_texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )
        test_enc = tokenizer(
            test_texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="np",
        )

        output["train_input_ids"] = train_enc["input_ids"]
        output["test_input_ids"] = test_enc["input_ids"]

        if "attention_mask" in train_enc and "attention_mask" in test_enc:
            output["train_attention_mask"] = train_enc["attention_mask"]
            output["test_attention_mask"] = test_enc["attention_mask"]

        output["tokenizer"] = tokenizer

    except Exception as exc:
        # Fallback vocabulary is fitted only on training text.
        print(
            f"[TOKENIZED] AutoTokenizer '{model_name}' unavailable ({exc}). "
            f"Using word-index fallback (vocab_size={vocab_size})."
        )
        output["tokenizer_backend"] = "word_index_fallback"

        token_counts: dict[str, int] = {}
        for text in train_texts:
            for token in text.lower().split():
                token_counts[token] = token_counts.get(token, 0) + 1

        # 0 = PAD, 1 = UNK
        sorted_tokens = sorted(
            token_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )[:max(0, vocab_size - 2)]

        word_to_id = {
            token: index + 2
            for index, (token, _) in enumerate(sorted_tokens)
        }

        def encode_sequences(texts: list[str]) -> np.ndarray:
            result = np.zeros((len(texts), max_length), dtype=np.int64)
            for row, text in enumerate(texts):
                ids = [
                    word_to_id.get(token, 1)
                    for token in text.lower().split()[:max_length]
                ]
                result[row, :len(ids)] = ids
            return result

        output["train_input_ids"] = encode_sequences(train_texts)
        output["test_input_ids"] = encode_sequences(test_texts)
        output["word_to_id"] = word_to_id

    return output


def save_tokenized_outputs(
    tokenized_data: dict,
    output_dir: str,
    tokenizer_dir: str,
) -> None:
    """Save token ID arrays, masks, metadata and tokenizer files."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(tokenizer_dir, exist_ok=True)

    np.save(
        os.path.join(output_dir, "train_input_ids.npy"),
        tokenized_data["train_input_ids"],
    )
    np.save(
        os.path.join(output_dir, "test_input_ids.npy"),
        tokenized_data["test_input_ids"],
    )

    if "train_attention_mask" in tokenized_data:
        np.save(
            os.path.join(output_dir, "train_attention_mask.npy"),
            tokenized_data["train_attention_mask"],
        )
        np.save(
            os.path.join(output_dir, "test_attention_mask.npy"),
            tokenized_data["test_attention_mask"],
        )

    if "tokenizer" in tokenized_data:
        tokenized_data["tokenizer"].save_pretrained(tokenizer_dir)

    if "word_to_id" in tokenized_data:
        with open(
            os.path.join(tokenizer_dir, "vocab.json"),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                tokenized_data["word_to_id"],
                f,
                ensure_ascii=False,
                indent=2,
            )

    metadata = {
        "tokenizer_backend": tokenized_data["tokenizer_backend"],
        "model_name": tokenized_data["model_name"],
        "max_length": tokenized_data["max_length"],
        "train_shape": list(tokenized_data["train_input_ids"].shape),
        "test_shape": list(tokenized_data["test_input_ids"].shape),
    }
    with open(
        os.path.join(output_dir, "tokenizer_meta.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, indent=2)

    print(
        f"[TOKENIZED] train={tokenized_data['train_input_ids'].shape}, "
        f"test={tokenized_data['test_input_ids'].shape}, "
        f"backend={tokenized_data['tokenizer_backend']}; "
        f"tokenizer={tokenizer_dir}"
    )


# ============================================================
# 4. WORD2VEC FEATURE EXTRACTION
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
) -> dict:
    """
    Train Word2Vec on normalized training text only.

    Each document is represented by the mean of its in-vocabulary
    word embeddings. Documents with no known tokens receive a zero vector.
    """
    for name, df in (("normalized train", norm_train_df),
                     ("normalized test", norm_test_df)):
        if text_col not in df.columns:
            raise ValueError(
                f"Text column '{text_col}' not found in {name}."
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
    word2vec_data: dict,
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
    with open(
        os.path.join(output_dir, "word2vec_meta.json"),
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, indent=2)

    print(
        f"[WORD2VEC] train={word2vec_data['X_train'].shape}, "
        f"test={word2vec_data['X_test'].shape}; model={model_path}"
    )


# ============================================================
# 5. ARGUMENT PARSER
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Extract TF-IDF, Transformer tokenization and Word2Vec features, "
            "and encode category_level_1/category_level_2 labels."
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
    parser.add_argument(
        "--raw-train",
        default="data/interim/split/train.csv",
    )
    parser.add_argument(
        "--raw-test",
        default="data/interim/split/test.csv",
    )

    # Feature output directories
    parser.add_argument("--tfidf-dir", default="data/processed/TF_IDF")
    parser.add_argument("--tokenized-dir", default="data/processed/Tokenized")
    parser.add_argument("--word2vec-dir", default="data/processed/Word2Vec")

    # Model artifacts
    parser.add_argument("--vectorizer-path", default="models/vectorizer.pkl")
    parser.add_argument("--tokenizer-dir", default="models/tokenizer")
    parser.add_argument("--word2vec-model", default="models/word2vec.model")
    parser.add_argument(
        "--label-encoders-dir",
        default="models/label_encoders",
    )

    # Text and labels
    parser.add_argument("--text-col", default="content")

    # TF-IDF
    parser.add_argument("--max-features", type=int, default=5000)

    # Transformer tokenizer / fallback
    parser.add_argument("--model-name", default="bert-base-uncased")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--vocab-size", type=int, default=20000)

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
# 6. MAIN
# ============================================================

def main():
    args = parse_args()

    input_paths = [
        args.norm_train,
        args.norm_test,
        args.raw_train,
        args.raw_test,
    ]
    for path in input_paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Required input file not found: {path}")

    print("\nLoading datasets...")
    norm_train_df = pd.read_csv(args.norm_train)
    norm_test_df = pd.read_csv(args.norm_test)
    raw_train_df = pd.read_csv(args.raw_train)
    raw_test_df = pd.read_csv(args.raw_test)

    # Ensure raw and normalized splits preserve exactly the same row order.
    if len(norm_train_df) != len(raw_train_df):
        raise ValueError(
            "Normalized and raw training splits have different row counts: "
            f"{len(norm_train_df)} vs {len(raw_train_df)}."
        )
    if len(norm_test_df) != len(raw_test_df):
        raise ValueError(
            "Normalized and raw test splits have different row counts: "
            f"{len(norm_test_df)} vs {len(raw_test_df)}."
        )

    if args.text_col not in norm_train_df.columns:
        raise ValueError(f"'{args.text_col}' missing from normalized training data.")
    if args.text_col not in raw_train_df.columns:
        raise ValueError(f"'{args.text_col}' missing from raw training data.")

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
    save_encoded_labels(encoded_labels, args.tfidf_dir)

    # --------------------------------------------------------
    # TOKENIZATION
    # --------------------------------------------------------
    print("\n========== TOKENIZATION ==========")

    tokenized_data = tokenize_for_deep_models(
        raw_train_df=raw_train_df,
        raw_test_df=raw_test_df,
        text_col=args.text_col,
        model_name=args.model_name,
        max_length=args.max_length,
        vocab_size=args.vocab_size,
    )
    save_tokenized_outputs(
        tokenized_data=tokenized_data,
        output_dir=args.tokenized_dir,
        tokenizer_dir=args.tokenizer_dir,
    )
    save_encoded_labels(encoded_labels, args.tokenized_dir)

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
    save_encoded_labels(encoded_labels, args.word2vec_dir)

    print("\nAll feature extraction steps completed successfully.")


if __name__ == "__main__":
    main()
