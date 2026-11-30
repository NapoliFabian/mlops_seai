import argparse
import os
import re
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def pulisci_per_tfidf(testo, rimuovi_stopwords=True):
    testo = " ".join(str(testo).split()).lower()
    testo = re.sub(r"http\S+|www\.\S+", " ", testo)  # remove URLs
    testo = re.sub(r"[^a-z0-9\s]", " ", testo)       # replace special characters with space
    tokens = testo.split()
    if rimuovi_stopwords:
        tokens = [w for w in tokens if w not in ENGLISH_STOP_WORDS]
    return " ".join(tokens).strip()


def normalize_dataframe(
    df: pd.DataFrame,
    text_column: str = "content",
    title_column: str = "title",
    rimuovi_stopwords: bool = True,
) -> pd.DataFrame:
    if text_column not in df.columns:
        raise ValueError(f"Column '{text_column}' not found. Available columns: {list(df.columns)}")
    if title_column not in df.columns:
        raise ValueError(f"Column '{title_column}' not found. Available columns: {list(df.columns)}")

    df_out = df.copy()
    combined_text = (
        df_out[title_column].fillna("").astype(str)
        + " "
        + df_out[text_column].fillna("").astype(str)
    )
    df_out[text_column] = combined_text.apply(
        lambda x: pulisci_per_tfidf(x, rimuovi_stopwords=rimuovi_stopwords)
    )
    return df_out


def parse_args():
    parser = argparse.ArgumentParser(
        description="Clean and normalize text data for the MN-DS news classification dataset."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        default="data/raw/MN-DS-news-classification.csv",
        help="Path to the raw input CSV dataset (default: data/raw/MN-DS-news-classification.csv).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="data/interim/MN-DS-news-classification-normalized.csv",
        help="Path to save the normalized output CSV dataset (default: data/interim/MN-DS-news-classification-normalized.csv).",
    )
    parser.add_argument(
        "--column",
        "-c",
        type=str,
        default="content",
        help="Name of the text column to clean (default: content).",
    )
    parser.add_argument(
        "--keep-stopwords",
        action="store_true",
        help="Keep English stop words instead of removing them.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found: {args.input}")

    df = pd.read_csv(args.input)
    df_normalized = normalize_dataframe(
        df=df,
        text_column=args.column,
        rimuovi_stopwords=not args.keep_stopwords,
    )

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    df_normalized.to_csv(args.output, index=False)
    print(f"Saved normalized dataset to: {args.output} ({len(df_normalized)} rows)")


if __name__ == "__main__":
    main()