import argparse
import os
import pandas as pd


def split_by_category(
    df: pd.DataFrame,
    stratify_col: str = "category_level_2",
    train_ratio: float = 0.7,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into train and test sets per group in stratify_col."""
    if stratify_col not in df.columns:
        raise ValueError(
            f"Column '{stratify_col}' not found. Available columns: {list(df.columns)}"
        )
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}")

    train_parts = []
    test_parts = []

    # Sort group keys to guarantee deterministic iteration order across runs/platforms
    grouped = df.groupby(stratify_col, dropna=False, sort=True)

    for _, group_df in grouped:
        shuffled = group_df.sample(frac=1.0, random_state=random_state)
        n_rows = len(shuffled)
        n_train = int(n_rows * train_ratio)

        # Ensure non-empty train split when at least 1 row exists
        if n_rows >= 1 and n_train == 0:
            n_train = 1
        if n_rows > 1 and n_train == n_rows:
            n_train = n_rows - 1

        train_parts.append(shuffled.iloc[:n_train])
        test_parts.append(shuffled.iloc[n_train:])

    train_df = pd.concat(train_parts, axis=0).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    test_df = pd.concat(test_parts, axis=0).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return train_df, test_df


def save_split(train_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: str) -> None:
    """Save train.csv and test.csv inside output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "train.csv")
    test_path = os.path.join(output_dir, "test.csv")
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"Saved split to '{output_dir}': train={len(train_df)} rows, test={len(test_df)} rows")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Split raw and normalized MN-DS datasets into 70/30 train/test sets stratified by category_2."
    )
    parser.add_argument(
        "--raw-input",
        type=str,
        default="data/raw/MN-DS-news-classification.csv",
        help="Path to the raw (non-normalized) input CSV dataset.",
    )
    parser.add_argument(
        "--normalized-input",
        type=str,
        default="data/interim/MN-DS-news-classification-normalized.csv",
        help="Path to the normalized input CSV dataset.",
    )
    parser.add_argument(
        "--raw-output-dir",
        type=str,
        default="data/interim/split",
        help="Directory to save train.csv and test.csv for the raw dataset.",
    )
    parser.add_argument(
        "--normalized-output-dir",
        type=str,
        default="data/interim/split_normalized",
        help="Directory to save train.csv and test.csv for the normalized dataset.",
    )
    parser.add_argument(
        "--stratify-col",
        type=str,
        default="category_level_2",
        help="Column name used for stratified 70/30 splitting per category (default: category_2).",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Proportion of samples per category assigned to the training set (default: 0.7).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible shuffling and splitting (default: 42).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    for path in (args.raw_input, args.normalized_input):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Input file not found: {path}")

    df_raw = pd.read_csv(args.raw_input)
    df_norm = pd.read_csv(args.normalized_input)

    if len(df_raw) != len(df_norm):
        print(
            f"Warning: row count differs between raw ({len(df_raw)}) and normalized ({len(df_norm)})."
        )

    raw_train, raw_test = split_by_category(
        df=df_raw,
        stratify_col=args.stratify_col,
        train_ratio=args.train_ratio,
        random_state=args.seed,
    )
    norm_train, norm_test = split_by_category(
        df=df_norm,
        stratify_col=args.stratify_col,
        train_ratio=args.train_ratio,
        random_state=args.seed,
    )

    save_split(raw_train, raw_test, args.raw_output_dir)
    save_split(norm_train, norm_test, args.normalized_output_dir)


if __name__ == "__main__":
    main()