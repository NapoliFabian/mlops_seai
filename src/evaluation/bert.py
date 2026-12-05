"""
Evaluate the fine-tuned BERT-base multi-output classifier.

Expected inputs:
    data/interim/split/test.csv

    data/processed/Tokenized/y_test_category_level_1.npy
    data/processed/Tokenized/y_test_category_level_2.npy

    models/label_encoders/category_level_1_encoder.pkl
    models/label_encoders/category_level_2_encoder.pkl

    models/bert_base_multioutput/
        encoder/
        tokenizer/
        classification_heads.pt
        model_config.json

Evaluation:
    - category_level_1
    - category_level_2

The evaluation is performed only on samples with both labels available,
so that Exact Match Accuracy is calculated on the same observations
for both targets.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path
from contextlib import nullcontext

import dagshub
import mlflow
import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from torch.utils.data import DataLoader, TensorDataset

from tqdm.auto import tqdm


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(ROOT_DIR / "src"))

from models.bert import load_bert_classifier


# ============================================================
# CONFIGURATION
# ============================================================

TARGETS = (
    "category_level_1",
    "category_level_2",
)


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
        "Experiment: BERT"
    )


# ============================================================
# DEVICE
# ============================================================

def get_device():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    if device.type == "cuda":

        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

        print(
            "GPU memory: "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

    return device


def autocast_context(device, enabled):

    if device.type == "cuda" and enabled:

        return torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        )

    return nullcontext()


# ============================================================
# DATA LOADING
# ============================================================

def load_test_dataframe(
    test_csv: Path,
    title_col: str,
    text_col: str,
):

    if not test_csv.exists():

        raise FileNotFoundError(
            f"Test CSV not found: {test_csv}"
        )

    dataframe = pd.read_csv(test_csv)

    for column in (title_col, text_col):

        if column not in dataframe.columns:

            raise ValueError(
                f"Column '{column}' not found in {test_csv}. "
                f"Available columns: {list(dataframe.columns)}"
            )

    return dataframe


def load_test_labels(
    labels_dir: Path,
    n_samples: int,
):

    y_columns = []

    for target in TARGETS:

        y_path = (
            labels_dir / f"y_test_{target}.npy"
        )

        if not y_path.exists():

            raise FileNotFoundError(
                f"Test labels not found: {y_path}"
            )

        y_target = np.load(
            y_path
        ).ravel()

        if len(y_target) != n_samples:

            raise ValueError(
                f"{target}: {len(y_target)} labels but "
                f"{n_samples} rows in test CSV."
            )

        y_columns.append(
            y_target
        )

    return np.column_stack(
        y_columns
    ).astype(np.int64)


def load_label_encoders(
    encoders_dir: Path,
):

    encoders = {}

    for target in TARGETS:

        encoder_path = (
            encoders_dir / f"{target}_encoder.pkl"
        )

        if not encoder_path.exists():

            raise FileNotFoundError(
                f"LabelEncoder not found: {encoder_path}"
            )

        with encoder_path.open(
            "rb"
        ) as file:

            encoders[target] = pickle.load(
                file
            )

    return encoders


# ============================================================
# LABEL VALIDATION
# ============================================================

def validate_test_labels(
    y_test,
    encoders,
):

    # Keep only samples where both targets are available.
    valid_mask = np.all(
        y_test != -1,
        axis=1,
    )

    y_valid = y_test[valid_mask]

    if len(y_valid) == 0:

        raise ValueError(
            "No test samples have both target labels available."
        )

    for i, target in enumerate(TARGETS):

        n_classes = len(
            encoders[target].classes_
        )

        target_labels = y_valid[:, i]

        if np.any(target_labels < 0) or np.any(
            target_labels >= n_classes
        ):

            raise ValueError(
                f"{target}: test labels are outside "
                "the LabelEncoder class range."
            )

        print(
            f"{target}: {n_classes} available classes."
        )

    return valid_mask


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize_test_data(
    titles,
    contents,
    tokenizer,
    max_length,
    tokenization_batch_size,
):
    """
    Tokenize title/content pairs.

    The title is preserved.
    Truncation is applied only to the content.
    """

    input_ids_parts = []
    attention_mask_parts = []
    token_type_parts = []

    print("\nTokenizing test articles...")

    starts = range(
        0,
        len(titles),
        tokenization_batch_size,
    )

    progress_bar = tqdm(
        starts,
        desc="Tokenization",
        unit="batch",
        dynamic_ncols=True,
    )

    for start in progress_bar:

        end = start + tokenization_batch_size

        encoded = tokenizer(
            titles[start:end],
            contents[start:end],
            padding="max_length",
            truncation="only_second",
            max_length=max_length,
            return_tensors="pt",
        )

        input_ids_parts.append(
            encoded["input_ids"]
        )

        attention_mask_parts.append(
            encoded["attention_mask"]
        )

        if "token_type_ids" in encoded:

            token_type_parts.append(
                encoded["token_type_ids"]
            )

    input_ids = torch.cat(
        input_ids_parts,
        dim=0,
    )

    attention_mask = torch.cat(
        attention_mask_parts,
        dim=0,
    )

    if token_type_parts:

        token_type_ids = torch.cat(
            token_type_parts,
            dim=0,
        )

    else:

        token_type_ids = torch.zeros_like(
            input_ids
        )

    return TensorDataset(
        input_ids,
        attention_mask,
        token_type_ids,
    )


# ============================================================
# DATALOADER
# ============================================================

def build_test_dataloader(
    token_dataset,
    batch_size,
):

    return DataLoader(
        token_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


# ============================================================
# BATCHED PREDICTION
# ============================================================

@torch.no_grad()
def predict_in_batches(
    model,
    dataloader,
    device,
    use_amp,
):
    """
    Generate predictions for both classification targets.
    """

    predictions_level1 = []
    predictions_level2 = []

    model.eval()

    progress_bar = tqdm(
        dataloader,
        desc="BERT inference",
        unit="batch",
        dynamic_ncols=True,
    )

    for batch in progress_bar:

        input_ids, attention_mask, token_type_ids = batch

        input_ids = input_ids.to(
            device,
            non_blocking=True,
        )

        attention_mask = attention_mask.to(
            device,
            non_blocking=True,
        )

        token_type_ids = token_type_ids.to(
            device,
            non_blocking=True,
        )

        with autocast_context(
            device,
            use_amp,
        ):

            logits_level1, logits_level2 = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

        pred_level1 = torch.argmax(
            logits_level1,
            dim=1,
        )

        pred_level2 = torch.argmax(
            logits_level2,
            dim=1,
        )

        predictions_level1.append(
            pred_level1.cpu().numpy()
        )

        predictions_level2.append(
            pred_level2.cpu().numpy()
        )

    y_pred = np.column_stack(
        [
            np.concatenate(predictions_level1),
            np.concatenate(predictions_level2),
        ]
    ).astype(np.int64)

    return y_pred


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred,
    n_classes,
):

    return {

        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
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

        "n_test": int(
            len(y_true)
        ),

        "n_classes": int(
            n_classes
        ),

    }


# ============================================================
# CLASSIFICATION REPORT AND CONFUSION MATRIX
# ============================================================

def save_target_reports(
    target,
    y_true,
    y_pred,
    encoder,
    report_dir,
):

    class_names = [
        str(label)
        for label in encoder.classes_
    ]

    class_ids = np.arange(
        len(class_names)
    )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=class_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    report_text = classification_report(
        y_true,
        y_pred,
        labels=class_ids,
        target_names=class_names,
        zero_division=0,
    )

    report_txt_path = (
        report_dir / f"classification_report_{target}.txt"
    )

    report_json_path = (
        report_dir / f"classification_report_{target}.json"
    )

    report_txt_path.write_text(
        report_text,
        encoding="utf-8",
    )

    with report_json_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report_dict,
            file,
            ensure_ascii=False,
            indent=4,
        )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=class_ids,
    )

    # Limit figure dimensions for the 109-class target.
    figure_size = (
        min(24, max(10, len(class_names) * 0.16)),
        min(24, max(8, len(class_names) * 0.16)),
    )

    fig, ax = plt.subplots(
        figsize=figure_size
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=90,
        values_format="d",
        colorbar=True,
        include_values=(len(class_names) <= 25),
    )

    ax.set_title(
        f"BERT-base - {target}"
    )

    ax.tick_params(
        axis="both",
        labelsize=7,
    )

    plt.tight_layout()

    cm_png_path = (
        report_dir / f"confusion_matrix_{target}.png"
    )

    fig.savefig(
        cm_png_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # Confusion matrix CSV
    # --------------------------------------------------------

    cm_csv_path = (
        report_dir / f"confusion_matrix_{target}.csv"
    )

    cm_dataframe = pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names,
    )

    cm_dataframe.index.name = "True label"

    cm_dataframe.to_csv(
        cm_csv_path,
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Print report
    # --------------------------------------------------------

    print(
        f"\n========== {target.upper()} =========="
    )

    print(report_text)

    return report_dict, [
        report_txt_path,
        report_json_path,
        cm_png_path,
        cm_csv_path,
    ]


# ============================================================
# PREDICTION REPORT
# ============================================================

def save_predictions(
    y_true_encoded,
    y_pred_encoded,
    encoders,
    original_indices,
    output_path,
):

    predictions = {
        "test_row_index": original_indices,
    }

    for i, target in enumerate(TARGETS):

        encoder = encoders[target]

        true_labels = encoder.inverse_transform(
            y_true_encoded[:, i]
        )

        pred_labels = encoder.inverse_transform(
            y_pred_encoded[:, i]
        )

        predictions[
            f"true_{target}"
        ] = true_labels

        predictions[
            f"predicted_{target}"
        ] = pred_labels

    dataframe = pd.DataFrame(
        predictions
    )

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8",
    )

    return dataframe


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    args = parse_args()

    # --------------------------------------------------------
    # Validate configuration
    # --------------------------------------------------------

    if args.batch_size < 1:
        raise ValueError(
            "batch_size must be positive."
        )

    if args.tokenization_batch_size < 1:
        raise ValueError(
            "tokenization_batch_size must be positive."
        )

    # --------------------------------------------------------
    # Initialize output directory
    # --------------------------------------------------------

    args.reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Initialize MLflow
    # --------------------------------------------------------

    initialize_mlflow()

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = get_device()

    use_amp = bool(
        args.fp16 and device.type == "cuda"
    )

    # --------------------------------------------------------
    # Load BERT model and tokenizer
    # --------------------------------------------------------

    print("\n========== MODEL LOADING ==========")

    print(
        f"Model directory: {args.model_dir}"
    )

    model, tokenizer, model_config = load_bert_classifier(
        model_dir=args.model_dir,
        device=device,
    )

    if model_config.get("targets") is not None:

        if tuple(model_config["targets"]) != TARGETS:

            raise ValueError(
                "Target order in model configuration "
                "does not match evaluation targets."
            )

    max_length = int(
        model_config.get("max_length", 512)
    )

    if max_length < 8 or max_length > 512:

        raise ValueError(
            f"Invalid max_length in model configuration: {max_length}"
        )

    title_col = (
        args.title_col
        if args.title_col is not None
        else model_config.get("title_col", "title")
    )

    text_col = (
        args.text_col
        if args.text_col is not None
        else model_config.get("text_col", "content")
    )

    num_classes_level1 = int(
        model_config["num_classes_level1"]
    )

    num_classes_level2 = int(
        model_config["num_classes_level2"]
    )

    print(
        f"Model: {model_config['model_name']}"
    )

    print(
        f"Max sequence length: {max_length}"
    )

    print(
        f"Classes Level 1: {num_classes_level1}"
    )

    print(
        f"Classes Level 2: {num_classes_level2}"
    )

    # --------------------------------------------------------
    # Load test dataset
    # --------------------------------------------------------

    print("\n========== TEST DATA LOADING ==========")

    dataframe = load_test_dataframe(
        test_csv=args.test_csv,
        title_col=title_col,
        text_col=text_col,
    )

    print(
        f"Total test samples: {len(dataframe)}"
    )

    # --------------------------------------------------------
    # Load test labels
    # --------------------------------------------------------

    y_test = load_test_labels(
        labels_dir=args.labels_dir,
        n_samples=len(dataframe),
    )

    encoders = load_label_encoders(
        args.encoders_dir
    )

    # --------------------------------------------------------
    # Check model / encoder compatibility
    # --------------------------------------------------------

    if len(encoders["category_level_1"].classes_) != num_classes_level1:

        raise ValueError(
            "Model Level 1 output dimension does not match LabelEncoder."
        )

    if len(encoders["category_level_2"].classes_) != num_classes_level2:

        raise ValueError(
            "Model Level 2 output dimension does not match LabelEncoder."
        )

    # --------------------------------------------------------
    # Remove samples with missing labels
    # --------------------------------------------------------

    valid_mask = validate_test_labels(
        y_test,
        encoders,
    )

    original_indices = np.flatnonzero(
        valid_mask
    )

    excluded_samples = int(
        (~valid_mask).sum()
    )

    y_true_encoded = y_test[
        valid_mask
    ]

    dataframe_valid = dataframe.iloc[
        original_indices
    ]

    print(
        f"\nValid test samples: {len(y_true_encoded)}"
    )

    print(
        f"Excluded samples: {excluded_samples}"
    )

    # --------------------------------------------------------
    # Extract title and content
    # --------------------------------------------------------

    titles = (
        dataframe_valid[title_col]
        .fillna("")
        .astype(str)
        .tolist()
    )

    contents = (
        dataframe_valid[text_col]
        .fillna("")
        .astype(str)
        .tolist()
    )

    # --------------------------------------------------------
    # Tokenization
    # --------------------------------------------------------

    token_dataset = tokenize_test_data(
        titles=titles,
        contents=contents,
        tokenizer=tokenizer,
        max_length=max_length,
        tokenization_batch_size=args.tokenization_batch_size,
    )

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    test_loader = build_test_dataloader(
        token_dataset=token_dataset,
        batch_size=args.batch_size,
    )

    print(
        f"\nTokenized test samples: {len(token_dataset)}"
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    print("\n========== GENERATING PREDICTIONS ==========")

    y_pred_encoded = predict_in_batches(
        model=model,
        dataloader=test_loader,
        device=device,
        use_amp=use_amp,
    )

    if y_pred_encoded.shape != y_true_encoded.shape:

        raise ValueError(
            "Prediction / label shape mismatch: "
            f"{y_pred_encoded.shape} != {y_true_encoded.shape}"
        )

    # --------------------------------------------------------
    # Evaluate targets
    # --------------------------------------------------------

    all_metrics = {}
    all_reports = {}

    evaluation_artifacts = []

    for i, target in enumerate(TARGETS):

        encoder = encoders[target]

        n_classes = len(
            encoder.classes_
        )

        y_true_target = encoder.inverse_transform(
            y_true_encoded[:, i]
        )

        y_pred_target_encoded = y_pred_encoded[:, i]

        if np.any(y_pred_target_encoded < 0) or np.any(
            y_pred_target_encoded >= n_classes
        ):

            raise ValueError(
                f"{target}: predictions are outside "
                "the LabelEncoder class range."
            )

        y_pred_target = encoder.inverse_transform(
            y_pred_target_encoded
        )

        # Metrics
        all_metrics[target] = calculate_metrics(
            y_true=y_true_target,
            y_pred=y_pred_target,
            n_classes=n_classes,
        )

        # Reports and confusion matrix
        report_dict, target_artifacts = save_target_reports(
            target=target,
            y_true=y_true_encoded[:, i],
            y_pred=y_pred_encoded[:, i],
            encoder=encoder,
            report_dir=args.reports_dir,
        )

        all_reports[target] = report_dict

        evaluation_artifacts.extend(
            target_artifacts
        )

    # --------------------------------------------------------
    # Exact Match Accuracy
    # --------------------------------------------------------

    exact_match_accuracy = float(
        np.mean(
            np.all(
                y_true_encoded == y_pred_encoded,
                axis=1,
            )
        )
    )

    print("\n========== JOINT RESULTS ==========")

    print(
        f"Exact Match Accuracy: {exact_match_accuracy:.4f}"
    )

    # --------------------------------------------------------
    # Print summary table
    # --------------------------------------------------------

    print("\n========== SUMMARY ==========")

    for target, metrics in all_metrics.items():

        print(f"\n{target}")

        print(
            f"Accuracy:       {metrics['accuracy']:.4f}"
        )

        print(
            f"Precision:      {metrics['precision_macro']:.4f}"
        )

        print(
            f"Recall:         {metrics['recall_macro']:.4f}"
        )

        print(
            f"Macro F1:       {metrics['f1_macro']:.4f}"
        )

        print(
            f"Weighted F1:    {metrics['f1_weighted']:.4f}"
        )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    predictions_path = (
        args.reports_dir / "predictions.csv"
    )

    save_predictions(
        y_true_encoded=y_true_encoded,
        y_pred_encoded=y_pred_encoded,
        encoders=encoders,
        original_indices=original_indices,
        output_path=predictions_path,
    )

    evaluation_artifacts.append(
        predictions_path
    )

    # --------------------------------------------------------
    # Save consolidated metrics
    # --------------------------------------------------------

    metrics_path = (
        args.reports_dir / "metrics.json"
    )

    metrics_payload = {

        "model": model_config["model_name"],

        "targets": all_metrics,

        "exact_match_accuracy": exact_match_accuracy,

        "n_test": int(len(y_true_encoded)),

        "excluded_missing_labels": excluded_samples,

        "max_length": max_length,

        "batch_size_inference": args.batch_size,

    }

    with metrics_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics_payload,
            file,
            ensure_ascii=False,
            indent=4,
        )

    # --------------------------------------------------------
    # Save consolidated classification reports
    # --------------------------------------------------------

    reports_path = (
        args.reports_dir / "classification_report.json"
    )

    with reports_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            all_reports,
            file,
            ensure_ascii=False,
            indent=4,
        )

    evaluation_artifacts.extend(
        [
            metrics_path,
            reports_path,
        ]
    )

    # --------------------------------------------------------
    # MLflow evaluation logging
    # --------------------------------------------------------

    print("\n========== MLFLOW LOGGING ==========")

    with mlflow.start_run(
        run_name="evaluation_bert_base_multioutput"
    ):

        # Parameters
        mlflow.log_params({

            "algorithm": "BERT-base MultiOutput",

            "model_name": model_config["model_name"],

            "targets": ",".join(TARGETS),

            "max_length": max_length,

            "title_column": title_col,

            "text_column": text_col,

            "num_classes_category_level_1": num_classes_level1,

            "num_classes_category_level_2": num_classes_level2,

            "batch_size_inference": args.batch_size,

            "fp16_inference": use_amp,

        })

        # Training metadata, if available.
        if model_config.get("best_epoch") is not None:

            mlflow.log_param(
                "best_epoch",
                model_config["best_epoch"],
            )

        if model_config.get("best_validation_loss") is not None:

            mlflow.log_param(
                "best_validation_loss",
                model_config["best_validation_loss"],
            )

        # Tags
        mlflow.set_tags({

            "model_family": "Transformer",

            "model_type": "BERT-base MultiOutput",

            "feature_extraction": (
                "BERT tokenizer (title, content pair)"
            ),

            "prediction_targets": ",".join(TARGETS),

            "dataset": "MN-DS",

            "evaluation_stage": "test",

        })

        # Global metrics
        mlflow_metrics = {

            "exact_match_accuracy": exact_match_accuracy,

            "n_test": float(len(y_true_encoded)),

            "excluded_missing_labels": float(excluded_samples),

            "max_length": float(max_length),

        }

        # Per-target metrics
        for target, target_metrics in all_metrics.items():

            for metric_name, value in target_metrics.items():

                mlflow_metrics[
                    f"{target}_{metric_name}"
                ] = float(value)

        mlflow.log_metrics(
            mlflow_metrics
        )

        # Reports only: model weights remain versioned by DVC.
        for artifact_path in evaluation_artifacts:

            mlflow.log_artifact(
                str(artifact_path),
                artifact_path="evaluation_reports",
            )

        print(
            "\nMLflow evaluation run completed: "
            f"{mlflow.active_run().info.run_id}"
        )

    # --------------------------------------------------------
    # Completed
    # --------------------------------------------------------

    print(
        "\nBERT evaluation completed successfully."
    )

    print(
        f"Reports saved in: {args.reports_dir}"
    )


# ============================================================
# ARGUMENT PARSER
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Evaluate BERT-base on MN-DS test data."
    )

    parser.add_argument(
        "--test-csv",
        type=Path,
        default=Path("data/interim/split/test.csv"),
    )

    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=Path("data/processed/Tokenized"),
    )

    parser.add_argument(
        "--encoders-dir",
        type=Path,
        default=Path("models/label_encoders"),
    )

    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("models/bert_base_multioutput"),
    )

    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports/bert_base/evaluation"),
    )

    parser.add_argument(
        "--title-col",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--text-col",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--tokenization-batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable FP16 inference when CUDA is available.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    main()