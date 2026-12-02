import argparse
import copy
import json
import pickle
import sys

from pathlib import Path

import dagshub
import mlflow
import mlflow.pytorch

import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import sparse
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

# Add src to Python path to import the MLP architecture
sys.path.insert(0, str(ROOT_DIR / "src"))

from models.mlp import MultiOutputMLP


# ============================================================
# CONFIGURATION
# ============================================================

TARGETS = (
    "category_level_1",
    "category_level_2",
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int):

    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# DATA LOADING
# ============================================================

def load_feature_matrix(path: Path):

    if not path.exists():
        raise FileNotFoundError(
            f"Training TF-IDF matrix not found: {path}"
        )

    if path.suffix == ".npz":
        return sparse.load_npz(path).tocsr()

    raise ValueError(
        "Expected a sparse TF-IDF matrix in .npz format."
    )


def load_training_labels(
    tfidf_dir: Path,
    encoders_dir: Path,
    n_samples: int,
):
    """
    Load the two encoded targets and their LabelEncoders.
    """

    y_columns = []
    encoders = {}

    for target in TARGETS:

        # ----------------------------------------------------
        # Load encoded labels
        # ----------------------------------------------------

        y_path = tfidf_dir / f"y_train_{target}.npy"

        if not y_path.exists():
            raise FileNotFoundError(y_path)

        y = np.load(y_path).ravel()

        if len(y) != n_samples:
            raise ValueError(
                f"{target}: feature/label length mismatch."
            )

        y_columns.append(y)

        # ----------------------------------------------------
        # Load LabelEncoder
        # ----------------------------------------------------

        encoder_path = encoders_dir / f"{target}_encoder.pkl"

        if not encoder_path.exists():
            raise FileNotFoundError(encoder_path)

        with encoder_path.open("rb") as file:
            encoders[target] = pickle.load(file)

    y_train = np.column_stack(y_columns).astype(np.int64)

    return y_train, encoders


# ============================================================
# DEVICE
# ============================================================

def get_device():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    return device


# ============================================================
# BATCH CONVERSION
# ============================================================

def get_batch(
    X,
    y,
    indices,
    device,
):
    """
    Convert only the selected sparse rows into dense tensors.

    This avoids converting the entire TF-IDF matrix into memory.
    """

    X_batch = X[indices].toarray().astype(
        np.float32,
        copy=False,
    )

    X_batch = torch.from_numpy(X_batch).to(device)

    y_batch = torch.as_tensor(
        y[indices],
        dtype=torch.long,
        device=device,
    )

    return X_batch, y_batch


# ============================================================
# TRAINING EPOCH
# ============================================================

def train_one_epoch(
    model,
    X,
    y,
    indices,
    optimizer,
    criterion,
    batch_size,
    device,
    seed,
):
    model.train()

    rng = np.random.default_rng(seed)

    shuffled_indices = rng.permutation(indices)

    total_loss = 0.0

    for start in range(0, len(shuffled_indices), batch_size):

        batch_indices = shuffled_indices[
            start:start + batch_size
        ]

        X_batch, y_batch = get_batch(
            X,
            y,
            batch_indices,
            device,
        )

        y_level1 = y_batch[:, 0]
        y_level2 = y_batch[:, 1]

        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        logits_level1, logits_level2 = model(X_batch)

        # Two classification losses
        loss_level1 = criterion(
            logits_level1,
            y_level1,
        )

        loss_level2 = criterion(
            logits_level2,
            y_level2,
        )

        loss = loss_level1 + loss_level2

        # Backpropagation
        loss.backward()

        optimizer.step()

        total_loss += loss.item() * len(batch_indices)

    return total_loss / len(shuffled_indices)


# ============================================================
# VALIDATION
# ============================================================

def evaluate(
    model,
    X,
    y,
    indices,
    criterion,
    batch_size,
    device,
):
    model.eval()

    total_loss = 0.0

    all_true = []
    all_pred = []

    with torch.no_grad():

        for start in range(0, len(indices), batch_size):

            batch_indices = indices[
                start:start + batch_size
            ]

            X_batch, y_batch = get_batch(
                X,
                y,
                batch_indices,
                device,
            )

            y_level1 = y_batch[:, 0]
            y_level2 = y_batch[:, 1]

            logits_level1, logits_level2 = model(X_batch)

            loss_level1 = criterion(
                logits_level1,
                y_level1,
            )

            loss_level2 = criterion(
                logits_level2,
                y_level2,
            )

            loss = loss_level1 + loss_level2

            total_loss += loss.item() * len(batch_indices)

            # Predictions
            predictions_level1 = torch.argmax(
                logits_level1,
                dim=1,
            )

            predictions_level2 = torch.argmax(
                logits_level2,
                dim=1,
            )

            predictions = torch.stack(
                [
                    predictions_level1,
                    predictions_level2,
                ],
                dim=1,
            )

            all_true.append(y_batch.cpu().numpy())
            all_pred.append(predictions.cpu().numpy())

    y_true = np.concatenate(all_true, axis=0)
    y_pred = np.concatenate(all_pred, axis=0)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics = {
        "val_loss": total_loss / len(indices),

        "val_accuracy_category_level_1": accuracy_score(
            y_true[:, 0],
            y_pred[:, 0],
        ),

        "val_accuracy_category_level_2": accuracy_score(
            y_true[:, 1],
            y_pred[:, 1],
        ),

        "val_f1_macro_category_level_1": f1_score(
            y_true[:, 0],
            y_pred[:, 0],
            average="macro",
            zero_division=0,
        ),

        "val_f1_macro_category_level_2": f1_score(
            y_true[:, 1],
            y_pred[:, 1],
            average="macro",
            zero_division=0,
        ),

        "val_exact_match_accuracy": np.mean(
            np.all(y_true == y_pred, axis=1)
        ),
    }

    return metrics


# ============================================================
# TRAINING PLOT
# ============================================================

def plot_training_history(history, output_path):

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 5),
    )

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    axes[0].plot(
        epochs,
        history["train_loss"],
        label="Training Loss",
    )

    axes[0].plot(
        epochs,
        history["val_loss"],
        label="Validation Loss",
    )

    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    axes[1].plot(
        epochs,
        history["val_accuracy_category_level_1"],
        label="Category Level 1",
    )

    axes[1].plot(
        epochs,
        history["val_accuracy_category_level_2"],
        label="Category Level 2",
    )

    axes[1].plot(
        epochs,
        history["val_exact_match_accuracy"],
        label="Exact Match Accuracy",
    )

    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# ARGUMENT PARSER
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="Train a Multi-Output MLP on TF-IDF features."
    )

    parser.add_argument(
        "--tfidf-dir",
        type=Path,
        default=Path("data/processed/TF_IDF"),
    )

    parser.add_argument(
        "--encoders-dir",
        type=Path,
        default=Path("models/label_encoders"),
    )

    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
    )

    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports/mlp_tfidf"),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0001,
    )

    parser.add_argument(
        "--hidden-dims",
        nargs="+",
        type=int,
        default=[512, 256],
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.3,
    )

    parser.add_argument(
        "--val-size",
        type=float,
        default=0.15,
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
        "Experiment: MLP"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    set_seed(args.seed)

    # --------------------------------------------------------
    # Validate configuration
    # --------------------------------------------------------

    if args.epochs < 1:
        raise ValueError("epochs must be at least 1.")

    if args.batch_size < 1:
        raise ValueError("batch_size must be positive.")

    if not 0 < args.val_size < 1:
        raise ValueError("val_size must be between 0 and 1.")

    # --------------------------------------------------------
    # Initialize MLflow
    # --------------------------------------------------------

    initialize_mlflow()

    # --------------------------------------------------------
    # Create output directories
    # --------------------------------------------------------

    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.reports_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Load TF-IDF features
    # --------------------------------------------------------

    print("\nLoading TF-IDF features...")

    x_train_path = args.tfidf_dir / "X_train_tfidf.npz"

    X_train = load_feature_matrix(x_train_path)

    print(f"Total samples: {X_train.shape[0]}")
    print(f"TF-IDF features: {X_train.shape[1]}")

    # --------------------------------------------------------
    # Load labels and encoders
    # --------------------------------------------------------

    print("\nLoading labels and encoders...")

    y_train, encoders = load_training_labels(
        args.tfidf_dir,
        args.encoders_dir,
        X_train.shape[0],
    )

    # --------------------------------------------------------
    # Remove samples with missing labels
    # --------------------------------------------------------

    valid_mask = np.all(
        y_train != -1,
        axis=1,
    )

    X_valid = X_train[valid_mask]
    y_valid = y_train[valid_mask]

    excluded_samples = int((~valid_mask).sum())

    if len(y_valid) < 2:
        raise ValueError(
            "Not enough samples with both valid labels."
        )

    print(f"Valid samples: {len(y_valid)}")
    print(f"Excluded samples: {excluded_samples}")

    # --------------------------------------------------------
    # Determine number of classes
    # --------------------------------------------------------

    num_classes_level1 = len(
        encoders["category_level_1"].classes_
    )

    num_classes_level2 = len(
        encoders["category_level_2"].classes_
    )

    num_classes = [
        num_classes_level1,
        num_classes_level2,
    ]

    for i, target in enumerate(TARGETS):

        unique_classes = np.unique(y_valid[:, i])

        if len(unique_classes) < 2:
            raise ValueError(
                f"{target}: at least 2 classes are required."
            )

        if np.any(y_valid[:, i] < 0) or np.any(
            y_valid[:, i] >= num_classes[i]
        ):
            raise ValueError(
                f"{target}: encoded labels are outside the "
                f"LabelEncoder class range."
            )

        print(
            f"{target}: {num_classes[i]} classes, "
            f"{len(unique_classes)} represented in training data."
        )

    # --------------------------------------------------------
    # Train / Validation split
    # --------------------------------------------------------

    indices = np.arange(len(y_valid))

    train_indices, val_indices = train_test_split(
        indices,
        test_size=args.val_size,
        random_state=args.seed,
        shuffle=True,
    )

    print(f"\nTraining samples: {len(train_indices)}")
    print(f"Validation samples: {len(val_indices)}")

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = get_device()

    # --------------------------------------------------------
    # Initialize model
    # --------------------------------------------------------

    model = MultiOutputMLP(
        input_dim=X_valid.shape[1],
        num_classes_level1=num_classes_level1,
        num_classes_level2=num_classes_level2,
        hidden_dims=tuple(args.hidden_dims),
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    # --------------------------------------------------------
    # Training history
    # --------------------------------------------------------

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy_category_level_1": [],
        "val_accuracy_category_level_2": [],
        "val_f1_macro_category_level_1": [],
        "val_f1_macro_category_level_2": [],
        "val_exact_match_accuracy": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None

    # --------------------------------------------------------
    # MLflow run
    # --------------------------------------------------------

    with mlflow.start_run(
        run_name="mlp_tfidf_multioutput"
    ):

        # ----------------------------------------------------
        # Log parameters
        # ----------------------------------------------------

        mlflow.log_params({
            "algorithm": "MultiOutputMLP",
            "representation": "TF-IDF",
            "targets": ",".join(TARGETS),

            "input_dim": X_valid.shape[1],
            "hidden_dims": ",".join(
                map(str, args.hidden_dims)
            ),

            "num_classes_category_level_1": num_classes_level1,
            "num_classes_category_level_2": num_classes_level2,

            "dropout": args.dropout,
            "optimizer": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,

            "loss": "CrossEntropyLoss",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "validation_size": args.val_size,

            "random_state": args.seed,
            "device": str(device),
        })

        mlflow.set_tags({
            "model_family": "Neural Network",
            "model_type": "MultiOutputMLP",
            "feature_extraction": "TF-IDF",
            "prediction_targets": ",".join(TARGETS),
            "dataset": "MN-DS",
        })

        mlflow.log_metrics({
            "total_samples": float(len(y_train)),
            "train_samples": float(len(train_indices)),
            "validation_samples": float(len(val_indices)),
            "excluded_missing_labels": float(excluded_samples),
            "n_features": float(X_valid.shape[1]),
        })

        # ----------------------------------------------------
        # Training loop
        # ----------------------------------------------------

        print("\n========== MLP TRAINING ==========")

        for epoch in range(1, args.epochs + 1):

            # Training
            train_loss = train_one_epoch(
                model=model,
                X=X_valid,
                y=y_valid,
                indices=train_indices,
                optimizer=optimizer,
                criterion=criterion,
                batch_size=args.batch_size,
                device=device,
                seed=args.seed + epoch,
            )

            # Validation
            val_metrics = evaluate(
                model=model,
                X=X_valid,
                y=y_valid,
                indices=val_indices,
                criterion=criterion,
                batch_size=args.batch_size,
                device=device,
            )

            # Save history
            history["train_loss"].append(float(train_loss))

            for key, value in val_metrics.items():
                history[key].append(float(value))

            # ------------------------------------------------
            # Print epoch results
            # ------------------------------------------------

            print(
                f"\nEpoch [{epoch}/{args.epochs}]"
                f"\nTrain Loss: {train_loss:.4f}"
                f"\nValidation Loss: {val_metrics['val_loss']:.4f}"
                f"\nAccuracy Level 1: "
                f"{val_metrics['val_accuracy_category_level_1']:.4f}"
                f"\nAccuracy Level 2: "
                f"{val_metrics['val_accuracy_category_level_2']:.4f}"
                f"\nExact Match Accuracy: "
                f"{val_metrics['val_exact_match_accuracy']:.4f}"
            )

            # ------------------------------------------------
            # MLflow epoch metrics
            # ------------------------------------------------

            mlflow.log_metric(
                "train_loss",
                train_loss,
                step=epoch,
            )

            for metric_name, value in val_metrics.items():

                mlflow.log_metric(
                    metric_name,
                    float(value),
                    step=epoch,
                )

            # ------------------------------------------------
            # Save best model
            # ------------------------------------------------

            if val_metrics["val_loss"] < best_val_loss:

                best_val_loss = val_metrics["val_loss"]
                best_epoch = epoch

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

        # ----------------------------------------------------
        # Restore best checkpoint
        # ----------------------------------------------------

        if best_state is None:
            raise RuntimeError("No valid model checkpoint was generated.")

        model.load_state_dict(best_state)
        model.cpu()

        # ----------------------------------------------------
        # Save local checkpoint
        # ----------------------------------------------------

        model_config = {
            "input_dim": X_valid.shape[1],
            "num_classes_level1": num_classes_level1,
            "num_classes_level2": num_classes_level2,
            "hidden_dims": tuple(args.hidden_dims),
            "dropout": args.dropout,
        }

        out_path = (
            args.models_dir / "mlp_tfidf_multioutput.pt"
        )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_config": model_config,
                "targets": TARGETS,
                "best_epoch": best_epoch,
                "best_validation_loss": best_val_loss,
            },
            out_path,
        )

        print(f"\nSaved model: {out_path}")
        print(f"Best epoch: {best_epoch}")
        print(f"Best validation loss: {best_val_loss:.4f}")

        # ----------------------------------------------------
        # Save training history
        # ----------------------------------------------------

        history["best_epoch"] = best_epoch
        history["best_validation_loss"] = float(best_val_loss)

        history_path = (
            args.reports_dir / "training_history.json"
        )

        with history_path.open("w", encoding="utf-8") as file:
            json.dump(
                history,
                file,
                ensure_ascii=False,
                indent=4,
            )

        # ----------------------------------------------------
        # Generate training plot
        # ----------------------------------------------------

        plot_path = (
            args.reports_dir / "training_history.png"
        )

        plot_training_history(
            history,
            plot_path,
        )

        print(f"Training plot saved: {plot_path}")

        # ----------------------------------------------------
        # MLflow model logging
        # ----------------------------------------------------

        model.eval()

        # Create an example input for model tracing
        input_example = torch.from_numpy(
            X_valid[0:1].toarray().astype(np.float32, copy=False)
        )

        mlflow.pytorch.log_model(
            pytorch_model=model,
            name="model",
            input_example=input_example,
            serialization_format="pickle",

)

        # Log local checkpoint
        mlflow.log_artifact(
            str(out_path),
            artifact_path="model_files",
        )

        # Log training reports
        mlflow.log_artifact(
            str(history_path),
            artifact_path="training_reports",
        )

        mlflow.log_artifact(
            str(plot_path),
            artifact_path="training_reports",
        )

        # ----------------------------------------------------
        # Best model metrics
        # ----------------------------------------------------

        mlflow.log_metrics({
            "best_epoch": float(best_epoch),
            "best_validation_loss": float(best_val_loss),
        })

        print(
            f"\nMLflow run completed: "
            f"{mlflow.active_run().info.run_id}"
        )

    print("\nMultiOutput MLP training completed successfully.")


if __name__ == "__main__":
    main()