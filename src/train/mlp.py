import argparse
import json
import pickle
import sys
import math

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

if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from models.mlp import MultiOutputMLP


# ============================================================
# CONFIGURATION
# ============================================================

TARGETS = (
    "category_level_1",
    "category_level_2",
)

MODEL_FILENAME = "mlp_tfidf_independent_multioutput.pt"

MLFLOW_EXPERIMENT = "Experiment: MLP"
MLFLOW_RUN_NAME = "mlp_tfidf_independent_multioutput"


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
    """
    Load sparse TF-IDF features.

    The matrix remains sparse until individual batches
    are converted into dense tensors.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Training TF-IDF matrix not found: {path}"
        )

    if path.suffix != ".npz":
        raise ValueError(
            "Expected a sparse TF-IDF matrix in .npz format."
        )

    X = sparse.load_npz(path).tocsr()

    if not np.isfinite(X.data).all():
        raise ValueError(
            "TF-IDF matrix contains NaN or infinite values."
        )

    return X


def load_training_labels(
    tfidf_dir: Path,
    encoders_dir: Path,
    n_samples: int,
):
    """
    Load encoded targets and their LabelEncoders.
    """

    y_columns = []
    encoders = {}

    for target in TARGETS:

        y_path = (
            tfidf_dir / f"y_train_{target}.npy"
        )

        if not y_path.exists():
            raise FileNotFoundError(y_path)

        y = np.load(
            y_path,
            allow_pickle=False,
        ).ravel()

        if len(y) != n_samples:
            raise ValueError(
                f"{target}: feature/label length mismatch."
            )

        y_columns.append(y)

        encoder_path = (
            encoders_dir / f"{target}_encoder.pkl"
        )

        if not encoder_path.exists():
            raise FileNotFoundError(encoder_path)

        with encoder_path.open("rb") as file:
            encoders[target] = pickle.load(file)

    y_train = np.column_stack(
        y_columns
    ).astype(np.int64)

    return y_train, encoders


# ============================================================
# STRATIFIED TRAIN / VALIDATION SPLIT
# ============================================================

def stratified_train_val_split(
    y,
    val_size,
    seed,
):
    """
    Stratify using category_level_2.

    Singleton categories are retained in training because
    they cannot be represented in both splits.
    """

    if val_size <= 0 or val_size >= 1:
        raise ValueError(
            "val_size must be between 0 and 1."
        )

    n_samples = len(y)

    if n_samples < 2:
        raise ValueError(
            "At least two samples are required."
        )

    labels = y[:, 1]

    _, inverse, counts = np.unique(
        labels,
        return_inverse=True,
        return_counts=True,
    )

    singleton_mask = (
        counts[inverse] == 1
    )

    singleton_indices = np.flatnonzero(
        singleton_mask
    )

    eligible_indices = np.flatnonzero(
        ~singleton_mask
    )

    eligible_labels = labels[
        eligible_indices
    ]

    n_validation = math.ceil(
        n_samples * val_size
    )

    n_strata = len(
        np.unique(eligible_labels)
    )

    if n_strata == 0:
        raise ValueError(
            "No Level 2 categories have enough samples "
            "for stratified validation."
        )

    if n_validation < n_strata:
        raise ValueError(
            f"Validation set ({n_validation}) is too small "
            f"for {n_strata} Level 2 categories. "
            "Increase val_size."
        )

    if n_validation > len(eligible_indices) - n_strata:
        raise ValueError(
            "Validation set is too large to preserve "
            "all eligible classes in training."
        )

    train_core, val_indices = train_test_split(
        eligible_indices,
        test_size=n_validation,
        random_state=seed,
        shuffle=True,
        stratify=eligible_labels,
    )

    # Singleton categories always remain in training.
    train_indices = np.concatenate([
        train_core,
        singleton_indices,
    ])

    rng = np.random.default_rng(seed)

    train_indices = rng.permutation(
        train_indices
    )

    val_indices = rng.permutation(
        val_indices
    )

    print("\n========== STRATIFIED SPLIT ==========")

    print(f"Total samples: {n_samples}")
    print(f"Training samples: {len(train_indices)}")
    print(f"Validation samples: {len(val_indices)}")

    print(
        f"Singleton categories retained in training: "
        f"{len(singleton_indices)}"
    )

    print(
        f"Stratification classes: {n_strata}"
    )

    print(
        f"Actual validation percentage: "
        f"{100 * len(val_indices) / n_samples:.2f}%"
    )

    return train_indices, val_indices


# ============================================================
# CLASS WEIGHTS
# ============================================================

def make_class_weights(
    y_train,
    num_classes,
    device,
):
    """
    Square-root inverse-frequency class weighting.

    Frequencies are computed exclusively on training samples.
    """

    counts = np.bincount(
        y_train,
        minlength=num_classes,
    ).astype(np.float32)

    missing_classes = np.flatnonzero(
        counts == 0
    )

    if len(missing_classes) > 0:
        raise ValueError(
            "Classes absent from training split: "
            f"{missing_classes.tolist()}"
        )

    weights = 1.0 / np.sqrt(counts)

    weights /= weights.mean()

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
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
    Convert only selected sparse rows into dense tensors.
    """

    X_batch = X[indices].toarray().astype(
        np.float32,
        copy=False,
    )

    X_batch = torch.from_numpy(
        X_batch
    ).to(device)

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
    criterion_level1,
    criterion_level2,
    batch_size,
    device,
    seed,
    loss_weight_level1,
    loss_weight_level2,
):

    model.train()

    rng = np.random.default_rng(seed)

    shuffled_indices = rng.permutation(
        indices
    )

    total_loss = 0.0
    total_loss_level1 = 0.0
    total_loss_level2 = 0.0

    for start in range(
        0,
        len(shuffled_indices),
        batch_size,
    ):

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

        optimizer.zero_grad(
            set_to_none=True
        )

        # ----------------------------------------------------
        # Forward pass
        # ----------------------------------------------------

        logits_level1, logits_level2 = model(
            X_batch
        )

        # ----------------------------------------------------
        # Independent classification losses
        # ----------------------------------------------------

        loss_level1 = criterion_level1(
            logits_level1,
            y_level1,
        )

        loss_level2 = criterion_level2(
            logits_level2,
            y_level2,
        )

        loss = (
            loss_weight_level1 * loss_level1
            +
            loss_weight_level2 * loss_level2
        )

        # ----------------------------------------------------
        # Backpropagation
        # ----------------------------------------------------

        loss.backward()

        optimizer.step()

        batch_n = len(batch_indices)

        total_loss += loss.item() * batch_n

        total_loss_level1 += (
            loss_level1.item() * batch_n
        )

        total_loss_level2 += (
            loss_level2.item() * batch_n
        )

    n_samples = len(shuffled_indices)

    return {
        "total": total_loss / n_samples,
        "level1": total_loss_level1 / n_samples,
        "level2": total_loss_level2 / n_samples,
    }


# ============================================================
# VALIDATION
# ============================================================

def evaluate(
    model,
    X,
    y,
    indices,
    criterion_level1,
    criterion_level2,
    batch_size,
    device,
    loss_weight_level1,
    loss_weight_level2,
):

    model.eval()

    total_loss = 0.0
    total_loss_level1 = 0.0
    total_loss_level2 = 0.0

    all_true = []
    all_pred = []

    with torch.no_grad():

        for start in range(
            0,
            len(indices),
            batch_size,
        ):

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

            logits_level1, logits_level2 = model(
                X_batch
            )

            loss_level1 = criterion_level1(
                logits_level1,
                y_level1,
            )

            loss_level2 = criterion_level2(
                logits_level2,
                y_level2,
            )

            loss = (
                loss_weight_level1 * loss_level1
                +
                loss_weight_level2 * loss_level2
            )

            batch_n = len(batch_indices)

            total_loss += loss.item() * batch_n

            total_loss_level1 += (
                loss_level1.item() * batch_n
            )

            total_loss_level2 += (
                loss_level2.item() * batch_n
            )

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

            all_true.append(
                y_batch.cpu().numpy()
            )

            all_pred.append(
                predictions.cpu().numpy()
            )

    y_true = np.concatenate(
        all_true,
        axis=0,
    )

    y_pred = np.concatenate(
        all_pred,
        axis=0,
    )

    n_samples = len(indices)

    metrics = {

        "val_loss": total_loss / n_samples,

        "val_loss_level1": (
            total_loss_level1 / n_samples
        ),

        "val_loss_level2": (
            total_loss_level2 / n_samples
        ),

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

        "val_exact_match_accuracy": float(
            np.mean(
                np.all(y_true == y_pred, axis=1)
            )
        ),
    }

    metrics["val_macro_f1_mean"] = (
        metrics["val_f1_macro_category_level_1"]
        +
        metrics["val_f1_macro_category_level_2"]
    ) / 2

    return metrics


# ============================================================
# TRAINING PLOT
# ============================================================

def plot_training_history(
    history,
    output_path,
):

    epochs = range(
        1,
        len(history["train_loss"]) + 1,
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(19, 5),
    )

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    axes[0].plot(
        epochs,
        history["train_loss"],
        label="Train total",
    )

    axes[0].plot(
        epochs,
        history["train_loss_level1"],
        label="Train L1",
    )

    axes[0].plot(
        epochs,
        history["train_loss_level2"],
        label="Train L2",
    )

    axes[0].plot(
        epochs,
        history["val_loss"],
        label="Validation total",
        linestyle="--",
    )

    axes[0].plot(
        epochs,
        history["val_loss_level1"],
        label="Validation L1",
        linestyle="--",
    )

    axes[0].plot(
        epochs,
        history["val_loss_level2"],
        label="Validation L2",
        linestyle="--",
    )

    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(fontsize=8)
    axes[0].grid(True)

    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    axes[1].plot(
        epochs,
        history["val_accuracy_category_level_1"],
        label="Level 1",
    )

    axes[1].plot(
        epochs,
        history["val_accuracy_category_level_2"],
        label="Level 2",
    )

    axes[1].plot(
        epochs,
        history["val_exact_match_accuracy"],
        label="Exact Match",
    )

    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(True)

    # --------------------------------------------------------
    # Macro-F1
    # --------------------------------------------------------

    axes[2].plot(
        epochs,
        history["val_f1_macro_category_level_1"],
        label="Level 1 Macro-F1",
    )

    axes[2].plot(
        epochs,
        history["val_f1_macro_category_level_2"],
        label="Level 2 Macro-F1",
    )

    axes[2].plot(
        epochs,
        history["val_macro_f1_mean"],
        label="Mean Macro-F1",
        linestyle="--",
    )

    axes[2].set_title("Validation Macro-F1")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro-F1")
    axes[2].set_ylim(0, 1)
    axes[2].legend()
    axes[2].grid(True)

    fig.tight_layout()

    fig.savefig(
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
        description=(
            "Train an independent-backbone Multi-Output MLP "
            "on TF-IDF features."
        )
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
        default=Path("reports/mlp_tfidf_independent"),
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

    parser.add_argument(
        "--level2-class-weighting",
        choices=["none", "sqrt_inverse"],
        default="none",
    )

    parser.add_argument(
        "--loss-weight-level1",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--loss-weight-level2",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--checkpoint-metric",
        choices=[
            "macro_f1_mean",
            "level2_macro_f1",
            "val_loss",
        ],
        default="macro_f1_mean",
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
        MLFLOW_EXPERIMENT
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
        raise ValueError(
            "epochs must be at least 1."
        )

    if args.batch_size < 1:
        raise ValueError(
            "batch_size must be positive."
        )

    if not 0 < args.val_size < 1:
        raise ValueError(
            "val_size must be between 0 and 1."
        )

    if not args.hidden_dims:
        raise ValueError(
            "At least one hidden layer is required."
        )

    if any(dim <= 0 for dim in args.hidden_dims):
        raise ValueError(
            "Hidden dimensions must be positive."
        )

    if args.loss_weight_level1 <= 0:
        raise ValueError(
            "Level 1 loss weight must be positive."
        )

    if args.loss_weight_level2 <= 0:
        raise ValueError(
            "Level 2 loss weight must be positive."
        )

    # --------------------------------------------------------
    # Initialize MLflow
    # --------------------------------------------------------

    initialize_mlflow()

    # --------------------------------------------------------
    # Create output directories
    # --------------------------------------------------------

    args.models_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load TF-IDF features
    # --------------------------------------------------------

    print("\nLoading TF-IDF features...")

    x_train_path = (
        args.tfidf_dir / "X_train_tfidf.npz"
    )

    X_train = load_feature_matrix(
        x_train_path
    )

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

    excluded_samples = int(
        (~valid_mask).sum()
    )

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

        unique_classes = np.unique(
            y_valid[:, i]
        )

        if len(unique_classes) < 2:
            raise ValueError(
                f"{target}: at least 2 classes are required."
            )

        if (
            np.any(y_valid[:, i] < 0)
            or np.any(y_valid[:, i] >= num_classes[i])
        ):
            raise ValueError(
                f"{target}: encoded labels are outside "
                "the LabelEncoder class range."
            )

        print(
            f"{target}: {num_classes[i]} classes, "
            f"{len(unique_classes)} represented."
        )

    # --------------------------------------------------------
    # Stratified Train / Validation split
    # --------------------------------------------------------

    train_indices, val_indices = stratified_train_val_split(
        y=y_valid,
        val_size=args.val_size,
        seed=args.seed,
    )

    # --------------------------------------------------------
    # Device
    # --------------------------------------------------------

    device = get_device()

    # --------------------------------------------------------
    # Class weighting
    # --------------------------------------------------------

    if args.level2_class_weighting == "sqrt_inverse":

        weights_level2 = make_class_weights(
            y_train=y_valid[train_indices, 1],
            num_classes=num_classes_level2,
            device=device,
        )

    else:

        weights_level2 = None

    # Level 1 remains unweighted for this experiment.
    criterion_level1 = nn.CrossEntropyLoss()

    criterion_level2 = nn.CrossEntropyLoss(
        weight=weights_level2
    )

    # --------------------------------------------------------
    # Initialize independent-backbone model
    # --------------------------------------------------------

    model = MultiOutputMLP(
        input_dim=X_valid.shape[1],
        num_classes_level1=num_classes_level1,
        num_classes_level2=num_classes_level2,
        hidden_dims=tuple(args.hidden_dims),
        dropout=args.dropout,
    ).to(device)

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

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
        "train_loss_level1": [],
        "train_loss_level2": [],

        "val_loss": [],
        "val_loss_level1": [],
        "val_loss_level2": [],

        "val_accuracy_category_level_1": [],
        "val_accuracy_category_level_2": [],

        "val_f1_macro_category_level_1": [],
        "val_f1_macro_category_level_2": [],

        "val_macro_f1_mean": [],
        "val_exact_match_accuracy": [],
    }

    # --------------------------------------------------------
    # Checkpoint selection
    # --------------------------------------------------------

    if args.checkpoint_metric == "val_loss":
        best_selection_score = float("inf")
    else:
        best_selection_score = -float("inf")

    best_epoch = 0
    best_state = None

    best_val_loss = None
    best_val_macro_f1 = None

    # --------------------------------------------------------
    # Model configuration
    # --------------------------------------------------------

    model_config = {

        "architecture": "independent_backbones",

        "input_dim": X_valid.shape[1],

        "num_classes_level1": num_classes_level1,

        "num_classes_level2": num_classes_level2,

        "hidden_dims": tuple(args.hidden_dims),

        "dropout": args.dropout,
    }

    # --------------------------------------------------------
    # MLflow run
    # --------------------------------------------------------

    with mlflow.start_run(
        run_name=MLFLOW_RUN_NAME
    ):

        # ----------------------------------------------------
        # Log parameters
        # ----------------------------------------------------

        mlflow.log_params({

            "algorithm": "MultiOutputMLP",

            "architecture": "Independent Backbones",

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

            "loss": "Independent CrossEntropyLoss",

            "level2_class_weighting": args.level2_class_weighting,

            "loss_weight_level1": args.loss_weight_level1,

            "loss_weight_level2": args.loss_weight_level2,

            "checkpoint_metric": args.checkpoint_metric,

            "epochs": args.epochs,

            "batch_size": args.batch_size,

            "validation_size": args.val_size,

            "validation_split": "Stratified by category_level_2",

            "random_state": args.seed,

            "device": str(device),
        })

        mlflow.set_tags({

            "model_family": "Neural Network",

            "model_type": "MultiOutputMLP",

            "architecture": "Independent Backbones",

            "feature_extraction": "TF-IDF",

            "prediction_targets": ",".join(TARGETS),

            "dataset": "MN-DS",
        })

        mlflow.log_metrics({

            "total_samples": float(len(y_train)),

            "valid_samples": float(len(y_valid)),

            "train_samples": float(len(train_indices)),

            "validation_samples": float(len(val_indices)),

            "excluded_missing_labels": float(excluded_samples),

            "n_features": float(X_valid.shape[1]),
        })

        # ----------------------------------------------------
        # Training loop
        # ----------------------------------------------------

        print("\n========== MLP-2 TF-IDF TRAINING ==========")

        for epoch in range(
            1,
            args.epochs + 1,
        ):

            # ------------------------------------------------
            # Training
            # ------------------------------------------------

            train_losses = train_one_epoch(
                model=model,
                X=X_valid,
                y=y_valid,
                indices=train_indices,
                optimizer=optimizer,
                criterion_level1=criterion_level1,
                criterion_level2=criterion_level2,
                batch_size=args.batch_size,
                device=device,
                seed=args.seed + epoch,
                loss_weight_level1=args.loss_weight_level1,
                loss_weight_level2=args.loss_weight_level2,
            )

            history["train_loss"].append(
                float(train_losses["total"])
            )

            history["train_loss_level1"].append(
                float(train_losses["level1"])
            )

            history["train_loss_level2"].append(
                float(train_losses["level2"])
            )

            # ------------------------------------------------
            # Validation
            # ------------------------------------------------

            val_metrics = evaluate(
                model=model,
                X=X_valid,
                y=y_valid,
                indices=val_indices,
                criterion_level1=criterion_level1,
                criterion_level2=criterion_level2,
                batch_size=args.batch_size,
                device=device,
                loss_weight_level1=args.loss_weight_level1,
                loss_weight_level2=args.loss_weight_level2,
            )

            for key, value in val_metrics.items():

                history[key].append(
                    float(value)
                )

            # ------------------------------------------------
            # Print results
            # ------------------------------------------------

            print(
                f"\nEpoch [{epoch}/{args.epochs}]"

                f"\nTrain Loss: "
                f"{train_losses['total']:.4f}"

                f"\nTrain Loss Level 1: "
                f"{train_losses['level1']:.4f}"

                f"\nTrain Loss Level 2: "
                f"{train_losses['level2']:.4f}"

                f"\nValidation Loss: "
                f"{val_metrics['val_loss']:.4f}"

                f"\nValidation Loss Level 1: "
                f"{val_metrics['val_loss_level1']:.4f}"

                f"\nValidation Loss Level 2: "
                f"{val_metrics['val_loss_level2']:.4f}"

                f"\nMacro-F1 Level 1: "
                f"{val_metrics['val_f1_macro_category_level_1']:.4f}"

                f"\nMacro-F1 Level 2: "
                f"{val_metrics['val_f1_macro_category_level_2']:.4f}"

                f"\nMean Macro-F1: "
                f"{val_metrics['val_macro_f1_mean']:.4f}"

                f"\nExact Match: "
                f"{val_metrics['val_exact_match_accuracy']:.4f}"
            )

            # ------------------------------------------------
            # MLflow metrics
            # ------------------------------------------------

            mlflow.log_metrics({

                "train_loss": train_losses["total"],

                "train_loss_level1": train_losses["level1"],

                "train_loss_level2": train_losses["level2"],

            }, step=epoch)

            for metric_name, value in val_metrics.items():

                mlflow.log_metric(
                    metric_name,
                    float(value),
                    step=epoch,
                )

            # ------------------------------------------------
            # Checkpoint selection
            # ------------------------------------------------

            if args.checkpoint_metric == "macro_f1_mean":

                current_score = val_metrics[
                    "val_macro_f1_mean"
                ]

                is_better = (
                    current_score > best_selection_score
                )

            elif args.checkpoint_metric == "level2_macro_f1":

                current_score = val_metrics[
                    "val_f1_macro_category_level_2"
                ]

                is_better = (
                    current_score > best_selection_score
                )

            else:

                current_score = val_metrics[
                    "val_loss"
                ]

                is_better = (
                    current_score < best_selection_score
                )

            if is_better:

                best_selection_score = current_score

                best_epoch = epoch

                best_val_loss = val_metrics["val_loss"]

                best_val_macro_f1 = val_metrics[
                    "val_macro_f1_mean"
                ]

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

        # ----------------------------------------------------
        # Restore best checkpoint
        # ----------------------------------------------------

        if best_state is None:
            raise RuntimeError(
                "No valid model checkpoint was generated."
            )

        model.load_state_dict(
            best_state
        )

        model.cpu()
        model.eval()

        # ----------------------------------------------------
        # Save local checkpoint
        # ----------------------------------------------------

        model_config["level2_class_weighting"] = (
            args.level2_class_weighting
        )

        model_config["loss_weight_level1"] = (
            args.loss_weight_level1
        )

        model_config["loss_weight_level2"] = (
            args.loss_weight_level2
        )

        model_config["checkpoint_metric"] = (
            args.checkpoint_metric
        )

        out_path = (
            args.models_dir / MODEL_FILENAME
        )

        torch.save(
            {
                "model_state_dict": model.state_dict(),

                "model_config": model_config,

                "targets": TARGETS,

                "best_epoch": best_epoch,

                "best_validation_loss": float(best_val_loss),

                "best_validation_macro_f1": float(best_val_macro_f1),

                "checkpoint_metric": args.checkpoint_metric,

                "best_selection_score": float(best_selection_score),

            },
            out_path,
        )

        print(f"\nSaved model: {out_path}")
        print(f"Best epoch: {best_epoch}")

        print(
            f"Best validation loss: {best_val_loss:.4f}"
        )

        print(
            f"Best validation mean Macro-F1: "
            f"{best_val_macro_f1:.4f}"
        )

        # ----------------------------------------------------
        # Save training history
        # ----------------------------------------------------

        history["best_epoch"] = best_epoch

        history["best_validation_loss"] = float(
            best_val_loss
        )

        history["best_validation_macro_f1"] = float(
            best_val_macro_f1
        )

        history["checkpoint_metric"] = (
            args.checkpoint_metric
        )

        history["level2_class_weighting"] = (
            args.level2_class_weighting
        )

        history_path = (
            args.reports_dir / "training_history.json"
        )

        with history_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                history,
                file,
                ensure_ascii=False,
                indent=4,
            )

        # ----------------------------------------------------
        # Training plot
        # ----------------------------------------------------

        plot_path = (
            args.reports_dir / "training_history.png"
        )

        plot_training_history(
            history,
            plot_path,
        )

        print(
            f"Training plot saved: {plot_path}"
        )

        # ----------------------------------------------------
        # MLflow model logging
        # ----------------------------------------------------

        input_example = torch.from_numpy(
            X_valid[0:1].toarray().astype(
                np.float32,
                copy=False,
            )
        )

        mlflow.pytorch.log_model(
            pytorch_model=model,
            name="model",
            input_example=input_example,
            serialization_format="pickle",
        )

        # ----------------------------------------------------
        # MLflow artifacts
        # ----------------------------------------------------

        mlflow.log_artifact(
            str(out_path),
            artifact_path="model_files",
        )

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

            "best_validation_macro_f1": float(best_val_macro_f1),

            "best_selection_score": float(best_selection_score),

        })

        print(
            f"\nMLflow run completed: "
            f"{mlflow.active_run().info.run_id}"
        )

    print(
        "\nIndependent-backbone TF-IDF MLP training completed successfully."
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()