#!/usr/bin/env python3
"""Compare evaluation results from the project's text classifiers.

Default evaluation folders:
    reports/logistic_tfidf
    reports/mlp_tfidf
    reports/bert_base/evaluation
    reports/hierarchical_logreg/evaluation

Outputs:
    reports/model_comparison/summary_metrics.png
    reports/model_comparison/subcategory_f1_heatmap.png
    reports/model_comparison/subcategory_recall_heatmap.png
    reports/model_comparison/model_comparison.csv
    reports/model_comparison/subcategory_f1.csv
    reports/model_comparison/subcategory_recall.csv
    reports/model_comparison/summary.json

The primary overall ranking is based on exact-match accuracy: both
category_level_1 and category_level_2 must be correct for the same article.
This comparison is meaningful only when all models were evaluated on the
same test rows. The script therefore reports test-set sizes and warns when
they differ.

For category_level_2, flat/multi-output models are evaluated directly,
whereas the hierarchical model uses predicted-parent routing (end-to-end).
The plots label this distinction; those two protocols should not be treated
as perfectly interchangeable.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# File is expected at <project_root>/src/evaluation/plot.py.
ROOT_DIR = Path(__file__).resolve().parents[1]

DEFAULT_MODELS: list[tuple[str, str]] = [
    ("Logistic Regression (TF-IDF)", "reports/logistic_tfidf"),
    ("MLP (TF-IDF)", "reports/mlp_tfidf"),
    ("BERT", "reports/bert_base/evaluation"),
    ("Hierarchical Logistic Regression", "reports/hierarchical_logreg/evaluation"),
    ("BERT + Logistic-Submodel", "reports/hybrid_bert_hierarchical_logreg/evaluation"),
]


# -----------------------------------------------------------------------------
# Argument parsing and file loading
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare model-level Macro-F1/Recall and create per-subcategory "
            "F1 and Recall heatmaps."
        )
    )
    parser.add_argument(
        "--output-dir",
        default="reports/model_comparison",
        help="Directory in which comparison plots and tables are saved.",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="NAME=REPORT_DIR",
        help=(
            "Add or override a model report directory. Can be specified more "
            "than once, e.g. --model 'MLP (Word2Vec)=reports/mlp_word2vec'."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if one of the default model report folders is missing metrics.json.",
    )
    return parser.parse_args()


def resolve_model_dirs(extra_models: list[str]) -> list[tuple[str, Path]]:
    models: dict[str, Path] = {
        name: ROOT_DIR / relative_path for name, relative_path in DEFAULT_MODELS
    }

    for item in extra_models:
        if "=" not in item:
            raise ValueError(
                f"Invalid --model value {item!r}. Expected NAME=REPORT_DIR."
            )
        name, raw_path = item.split("=", 1)
        name = name.strip()
        raw_path = raw_path.strip()
        if not name or not raw_path:
            raise ValueError(
                f"Invalid --model value {item!r}. Both name and path are required."
            )
        path = Path(raw_path)
        if not path.is_absolute():
            path = ROOT_DIR / path
        models[name] = path

    return list(models.items())


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARN] Cannot read {path}: {exc}")
        return None
    if not isinstance(data, dict):
        print(f"[WARN] Ignoring {path}: expected a JSON object.")
        return None
    return data


def finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def get_metric(block: dict[str, Any] | None, metric: str) -> float | None:
    """Read macro metrics across the naming conventions used by our reports."""
    if not isinstance(block, dict):
        return None

    candidate_keys = {
        "f1": ("f1_macro", "macro_f1", "f1"),
        "recall": ("recall_macro", "macro_recall", "recall"),
    }.get(metric, ())

    for key in candidate_keys:
        value = finite_float(block.get(key))
        if value is not None:
            return value

    # Also support a sklearn classification_report-style macro average.
    for key in ("macro avg", "macro_avg", "macro_average"):
        macro_block = block.get(key)
        if isinstance(macro_block, dict):
            report_key = "f1-score" if metric == "f1" else "recall"
            value = finite_float(macro_block.get(report_key))
            if value is not None:
                return value

    return None


# -----------------------------------------------------------------------------
# Normalize metrics from the different evaluation scripts
# -----------------------------------------------------------------------------

def get_target_metrics(
    payload: dict[str, Any], target: str
) -> tuple[dict[str, Any] | None, str | None]:
    """Return a target metrics block and the protocol used for level 2."""

    # Hybrid schema: metrics are stored with model-specific keys, not under
    # targets/category_level_1/category_level_2.
    if target == "category_level_1":
        if isinstance(payload.get("bert_level_1"), dict):
            return payload["bert_level_1"], None

    if target == "category_level_2":
        if isinstance(payload.get("hybrid_bert_logreg_level_2"), dict):
            return payload["hybrid_bert_logreg_level_2"], "end-to-end (BERT routing)"

    # Existing flat/multi-output evaluation schema.
    targets = payload.get("targets")
    if isinstance(targets, dict) and isinstance(targets.get(target), dict):
        mode = "direct" if target == "category_level_2" else None
        return targets[target], mode

    # Existing hierarchical Logistic Regression evaluation schema.
    if target == "category_level_1" and isinstance(payload.get("level_1"), dict):
        return payload["level_1"], None

    if target == "category_level_2":
        key = "level_2_end_to_end_predicted_parent_routing"
        if isinstance(payload.get(key), dict):
            return payload[key], "end-to-end"

    if isinstance(payload.get(target), dict):
        mode = "direct" if target == "category_level_2" else None
        return payload[target], mode

    return None, None


def extract_summary(
    model_name: str,
    report_dir: Path,
    metrics_payload: dict[str, Any],
) -> dict[str, Any]:
    level1, _ = get_target_metrics(metrics_payload, "category_level_1")
    level2, level2_mode = get_target_metrics(metrics_payload, "category_level_2")

    if level2_mode is None and isinstance(
        metrics_payload.get("level_2_end_to_end_predicted_parent_routing"), dict
    ):
        level2_mode = "end-to-end"

    # Both the original hierarchical evaluator and the hybrid evaluator
    # store routing diagnostics in a nested summary block, under different keys.
    hierarchical_block = metrics_payload.get("hierarchical")
    hybrid_summary = metrics_payload.get("hierarchical_summary")

    exact_match = finite_float(metrics_payload.get("exact_match_accuracy"))
    if exact_match is None and isinstance(hierarchical_block, dict):
        exact_match = finite_float(hierarchical_block.get("exact_match_accuracy"))
    if exact_match is None and isinstance(hybrid_summary, dict):
        exact_match = finite_float(
            hybrid_summary.get("hybrid_bert_logreg_exact_match_accuracy")
        )

    n_test = None
    if isinstance(hierarchical_block, dict):
        n_test = hierarchical_block.get("n_test_with_both_labels")
    if n_test is None and isinstance(hybrid_summary, dict):
        n_test = hybrid_summary.get("n_test_with_both_labels")
    if n_test is None:
        n_test = metrics_payload.get("n_test")
    if n_test is None and isinstance(level1, dict):
        n_test = level1.get("n_test")
    try:
        n_test = int(n_test) if n_test is not None else None
    except (TypeError, ValueError):
        n_test = None

    return {
        "model": model_name,
        "report_dir": str(report_dir),
        "level1_macro_f1": get_metric(level1, "f1"),
        "level1_macro_recall": get_metric(level1, "recall"),
        "level2_macro_f1": get_metric(level2, "f1"),
        "level2_macro_recall": get_metric(level2, "recall"),
        "level2_protocol": level2_mode or ("direct" if level2 else None),
        "exact_match_accuracy": exact_match,
        "n_test": n_test,
        "level1_accuracy": finite_float(level1.get("accuracy")) if level1 else None,
        "level2_accuracy": finite_float(level2.get("accuracy")) if level2 else None,
    }


# -----------------------------------------------------------------------------
# Per-subcategory classification reports
# -----------------------------------------------------------------------------

def _is_class_metric_entry(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and ("f1-score" in value or "recall" in value)
        and "support" in value
    )


def load_level2_class_report(report_dir: Path) -> dict[str, dict[str, float]] | None:
    """Load class-level F1, Recall and support for category_level_2."""
    candidates = [
        # Hybrid BERT -> Logistic Regression specialist evaluator.
        report_dir / "hybrid_bert_logreg_level2.json",
        report_dir / "oracle_logreg_level2_diagnostic.json",
        report_dir / "hierarchical_logreg_level2.json",

        # Other hierarchical and flat/multi-output evaluators.
        report_dir / "classification_report_level2_end_to_end.json",
        report_dir / "classification_report.json",
        report_dir / "classification_report_category_level_2.json",
    ]

    for path in candidates:
        data = read_json(path)
        if data is None:
            continue

        # Hierarchical evaluation: the file itself is a class report.
        if any(_is_class_metric_entry(value) for value in data.values()):
            return {
                str(label): {
                    "f1": finite_float(values.get("f1-score"))
                    if values.get("f1-score") is not None else np.nan,
                    "recall": finite_float(values.get("recall"))
                    if values.get("recall") is not None else np.nan,
                    "support": finite_float(values.get("support"))
                    if values.get("support") is not None else np.nan,
                }
                for label, values in data.items()
                if _is_class_metric_entry(values)
            }

        # Flat/multi-output evaluation: report JSON has one entry per target.
        target_report = data.get("category_level_2")
        if isinstance(target_report, dict):
            return {
                str(label): {
                    "f1": finite_float(values.get("f1-score"))
                    if values.get("f1-score") is not None else np.nan,
                    "recall": finite_float(values.get("recall"))
                    if values.get("recall") is not None else np.nan,
                    "support": finite_float(values.get("support"))
                    if values.get("support") is not None else np.nan,
                }
                for label, values in target_report.items()
                if _is_class_metric_entry(values)
            }

    return None


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------

def plot_summary(summary_df: pd.DataFrame, output_path: Path) -> None:
    metrics = [
        ("level1_macro_f1", "Level 1 · Macro-F1", "Primary categories"),
        ("level1_macro_recall", "Level 1 · Macro-Recall", "Primary categories"),
        (
            "level2_macro_f1",
            "Level 2 · Macro-F1",
            "Direct for flat models; end-to-end for hierarchical model",
        ),
        (
            "level2_macro_recall",
            "Level 2 · Macro-Recall",
            "Direct for flat models; end-to-end for hierarchical model",
        ),
        (
            "exact_match_accuracy",
            "Exact Match Accuracy",
            "Both category levels must be correct",
        ),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes_flat = axes.ravel()
    model_names = summary_df["model"].tolist()
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(model_names))]

    for ax, (metric, title, subtitle) in zip(axes_flat, metrics):
        block = (
            summary_df[["model", metric]]
            .dropna()
            .sort_values(metric, ascending=True)
        )
        if block.empty:
            ax.text(0.5, 0.5, "No metric available", ha="center", va="center")
            ax.set_title(title)
            ax.set_xlim(0, 1)
            ax.set_xlabel("Score")
            continue

        row_colors = [colors[model_names.index(name)] for name in block["model"]]
        bars = ax.barh(block["model"], block[metric], color=row_colors)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("Score")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=8)
        ax.text(
            0.0,
            -0.22,
            subtitle,
            transform=ax.transAxes,
            fontsize=7,
            color="dimgray",
            va="top",
        )
        for bar, value in zip(bars, block[metric]):
            ax.text(
                min(float(value) + 0.015, 0.96),
                bar.get_y() + bar.get_height() / 2,
                f"{value:.3f}",
                va="center",
                fontsize=8,
            )

    # Five plots in a 2x3 grid: leave the final panel intentionally blank.
    axes_flat[-1].axis("off")
    fig.suptitle(
        "Model comparison on the test set",
        fontsize=14,
        fontweight="bold",
    )
    fig.subplots_adjust(
        left=0.20, right=0.98, top=0.91, bottom=0.10, wspace=0.52, hspace=0.55
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_subcategory_heatmap(
    reports: dict[str, dict[str, dict[str, float]]],
    metric: str,
    metric_label: str,
    output_path: Path,
    csv_path: Path,
) -> pd.DataFrame | None:
    """Plot a per-category heatmap for either F1 or Recall."""
    if not reports:
        print(
            f"[WARN] No per-subcategory classification reports found; "
            f"skipping {metric_label} heatmap."
        )
        return None

    all_labels = sorted({label for report in reports.values() for label in report})
    model_names = list(reports)
    score_data: dict[str, dict[str, float]] = {}

    for label in all_labels:
        score_data[label] = {}
        for model in model_names:
            values = reports[model].get(label)
            score = values.get(metric) if values else None
            score_data[label][model] = (
                float(score) if score is not None and np.isfinite(score) else np.nan
            )

    scores = pd.DataFrame.from_dict(score_data, orient="index")
    scores["_mean_score"] = scores.mean(axis=1, skipna=True)
    scores = scores.sort_values("_mean_score", ascending=True)
    scores = scores.drop(columns=["_mean_score"])
    scores.to_csv(csv_path, index_label="category_level_2")

    matrix = scores.to_numpy(dtype=float)
    height = max(11.0, min(25.0, 0.19 * len(scores) + 2.0))
    width = max(8.5, 2.0 * len(model_names) + 5.5)
    fig, ax = plt.subplots(figsize=(width, height))

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="lightgray")
    image = ax.imshow(
        np.ma.masked_invalid(matrix),
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
    )

    ax.set_xticks(np.arange(len(model_names)))
    ax.set_xticklabels(model_names, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(scores.index)))
    ax.set_yticklabels(scores.index.astype(str), fontsize=6.5)
    ax.set_xlabel("Model")
    ax.set_ylabel("Subcategory (category_level_2)")
    ax.set_title(
        f"Per-subcategory {metric_label} comparison\n"
        "Rows sorted from lowest to highest mean score across available models",
        fontsize=12,
        fontweight="bold",
    )

    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label(metric_label, rotation=90)
    ax.set_xticks(np.arange(-0.5, len(model_names), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(scores.index), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.35, alpha=0.45)
    ax.tick_params(which="minor", bottom=False, left=False)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return scores


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT_DIR / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    model_dirs = resolve_model_dirs(args.model)
    summaries: list[dict[str, Any]] = []
    class_reports: dict[str, dict[str, dict[str, float]]] = {}
    missing_metrics: list[str] = []

    print("\n========== MODEL REPORT LOADING ==========")
    for model_name, report_dir in model_dirs:
        metrics_path = report_dir / "metrics.json"
        payload = read_json(metrics_path)
        if payload is None:
            print(f"[SKIP] {model_name}: metrics not found at {metrics_path}")
            missing_metrics.append(model_name)
            continue

        summary = extract_summary(model_name, report_dir, payload)
        summaries.append(summary)
        print(
            f"[OK] {model_name}: "
            f"L1 macro-F1={summary['level1_macro_f1']} | "
            f"L1 macro-Recall={summary['level1_macro_recall']} | "
            f"L2 macro-F1={summary['level2_macro_f1']} | "
            f"L2 macro-Recall={summary['level2_macro_recall']} "
            f"({summary['level2_protocol']}) | "
            f"exact-match={summary['exact_match_accuracy']} | "
            f"n_test={summary['n_test']}"
        )

        class_report = load_level2_class_report(report_dir)
        if class_report:
            class_reports[model_name] = class_report
        else:
            print(f"[WARN] {model_name}: no per-class level-2 report found.")

    if args.strict and missing_metrics:
        print("\n[ERROR] Missing metrics for: " + ", ".join(missing_metrics))
        return 2

    if not summaries:
        print(
            "\n[ERROR] No evaluation metrics found. Run the model evaluation "
            "scripts first, or pass custom directories with --model NAME=PATH."
        )
        return 2

    summary_df = pd.DataFrame(summaries)
    summary_csv = output_dir / "model_comparison.csv"
    summary_df.to_csv(summary_csv, index=False)

    summary_json = output_dir / "summary.json"
    with summary_json.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "primary_ranking_metric": "exact_match_accuracy",
                "note": (
                    "Exact match requires both category levels to be correct. "
                    "Compare models only when they use the same test rows. "
                    "Level-2 Macro-F1 and Macro-Recall are direct for flat models "
                    "and end-to-end with predicted-parent routing for the "
                    "hierarchical model."
                ),
                "models": summaries,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    summary_plot = output_dir / "summary_metrics.png"
    plot_summary(summary_df, summary_plot)

    f1_heatmap_path = output_dir / "subcategory_f1_heatmap.png"
    f1_csv_path = output_dir / "subcategory_f1.csv"
    plot_subcategory_heatmap(
        reports=class_reports,
        metric="f1",
        metric_label="F1-score",
        output_path=f1_heatmap_path,
        csv_path=f1_csv_path,
    )

    recall_heatmap_path = output_dir / "subcategory_recall_heatmap.png"
    recall_csv_path = output_dir / "subcategory_recall.csv"
    plot_subcategory_heatmap(
        reports=class_reports,
        metric="recall",
        metric_label="Recall",
        output_path=recall_heatmap_path,
        csv_path=recall_csv_path,
    )

    print("\n========== COMPARISON SUMMARY ==========")
    columns = [
        "model",
        "level1_macro_f1",
        "level1_macro_recall",
        "level2_macro_f1",
        "level2_macro_recall",
        "level2_protocol",
        "exact_match_accuracy",
        "n_test",
    ]
    printable = summary_df[columns].copy()
    for col in [
        "level1_macro_f1",
        "level1_macro_recall",
        "level2_macro_f1",
        "level2_macro_recall",
        "exact_match_accuracy",
    ]:
        printable[col] = printable[col].map(
            lambda value: f"{value:.4f}" if pd.notna(value) else "—"
        )
    print(printable.to_string(index=False))

    exact_rows = summary_df.dropna(subset=["exact_match_accuracy"])
    if not exact_rows.empty:
        winner = exact_rows.loc[exact_rows["exact_match_accuracy"].idxmax()]
        sample_sizes = exact_rows["n_test"].dropna().unique()
        print(
            f"\nBest by exact-match accuracy: {winner['model']} "
            f"({winner['exact_match_accuracy']:.4f})."
        )
        if len(sample_sizes) > 1:
            print(
                "[CAUTION] Models have different reported test-set sizes. "
                "Do not interpret the ranking as a strict comparison until "
                "you verify that the same test rows were evaluated."
            )
    else:
        print("\n[INFO] No common exact-match metric was found; no overall winner selected.")

    print(f"\n[OUTPUT] Comparison files saved in: {output_dir.resolve()}")
    print(f"         - {summary_plot.name}")
    if class_reports:
        print(f"         - {f1_heatmap_path.name}")
        print(f"         - {f1_csv_path.name}")
        print(f"         - {recall_heatmap_path.name}")
        print(f"         - {recall_csv_path.name}")
    print(f"         - {summary_csv.name}")
    print(f"         - {summary_json.name}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
