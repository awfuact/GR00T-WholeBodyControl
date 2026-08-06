#!/usr/bin/env python3
"""Aggregate SONIC evaluation JSON and plot internet-video tracking results."""

from __future__ import annotations

import argparse
import json
import os
import textwrap
import traceback
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402


METRIC_NAMES = ("mpjpe_g", "mpjpe_l", "mpjpe_pa")
METRIC_TITLES = {
    "mpjpe_g": "Global MPJPE",
    "mpjpe_l": "Local MPJPE",
    "mpjpe_pa": "PA-MPJPE",
}
SCOPE_DEFINITIONS = (
    ("all", "All results", False),
    ("success", "Tracking success", True),
)


def _load_json(json_path: str) -> dict[str, Any]:
    with open(json_path, encoding="utf-8") as file:
        return json.load(file)


def build_per_motion_dataframe(
    metrics_json_path: str,
    manifest_json_path: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Join per-motion evaluation metrics with model/condition metadata."""
    metrics = _load_json(metrics_json_path)
    manifest = _load_json(manifest_json_path)
    all_metrics = metrics["eval/all_metrics_dict"]

    required_metric_keys = {"motion_keys", "terminated", *METRIC_NAMES}
    missing_metric_keys = sorted(required_metric_keys - set(all_metrics))
    if missing_metric_keys:
        raise KeyError(f"Missing per-motion metrics: {missing_metric_keys}")

    motion_keys = [str(motion_key) for motion_key in all_metrics["motion_keys"]]
    expected_motion_keys = [str(motion_key) for motion_key in manifest["motion_keys"]]
    if len(motion_keys) != len(expected_motion_keys):
        raise ValueError(
            f"Metrics contain {len(motion_keys)} motions, manifest contains "
            f"{len(expected_motion_keys)}"
        )
    if set(motion_keys) != set(expected_motion_keys):
        missing_keys = sorted(set(expected_motion_keys) - set(motion_keys))
        unexpected_keys = sorted(set(motion_keys) - set(expected_motion_keys))
        raise ValueError(
            "Metric motion keys do not match manifest: "
            f"missing={missing_keys[:10]}, unexpected={unexpected_keys[:10]}"
        )

    per_metric_lengths = {
        metric_name: len(all_metrics[metric_name])
        for metric_name in ("terminated", *METRIC_NAMES)
    }
    if any(length != len(motion_keys) for length in per_metric_lengths.values()):
        raise ValueError(f"Per-motion metric lengths are inconsistent: {per_metric_lengths}")

    manifest_by_motion_key = {
        str(record["motion_key"]): record for record in manifest["motions"]
    }
    records: list[dict[str, Any]] = []
    for motion_index, motion_key in enumerate(motion_keys):
        metadata = manifest_by_motion_key[motion_key]
        terminated = bool(all_metrics["terminated"][motion_index])
        record = {
            "motion_key": motion_key,
            "model_name": str(metadata["model_name"]),
            "condition_index": int(metadata["condition_index"]),
            "condition_name": str(metadata["condition_name"]),
            "source_sample_index": int(metadata["source_sample_index"]),
            "terminated": terminated,
            "success": not terminated,
        }
        for metric_name in METRIC_NAMES:
            record[metric_name] = float(all_metrics[metric_name][motion_index])
        records.append(record)

    per_motion_dataframe = pd.DataFrame.from_records(records)
    for metric_name in METRIC_NAMES:
        if not np.isfinite(per_motion_dataframe[metric_name].to_numpy()).all():
            raise ValueError(f"Non-finite values found in {metric_name}")

    model_names = list(manifest["model_names"])
    condition_names = list(manifest["condition_names"])
    observed_model_names = sorted(per_motion_dataframe["model_name"].unique().tolist())
    observed_condition_names = (
        per_motion_dataframe[["condition_index", "condition_name"]]
        .drop_duplicates()
        .sort_values("condition_index")["condition_name"]
        .tolist()
    )
    if observed_model_names != sorted(model_names):
        raise ValueError(
            f"Observed models {observed_model_names} do not match manifest {model_names}"
        )
    if observed_condition_names != condition_names:
        raise ValueError("Observed condition ordering does not match the manifest")

    expected_samples_per_group = int(manifest["samples_per_condition"])
    group_counts = per_motion_dataframe.groupby(
        ["model_name", "condition_index"], observed=False
    ).size()
    if not (group_counts == expected_samples_per_group).all():
        raise ValueError(
            "Each model/condition group must contain exactly "
            f"{expected_samples_per_group} motions: {group_counts.to_dict()}"
        )

    return per_motion_dataframe, manifest


def _condition_display_label(condition_index: int, condition_name: str) -> str:
    condition_description = condition_name.split("_", maxsplit=2)[-1].replace("_", " ")
    return textwrap.fill(f"{condition_index:02d}: {condition_description}", width=48)


def plot_model_condition_success_rates(
    per_motion_dataframe: pd.DataFrame,
    manifest: dict[str, Any],
    output_path: str,
) -> None:
    model_names = list(manifest["model_names"])
    condition_names = list(manifest["condition_names"])
    success_rates = (
        per_motion_dataframe.groupby(
            ["condition_index", "condition_name", "model_name"], observed=False
        )["success"]
        .mean()
        .reset_index()
    )
    success_matrix = success_rates.pivot(
        index=["condition_index", "condition_name"],
        columns="model_name",
        values="success",
    ).reindex(columns=model_names)
    success_matrix = success_matrix.sort_index(level="condition_index")
    success_matrix.index = [
        _condition_display_label(condition_index, condition_name)
        for condition_index, condition_name in success_matrix.index
    ]

    figure, axis = plt.subplots(figsize=(13, 14))
    sns.heatmap(
        success_matrix,
        annot=True,
        fmt=".1%",
        cmap="YlGn",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.5,
        cbar_kws={"label": "Tracking success rate"},
        ax=axis,
    )
    axis.set_title("Plan C 200k tracking success by generation model and condition")
    axis.set_xlabel("Generation model")
    axis.set_ylabel("Condition")
    axis.tick_params(axis="x", rotation=15)
    axis.tick_params(axis="y", rotation=0)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def _plot_metric_distribution_grid(
    per_motion_dataframe: pd.DataFrame,
    model_names: list[str],
    title: str,
    output_path: str,
) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(19, 11), squeeze=False)
    palette = sns.color_palette("Set2", n_colors=len(model_names))
    for row_index, (_, scope_title, success_only) in enumerate(SCOPE_DEFINITIONS):
        scope_dataframe = (
            per_motion_dataframe[per_motion_dataframe["success"]]
            if success_only
            else per_motion_dataframe
        )
        for column_index, metric_name in enumerate(METRIC_NAMES):
            axis = axes[row_index, column_index]
            if scope_dataframe.empty:
                axis.text(0.5, 0.5, "No successful motions", ha="center", va="center")
                axis.set_axis_off()
                continue
            sns.violinplot(
                data=scope_dataframe,
                x="model_name",
                y=metric_name,
                hue="model_name",
                order=model_names,
                hue_order=model_names,
                palette=palette,
                inner="quartile",
                cut=0,
                legend=False,
                ax=axis,
            )
            axis.set_title(f"{scope_title}: {METRIC_TITLES[metric_name]}")
            axis.set_xlabel("")
            axis.set_ylabel(f"{METRIC_TITLES[metric_name]} (mm)")
            axis.tick_params(axis="x", rotation=15)
            axis.grid(axis="y", alpha=0.25)
    figure.suptitle(title, fontsize=16, y=1.01)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def plot_per_condition_metric_distributions(
    per_motion_dataframe: pd.DataFrame,
    manifest: dict[str, Any],
    output_directory: str,
) -> list[str]:
    model_names = list(manifest["model_names"])
    condition_names = list(manifest["condition_names"])
    output_paths: list[str] = []
    error_log_path = os.path.join(output_directory, "condition_plot_errors.log")
    failed_conditions: list[str] = []
    with open(error_log_path, "w", encoding="utf-8", buffering=1) as error_log:
        for condition_index, condition_name in enumerate(condition_names):
            output_path = os.path.join(
                output_directory,
                f"condition_{condition_index:03d}_metric_distributions.png",
            )
            try:
                condition_dataframe = per_motion_dataframe[
                    per_motion_dataframe["condition_index"] == condition_index
                ]
                _plot_metric_distribution_grid(
                    per_motion_dataframe=condition_dataframe,
                    model_names=model_names,
                    title=(
                        f"Condition {condition_index:02d}: "
                        f"{condition_name.split('_', maxsplit=2)[-1].replace('_', ' ')}"
                    ),
                    output_path=output_path,
                )
                output_paths.append(output_path)
            except Exception:
                failed_conditions.append(condition_name)
                error_log.write(f"FAILED condition {condition_index}: {condition_name}\n")
                error_log.write(traceback.format_exc())
                error_log.write("\n")
                error_log.flush()
    if failed_conditions:
        raise RuntimeError(
            f"Failed to plot {len(failed_conditions)} conditions. See {error_log_path}"
        )
    return output_paths


def plot_overall_model_success_rates(
    per_motion_dataframe: pd.DataFrame,
    manifest: dict[str, Any],
    output_path: str,
) -> None:
    model_names = list(manifest["model_names"])
    model_success = (
        per_motion_dataframe.groupby("model_name", observed=False)["success"]
        .agg(["mean", "sum", "count"])
        .reindex(model_names)
        .reset_index()
        .rename(columns={"mean": "success_rate", "sum": "success_count"})
    )

    figure, axis = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=model_success,
        x="model_name",
        y="success_rate",
        hue="model_name",
        order=model_names,
        hue_order=model_names,
        palette=sns.color_palette("Set2", n_colors=len(model_names)),
        errorbar=None,
        legend=False,
        ax=axis,
    )
    for patch, (_, row) in zip(axis.patches, model_success.iterrows(), strict=True):
        axis.text(
            patch.get_x() + patch.get_width() / 2,
            patch.get_height() + 0.012,
            f"{row['success_rate']:.1%}\n{int(row['success_count'])}/{int(row['count'])}",
            ha="center",
            va="bottom",
        )
    axis.set_ylim(0.0, 1.08)
    axis.set_title("Plan C 200k tracking success across all 17 conditions")
    axis.set_xlabel("Generation model")
    axis.set_ylabel("Tracking success rate")
    axis.tick_params(axis="x", rotation=15)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def write_summary_files(
    per_motion_dataframe: pd.DataFrame,
    manifest: dict[str, Any],
    metrics_json_path: str,
    manifest_json_path: str,
    output_directory: str,
) -> None:
    per_motion_csv_path = os.path.join(output_directory, "per_motion_metrics.csv")
    per_motion_dataframe.to_csv(per_motion_csv_path, index=False)

    per_model_condition_success = (
        per_motion_dataframe.groupby(
            ["model_name", "condition_index", "condition_name"], observed=False
        )["success"]
        .agg(["mean", "sum", "count"])
        .reset_index()
        .rename(columns={"mean": "success_rate", "sum": "success_count"})
    )
    per_model_condition_success.to_csv(
        os.path.join(output_directory, "per_model_condition_success.csv"), index=False
    )

    per_model_success = (
        per_motion_dataframe.groupby("model_name", observed=False)["success"]
        .agg(["mean", "sum", "count"])
        .reset_index()
        .rename(columns={"mean": "success_rate", "sum": "success_count"})
    )
    per_model_success.to_csv(
        os.path.join(output_directory, "per_model_success.csv"), index=False
    )

    metric_summary_records: list[dict[str, Any]] = []
    for scope_name, _, success_only in SCOPE_DEFINITIONS:
        scope_dataframe = (
            per_motion_dataframe[per_motion_dataframe["success"]]
            if success_only
            else per_motion_dataframe
        )
        for model_name in manifest["model_names"]:
            model_dataframe = scope_dataframe[scope_dataframe["model_name"] == model_name]
            for metric_name in METRIC_NAMES:
                metric_values = model_dataframe[metric_name]
                metric_summary_records.append(
                    {
                        "scope": scope_name,
                        "model_name": model_name,
                        "metric_name": metric_name,
                        "count": int(metric_values.count()),
                        "mean": float(metric_values.mean()),
                        "median": float(metric_values.median()),
                        "std": float(metric_values.std(ddof=0)),
                        "p10": float(metric_values.quantile(0.10)),
                        "p90": float(metric_values.quantile(0.90)),
                    }
                )
    pd.DataFrame.from_records(metric_summary_records).to_csv(
        os.path.join(output_directory, "per_model_metric_summary.csv"), index=False
    )

    summary = {
        "metrics_json": os.path.abspath(metrics_json_path),
        "manifest_json": os.path.abspath(manifest_json_path),
        "success_definition": "not eval/all_metrics_dict.terminated",
        "motion_count": int(len(per_motion_dataframe)),
        "model_names": list(manifest["model_names"]),
        "condition_names": list(manifest["condition_names"]),
        "per_model_success": per_model_success.to_dict(orient="records"),
        "per_model_condition_success": per_model_condition_success.to_dict(orient="records"),
        "per_model_metric_summary": metric_summary_records,
    }
    with open(os.path.join(output_directory, "summary.json"), "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-json", required=True)
    parser.add_argument("--manifest-json", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    per_motion_dataframe, manifest = build_per_motion_dataframe(
        metrics_json_path=args.metrics_json,
        manifest_json_path=args.manifest_json,
    )
    write_summary_files(
        per_motion_dataframe=per_motion_dataframe,
        manifest=manifest,
        metrics_json_path=args.metrics_json,
        manifest_json_path=args.manifest_json,
        output_directory=args.output_dir,
    )

    plot_model_condition_success_rates(
        per_motion_dataframe=per_motion_dataframe,
        manifest=manifest,
        output_path=os.path.join(args.output_dir, "model_condition_success_rates.png"),
    )
    condition_output_paths = plot_per_condition_metric_distributions(
        per_motion_dataframe=per_motion_dataframe,
        manifest=manifest,
        output_directory=args.output_dir,
    )
    plot_overall_model_success_rates(
        per_motion_dataframe=per_motion_dataframe,
        manifest=manifest,
        output_path=os.path.join(args.output_dir, "overall_model_success_rates.png"),
    )
    _plot_metric_distribution_grid(
        per_motion_dataframe=per_motion_dataframe,
        model_names=list(manifest["model_names"]),
        title="Plan C 200k tracking metric distributions across all conditions",
        output_path=os.path.join(args.output_dir, "overall_model_metric_distributions.png"),
    )

    print(f"Saved summary files and {len(condition_output_paths) + 3} figures to {args.output_dir}")


if __name__ == "__main__":
    main()
