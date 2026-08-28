#!/usr/bin/env python3
"""Validate and plot consolidated test279 SONIC tracking metrics.

The input condition mapping defines the exact relationship between consolidated
condition indices and ``family/run/checkpoint/test-video`` identities.  This
script joins that mapping with exported SONIC rollouts, computes
root-translation-aligned MPJPE without removing global yaw, computes PA-MPJPE,
and plots one combined checkpoint curve per experiment.
"""

from __future__ import annotations

import os

# Batched 3x3 SVD is substantially faster without a large BLAS thread team per
# worker. These defaults are set before importing NumPy and remain overridable
# by explicitly setting either variable before launching this script.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import glob
import json
import re
import time
import traceback
from typing import Any
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_SOURCE_ROOT = (
    "/mnt/ddn/zizhong/study/PhysMoDPO/metrcis/outputs/"
    "both_global_test279_metric_tracker_inputs_minimal"
)
DEFAULT_TRACKING_ROOT = (
    "/mnt/ddn/hongjie/humanoid/outputs/"
    "sonic_both_global_test279_metric_tracker_inputs_minimal_"
    "deploy_plan_b_20k_standardized_eval_8gpu"
)
DEFAULT_BASELINE_SOURCE_ROOT = (
    "/mnt/ddn/zizhong/study/PhysMoDPO/metrcis/outputs/"
    "base_e639_deploy_tracker_test279/inference/step_000000"
)
DEFAULT_BASELINE_TRACKING_ROOT = (
    "/mnt/ddn/hongjie/humanoid/outputs/"
    "sonic_base_e639_deploy_tracker_test279_step_000000_"
    "deploy_plan_b_20k_standardized_eval_1gpu"
)
DEFAULT_OUTPUT_DIRECTORY = (
    "/mnt/ddn/hongjie/humanoid/outputs/"
    "both_global_reward_test279_deploy_plan_b_20k_"
    "combined_plot_bundle_20260827"
)
BASELINE_LABEL = "Base model (pre-post-train)"

SOURCE_TRACKER_FIELDS = {
    "joint_pos",
    "root_pos_w",
    "root_quat_w",
    "body_pos_w",
    "sample_axis",
}
TRACKED_MOTION_FIELDS = {
    "joint_pos",
    "root_pos_w",
    "root_quat_w",
    "body_pos_w",
    "is_success",
}
TRACKED_MOTION_FILE_PATTERN = re.compile(
    r"^condition_\d+__condition_(\d{6})__tracked_30fps\.npz$"
)
CHUNK_DIRECTORY_PATTERN = re.compile(r"^chunk_(\d{6})_(\d{6})$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--tracking-root", default=DEFAULT_TRACKING_ROOT)
    parser.add_argument("--baseline-source-root", default=DEFAULT_BASELINE_SOURCE_ROOT)
    parser.add_argument(
        "--baseline-tracking-root", default=DEFAULT_BASELINE_TRACKING_ROOT
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--worker-chunksize", type=int, default=8)
    return parser.parse_args()


def canonical_plot_run_name(source_run_name: str) -> str:
    """Merge explicitly named late-step sweeps into their base experiment."""

    return source_run_name.split("_steps_", maxsplit=1)[0]


def read_numpy_array_headers_from_npz(
    npz_path: str,
) -> dict[str, tuple[tuple[int, ...], bool, np.dtype]]:
    """Read every NPY header without decompressing the array payloads."""

    headers: dict[str, tuple[tuple[int, ...], bool, np.dtype]] = {}
    with zipfile.ZipFile(npz_path, "r") as archive:
        for member_name in sorted(archive.namelist()):
            if not member_name.endswith(".npy"):
                raise ValueError(f"Unexpected non-NPY member in {npz_path}: {member_name}")
            array_name = member_name.removesuffix(".npy")
            with archive.open(member_name, "r") as array_file:
                numpy_format_version = np.lib.format.read_magic(array_file)
                if numpy_format_version == (1, 0):
                    header = np.lib.format.read_array_header_1_0(array_file)
                elif numpy_format_version in {(2, 0), (3, 0)}:
                    header = np.lib.format.read_array_header_2_0(array_file)
                else:
                    raise ValueError(
                        f"Unsupported NPY version {numpy_format_version} in {npz_path}"
                    )
            headers[array_name] = header
    return headers


def validate_npz_headers(
    npz_path: str,
    expected_shapes_and_dtypes: dict[str, tuple[tuple[int, ...], np.dtype]],
) -> None:
    headers = read_numpy_array_headers_from_npz(npz_path)
    if set(headers) != set(expected_shapes_and_dtypes):
        raise ValueError(
            f"Unexpected fields in {npz_path}: found={sorted(headers)}, "
            f"expected={sorted(expected_shapes_and_dtypes)}"
        )
    for field_name, (expected_shape, expected_dtype) in (
        expected_shapes_and_dtypes.items()
    ):
        shape, is_fortran_ordered, dtype = headers[field_name]
        if shape != expected_shape or dtype != expected_dtype:
            raise ValueError(
                f"Unexpected {field_name} header in {npz_path}: "
                f"shape={shape}, dtype={dtype}; expected "
                f"shape={expected_shape}, dtype={expected_dtype}"
            )
        if is_fortran_ordered:
            raise ValueError(f"Fortran-ordered {field_name} is unsupported: {npz_path}")


def pa_mpjpe(
    prediction: np.ndarray,
    target: np.ndarray,
    chunk_size: int = 8192,
) -> float:
    """Compute project-standard per-frame similarity-aligned MPJPE in meters."""

    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError(
            f"PA-MPJPE expects matching (N, J, 3), got "
            f"{prediction.shape} and {target.shape}"
        )
    if prediction.shape[-1] != 3 or chunk_size <= 0:
        raise ValueError("Invalid PA-MPJPE coordinate shape or chunk size")

    error_sum = 0.0
    frame_count = 0
    for chunk_start in range(0, len(prediction), chunk_size):
        predicted = prediction[chunk_start : chunk_start + chunk_size]
        expected = target[chunk_start : chunk_start + chunk_size]
        predicted_mean = predicted.mean(axis=1, keepdims=True)
        expected_mean = expected.mean(axis=1, keepdims=True)
        predicted_zero = predicted - predicted_mean
        expected_zero = expected - expected_mean
        covariance = np.swapaxes(predicted_zero, 1, 2) @ expected_zero
        left_singular_vectors, singular_values, right_singular_vectors_t = (
            np.linalg.svd(covariance)
        )
        rotation_uncorrected = (
            np.swapaxes(right_singular_vectors_t, 1, 2)
            @ np.swapaxes(left_singular_vectors, 1, 2)
        )
        determinant_signs = np.sign(np.linalg.det(rotation_uncorrected))
        determinant_signs[determinant_signs == 0.0] = 1.0
        determinant_correction = np.broadcast_to(
            np.eye(3), covariance.shape
        ).copy()
        determinant_correction[:, -1, -1] = determinant_signs
        rotation = (
            np.swapaxes(right_singular_vectors_t, 1, 2)
            @ determinant_correction
            @ np.swapaxes(left_singular_vectors, 1, 2)
        )
        predicted_variance = np.sum(
            predicted_zero * predicted_zero, axis=(1, 2)
        )
        scale = (
            singular_values[:, 0]
            + singular_values[:, 1]
            + singular_values[:, 2] * determinant_signs
        ) / np.maximum(predicted_variance, 1.0e-12)
        aligned_prediction = (
            scale[:, None, None]
            * np.swapaxes(
                rotation @ np.swapaxes(predicted_zero, 1, 2), 1, 2
            )
            + expected_mean
        )
        frame_errors = np.linalg.norm(
            aligned_prediction - expected, axis=-1
        ).mean(axis=-1)
        error_sum += float(frame_errors.sum())
        frame_count += len(frame_errors)
    if frame_count == 0:
        raise ValueError("Cannot compute PA-MPJPE for zero frames")
    return error_sum / frame_count


def compute_condition_metrics(task: dict[str, Any]) -> dict[str, Any]:
    """Validate and evaluate one condition; failures are returned to the parent."""

    condition_index = int(task["condition_index"])
    try:
        sample_count = int(task["sample_count"])
        frame_count = int(task["frames"])
        source_npz_path = str(task["source_npz_path"])
        tracked_npz_path = str(task["tracked_npz_path"])
        source_shapes_and_dtypes = {
            "joint_pos": ((sample_count, frame_count, 29), np.dtype(np.float32)),
            "root_pos_w": ((sample_count, frame_count, 3), np.dtype(np.float32)),
            "root_quat_w": ((sample_count, frame_count, 4), np.dtype(np.float32)),
            "body_pos_w": ((sample_count, frame_count, 30, 3), np.dtype(np.float32)),
            "sample_axis": ((), np.dtype(np.int32)),
        }
        tracked_shapes_and_dtypes = {
            "joint_pos": ((sample_count, frame_count, 29), np.dtype(np.float32)),
            "root_pos_w": ((sample_count, frame_count, 3), np.dtype(np.float32)),
            "root_quat_w": ((sample_count, frame_count, 4), np.dtype(np.float32)),
            "body_pos_w": ((sample_count, frame_count, 30, 3), np.dtype(np.float32)),
            "is_success": ((sample_count,), np.dtype(np.bool_)),
        }
        validate_npz_headers(source_npz_path, source_shapes_and_dtypes)
        validate_npz_headers(tracked_npz_path, tracked_shapes_and_dtypes)

        with np.load(source_npz_path, allow_pickle=False) as source_payload:
            if int(np.asarray(source_payload["sample_axis"]).reshape(())) != 0:
                raise ValueError(f"sample_axis is not zero: {source_npz_path}")
            source_root_positions_w = np.asarray(
                source_payload["root_pos_w"], dtype=np.float64
            )  # (S, T, 3) float64 CPU
            source_body_positions_w = np.asarray(
                source_payload["body_pos_w"], dtype=np.float64
            )  # (S, T, 30, 3) float64 CPU
        with np.load(tracked_npz_path, allow_pickle=False) as tracked_payload:
            tracked_root_positions_w = np.asarray(
                tracked_payload["root_pos_w"], dtype=np.float64
            )  # (S, T, 3) float64 CPU
            tracked_body_positions_w = np.asarray(
                tracked_payload["body_pos_w"], dtype=np.float64
            )  # (S, T, 30, 3) float64 CPU
            is_success = np.asarray(
                tracked_payload["is_success"], dtype=bool
            )  # (S,) bool CPU
        source_metric_arrays = {
            "root_pos_w": source_root_positions_w,
            "body_pos_w": source_body_positions_w,
        }
        tracked_metric_arrays = {
            "root_pos_w": tracked_root_positions_w,
            "body_pos_w": tracked_body_positions_w,
        }
        for field_name, array in source_metric_arrays.items():
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite source {field_name}: {source_npz_path}")
        for field_name, array in tracked_metric_arrays.items():
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite tracked {field_name}: {tracked_npz_path}")

        source_root_relative_body_positions = (
            source_body_positions_w - source_root_positions_w[:, :, None, :]
        )  # (S, T, 30, 3) float64 CPU
        tracked_root_relative_body_positions = (
            tracked_body_positions_w - tracked_root_positions_w[:, :, None, :]
        )  # (S, T, 30, 3) float64 CPU
        mpjpe_mm = float(
            np.linalg.norm(
                tracked_root_relative_body_positions
                - source_root_relative_body_positions,
                axis=-1,
            ).mean()
            * 1000.0
        )
        pa_mpjpe_mm = float(
            pa_mpjpe(
                tracked_body_positions_w.reshape(-1, 30, 3),
                source_body_positions_w.reshape(-1, 30, 3),
            )
            * 1000.0
        )
        return {
            "condition_index": condition_index,
            "family": task["family"],
            "source_run": task["source_run"],
            "plot_run": task["plot_run"],
            "step": int(task["step"]),
            "test_condition_index": int(task["test_condition_index"]),
            "source_condition_index": int(task["source_condition_index"]),
            "video_id": task["video_id"],
            "category": task["category"],
            "frames": frame_count,
            "sample_count": sample_count,
            "success_count": int(is_success.sum()),
            "success_rate_percent": float(is_success.mean() * 100.0),
            "mpjpe_mm": mpjpe_mm,
            "pa_mpjpe_mm": pa_mpjpe_mm,
            "chunk_name": task["chunk_name"],
            "error": "",
        }
    except Exception:
        return {
            "condition_index": condition_index,
            "error": traceback.format_exc(),
        }


def atomic_csv_dump(output_path: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty CSV: {output_path}")
    temporary_output_path = output_path + ".tmp"
    with open(
        temporary_output_path, "w", newline="", encoding="utf-8"
    ) as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_output_path, output_path)


def atomic_json_dump(output_path: str, value: Any) -> None:
    temporary_output_path = output_path + ".tmp"
    with open(temporary_output_path, "w", encoding="utf-8") as output_file:
        json.dump(value, output_file, indent=2, ensure_ascii=False)
        output_file.write("\n")
    os.replace(temporary_output_path, output_path)


def atomic_text_dump(output_path: str, value: str) -> None:
    temporary_output_path = output_path + ".tmp"
    with open(temporary_output_path, "w", encoding="utf-8") as output_file:
        output_file.write(value)
    os.replace(temporary_output_path, output_path)


def build_tracked_motion_path_map(tracking_root: str) -> dict[int, str]:
    tracked_motion_paths = sorted(
        glob.glob(
            os.path.join(
                tracking_root,
                "chunk_*",
                "tracked_motion_30fps",
                "**",
                "*.npz",
            ),
            recursive=True,
        )
    )
    paths_by_condition_index: dict[int, str] = {}
    for tracked_motion_path in tracked_motion_paths:
        match = TRACKED_MOTION_FILE_PATTERN.fullmatch(
            os.path.basename(tracked_motion_path)
        )
        if match is None:
            raise ValueError(f"Unexpected tracked-motion filename: {tracked_motion_path}")
        condition_index = int(match.group(1))
        if condition_index in paths_by_condition_index:
            raise ValueError(f"Duplicate tracked condition index: {condition_index}")
        paths_by_condition_index[condition_index] = tracked_motion_path
    return paths_by_condition_index


def read_and_validate_chunk_records(
    tracking_root: str,
    expected_condition_count: int,
    samples_per_condition: int,
) -> tuple[dict[str, dict[str, Any]], str, str]:
    chunk_directories = sorted(glob.glob(os.path.join(tracking_root, "chunk_*")))
    if not chunk_directories:
        raise FileNotFoundError(f"No chunk directories found under {tracking_root}")

    temporary_paths = sorted(
        glob.glob(os.path.join(tracking_root, "**", "*.tmp*"), recursive=True)
    )
    if temporary_paths:
        raise ValueError(f"Found incomplete temporary outputs: {temporary_paths[:10]}")
    log_paths = sorted(
        glob.glob(os.path.join(tracking_root, "**", "*.log"), recursive=True)
    )
    nonempty_log_paths = [
        log_path for log_path in log_paths if os.path.getsize(log_path) > 0
    ]
    if nonempty_log_paths:
        raise ValueError(f"Found non-empty tracking logs: {nonempty_log_paths[:10]}")

    chunk_records: dict[str, dict[str, Any]] = {}
    checkpoint_paths: set[str] = set()
    failure_conditions: set[str] = set()
    expected_next_condition_index = 0
    for chunk_directory in chunk_directories:
        chunk_name = os.path.basename(chunk_directory)
        match = CHUNK_DIRECTORY_PATTERN.fullmatch(chunk_name)
        if match is None:
            raise ValueError(f"Unexpected chunk directory: {chunk_directory}")
        condition_start, condition_end = (int(value) for value in match.groups())
        if condition_start != expected_next_condition_index:
            raise ValueError(
                f"Non-contiguous chunk range at {chunk_name}: expected start "
                f"{expected_next_condition_index}, found {condition_start}"
            )
        expected_next_condition_index = condition_end

        manifest_path = os.path.join(
            chunk_directory, "direct_npz_motion_manifest.json"
        )
        completion_path = os.path.join(
            chunk_directory, "motion_tracking_complete.json"
        )
        metrics_path = os.path.join(chunk_directory, "metrics", "metrics_eval.json")
        for required_path in (manifest_path, completion_path, metrics_path):
            if not os.path.isfile(required_path):
                raise FileNotFoundError(required_path)
        with open(manifest_path, encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
        with open(completion_path, encoding="utf-8") as completion_file:
            completion = json.load(completion_file)
        expected_chunk_condition_count = condition_end - condition_start
        expected_chunk_motion_count = (
            expected_chunk_condition_count * samples_per_condition
        )
        if int(manifest["condition_count"]) != expected_chunk_condition_count:
            raise ValueError(f"Manifest condition count mismatch: {manifest_path}")
        if int(manifest["motion_count"]) != expected_chunk_motion_count:
            raise ValueError(f"Manifest motion count mismatch: {manifest_path}")
        if int(completion["condition_count"]) != expected_chunk_condition_count:
            raise ValueError(f"Completion condition count mismatch: {completion_path}")
        if int(completion["motion_count"]) != expected_chunk_motion_count:
            raise ValueError(f"Completion motion count mismatch: {completion_path}")
        checkpoint_paths.add(str(completion["checkpoint"]))
        failure_conditions.add(
            str(completion["full_rollout_tracking_failure_condition"])
        )
        chunk_records[chunk_name] = {
            "condition_start": condition_start,
            "condition_end": condition_end,
            "condition_count": expected_chunk_condition_count,
            "motion_count": expected_chunk_motion_count,
            "metrics_path": metrics_path,
        }

    if expected_next_condition_index != expected_condition_count:
        raise ValueError(
            f"Chunk ranges end at {expected_next_condition_index}, expected "
            f"{expected_condition_count}"
        )
    if len(checkpoint_paths) != 1:
        raise ValueError(f"Multiple tracking checkpoints found: {checkpoint_paths}")
    if failure_conditions != {"standardized_eval"}:
        raise ValueError(f"Unexpected tracking failure conditions: {failure_conditions}")
    return chunk_records, checkpoint_paths.pop(), failure_conditions.pop()


def summarize_checkpoint_metrics(
    per_condition_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped_rows: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for row in per_condition_rows:
        identity = (str(row["family"]), str(row["plot_run"]), int(row["step"]))
        grouped_rows.setdefault(identity, []).append(row)

    checkpoint_rows: list[dict[str, Any]] = []
    for (family, plot_run, step), rows in sorted(grouped_rows.items()):
        rows.sort(key=lambda row: int(row["test_condition_index"]))
        test_condition_indices = [
            int(row["test_condition_index"]) for row in rows
        ]
        if test_condition_indices != list(range(279)):
            raise ValueError(
                f"Expected test condition indices 0..278 for "
                f"{family}/{plot_run}/step={step}, found "
                f"{test_condition_indices[:10]}..."
            )
        source_run_names = sorted({str(row["source_run"]) for row in rows})
        sample_count = int(sum(int(row["sample_count"]) for row in rows))
        success_count = int(sum(int(row["success_count"]) for row in rows))
        checkpoint_rows.append(
            {
                "family": family,
                "run": plot_run,
                "source_runs": ";".join(source_run_names),
                "step": step,
                "condition_count": len(rows),
                "rollout_count": sample_count,
                "success_count": success_count,
                "success_rate_percent": success_count / sample_count * 100.0,
                "mpjpe_mm": float(
                    np.mean([float(row["mpjpe_mm"]) for row in rows])
                ),
                "pa_mpjpe_mm": float(
                    np.mean([float(row["pa_mpjpe_mm"]) for row in rows])
                ),
            }
        )
    return checkpoint_rows


def summarize_family_metrics(
    per_condition_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows_by_family: dict[str, list[dict[str, Any]]] = {}
    for row in per_condition_rows:
        rows_by_family.setdefault(str(row["family"]), []).append(row)
    family_rows: list[dict[str, Any]] = []
    for family, rows in sorted(rows_by_family.items()):
        sample_count = int(sum(int(row["sample_count"]) for row in rows))
        success_count = int(sum(int(row["success_count"]) for row in rows))
        family_rows.append(
            {
                "family": family,
                "condition_count": len(rows),
                "rollout_count": sample_count,
                "success_count": success_count,
                "success_rate_percent": success_count / sample_count * 100.0,
                "mpjpe_mm": float(
                    np.mean([float(row["mpjpe_mm"]) for row in rows])
                ),
                "pa_mpjpe_mm": float(
                    np.mean([float(row["pa_mpjpe_mm"]) for row in rows])
                ),
            }
        )
    return family_rows


def validate_chunk_metric_consistency(
    chunk_records: dict[str, dict[str, Any]],
    per_condition_rows: list[dict[str, Any]],
) -> None:
    success_count_by_chunk: dict[str, int] = {}
    condition_count_by_chunk: dict[str, int] = {}
    for row in per_condition_rows:
        chunk_name = str(row["chunk_name"])
        success_count_by_chunk[chunk_name] = (
            success_count_by_chunk.get(chunk_name, 0) + int(row["success_count"])
        )
        condition_count_by_chunk[chunk_name] = (
            condition_count_by_chunk.get(chunk_name, 0) + 1
        )

    for chunk_name, chunk_record in chunk_records.items():
        if condition_count_by_chunk.get(chunk_name, 0) != int(
            chunk_record["condition_count"]
        ):
            raise ValueError(f"Exported condition count mismatch for {chunk_name}")
        with open(chunk_record["metrics_path"], encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)
        expected_success_count = int(
            round(
                float(metrics["eval/success/success_rate"])
                * int(chunk_record["motion_count"])
            )
        )
        actual_success_count = success_count_by_chunk.get(chunk_name, 0)
        if actual_success_count != expected_success_count:
            raise ValueError(
                f"Success mismatch for {chunk_name}: exported={actual_success_count}, "
                f"metrics={expected_success_count}"
            )
        if len(metrics["failed_keys"]) != (
            int(chunk_record["motion_count"]) - actual_success_count
        ):
            raise ValueError(f"failed_keys count mismatch for {chunk_name}")
        if metrics.get("full_rollout_tracking_failure_condition") != "standardized_eval":
            raise ValueError(f"Unexpected metric condition for {chunk_name}")


def save_combined_plot(
    output_path: str,
    run_name: str,
    checkpoint_rows: list[dict[str, Any]],
    baseline_metrics: dict[str, Any],
) -> None:
    checkpoint_rows.sort(key=lambda row: int(row["step"]))
    steps = np.asarray(
        [int(row["step"]) for row in checkpoint_rows], dtype=np.int64
    )  # (K,) int64 CPU
    success_rates = np.asarray(
        [float(row["success_rate_percent"]) for row in checkpoint_rows],
        dtype=np.float64,
    )  # (K,) float64 CPU
    mpjpe_values_mm = np.asarray(
        [float(row["mpjpe_mm"]) for row in checkpoint_rows], dtype=np.float64
    )  # (K,) float64 CPU
    pa_mpjpe_values_mm = np.asarray(
        [float(row["pa_mpjpe_mm"]) for row in checkpoint_rows], dtype=np.float64
    )  # (K,) float64 CPU

    figure, axes = plt.subplots(3, 1, figsize=(11.5, 12.0), sharex=True)
    plot_specs = (
        (
            success_rates,
            "Success rate (%)",
            "#59A14F",
            float(baseline_metrics["success_rate_percent"]),
            "%",
        ),
        (
            mpjpe_values_mm,
            "Root-translation-aligned MPJPE (mm)",
            "#E15759",
            float(baseline_metrics["mpjpe_mm"]),
            "mm",
        ),
        (
            pa_mpjpe_values_mm,
            "PA-MPJPE (mm)",
            "#4C78A8",
            float(baseline_metrics["pa_mpjpe_mm"]),
            "mm",
        ),
    )
    for axis, (values, ylabel, color, baseline_value, baseline_unit) in zip(
        axes, plot_specs, strict=True
    ):
        axis.plot(steps, values, marker="o", linewidth=2.2, color=color)
        axis.axhline(
            baseline_value,
            color="#333333",
            linestyle="--",
            linewidth=1.8,
            label=(
                f"{BASELINE_LABEL}: {baseline_value:.2f} {baseline_unit}"
            ),
        )
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.28)
        axis.legend(loc="best", framealpha=0.9)
    axes[0].set_title(
        f"{run_name}: SONIC Plan B 20k deploy tracking — test279"
    )
    axes[-1].set_xlabel("DPO training step")
    axes[-1].set_xticks(steps)
    axes[-1].tick_params(axis="x", rotation=45)
    figure.tight_layout()
    temporary_output_path = output_path + ".tmp"
    figure.savefig(temporary_output_path, dpi=220, format="png")
    plt.close(figure)
    os.replace(temporary_output_path, output_path)


def main() -> None:
    args = parse_args()
    if args.workers <= 0 or args.worker_chunksize <= 0:
        raise ValueError("--workers and --worker-chunksize must be positive")
    source_root = os.path.abspath(os.path.expanduser(args.source_root))
    tracking_root = os.path.abspath(os.path.expanduser(args.tracking_root))
    baseline_source_root = os.path.abspath(
        os.path.expanduser(args.baseline_source_root)
    )
    baseline_tracking_root = os.path.abspath(
        os.path.expanduser(args.baseline_tracking_root)
    )
    output_directory = os.path.abspath(os.path.expanduser(args.output_dir))
    for required_directory in (
        source_root,
        tracking_root,
        baseline_source_root,
        baseline_tracking_root,
    ):
        if not os.path.isdir(required_directory):
            raise NotADirectoryError(required_directory)
    os.makedirs(output_directory, exist_ok=True)

    source_manifest_path = os.path.join(source_root, "manifest.json")
    condition_mapping_path = os.path.join(source_root, "condition_mapping.csv")
    with open(source_manifest_path, encoding="utf-8") as manifest_file:
        source_manifest = json.load(manifest_file)
    with open(
        condition_mapping_path, newline="", encoding="utf-8"
    ) as mapping_file:
        mapping_rows = list(csv.DictReader(mapping_file))
    expected_condition_count = int(source_manifest["condition_count"])
    samples_per_condition = int(source_manifest["candidates_per_condition"])
    if len(mapping_rows) != expected_condition_count:
        raise ValueError(
            f"Mapping contains {len(mapping_rows)} conditions, expected "
            f"{expected_condition_count}"
        )
    mapping_condition_indices = [
        int(row["condition_index"]) for row in mapping_rows
    ]
    if mapping_condition_indices != list(range(expected_condition_count)):
        raise ValueError("condition_mapping.csv indices are not contiguous and ordered")
    if any(int(row["samples_per_condition"]) != samples_per_condition for row in mapping_rows):
        raise ValueError("Inconsistent samples_per_condition in condition mapping")
    if any(float(row["fps"]) != 30.0 for row in mapping_rows):
        raise ValueError("Expected every condition to use 30 FPS")

    test_condition_metadata: dict[int, tuple[int, str, str, int]] = {}
    for mapping_row in mapping_rows:
        test_condition_index = int(mapping_row["test_condition_index"])
        condition_metadata = (
            int(mapping_row["source_condition_index"]),
            str(mapping_row["video_id"]),
            str(mapping_row["category"]),
            int(mapping_row["frames"]),
        )
        previous_metadata = test_condition_metadata.setdefault(
            test_condition_index, condition_metadata
        )
        if previous_metadata != condition_metadata:
            raise ValueError(
                f"Inconsistent test condition {test_condition_index}: "
                f"{previous_metadata} vs {condition_metadata}"
            )
    if set(test_condition_metadata) != set(range(279)):
        raise ValueError("The consolidated sweep does not contain test279")

    baseline_manifest_path = os.path.join(baseline_source_root, "manifest.json")
    with open(baseline_manifest_path, encoding="utf-8") as baseline_manifest_file:
        baseline_manifest = json.load(baseline_manifest_file)
    if baseline_manifest.get("format") != "test279_checkpoint_tracker_inputs_v1":
        raise ValueError(f"Unexpected baseline format: {baseline_manifest_path}")
    baseline_condition_records = list(baseline_manifest["conditions"])
    baseline_condition_count = int(baseline_manifest["condition_count"])
    baseline_samples_per_condition = int(
        baseline_manifest["samples_per_condition"]
    )
    if (
        baseline_condition_count != 279
        or len(baseline_condition_records) != baseline_condition_count
        or baseline_samples_per_condition != samples_per_condition
    ):
        raise ValueError(f"Unexpected baseline dimensions: {baseline_manifest_path}")
    for expected_index, baseline_condition_record in enumerate(
        baseline_condition_records
    ):
        if int(baseline_condition_record["condition_index"]) != expected_index:
            raise ValueError(
                f"Unexpected baseline condition index at position {expected_index}"
            )
        baseline_condition_metadata = (
            int(baseline_condition_record["source_condition_index"]),
            str(baseline_condition_record["video_id"]),
            str(baseline_condition_record["category"]),
            int(baseline_condition_record["frames"]),
        )
        if baseline_condition_metadata != test_condition_metadata[expected_index]:
            raise ValueError(
                f"Baseline test condition {expected_index} differs from sweep: "
                f"{baseline_condition_metadata} vs "
                f"{test_condition_metadata[expected_index]}"
            )
        if float(baseline_condition_record["fps"]) != 30.0:
            raise ValueError(f"Baseline condition {expected_index} is not 30 FPS")

    chunk_records, checkpoint_path, failure_condition = (
        read_and_validate_chunk_records(
            tracking_root=tracking_root,
            expected_condition_count=expected_condition_count,
            samples_per_condition=samples_per_condition,
        )
    )
    tracked_paths_by_condition_index = build_tracked_motion_path_map(tracking_root)
    expected_condition_indices = set(range(expected_condition_count))
    if set(tracked_paths_by_condition_index) != expected_condition_indices:
        missing_indices = sorted(
            expected_condition_indices - set(tracked_paths_by_condition_index)
        )
        extra_indices = sorted(
            set(tracked_paths_by_condition_index) - expected_condition_indices
        )
        raise ValueError(
            f"Tracked condition mismatch: missing={missing_indices[:20]}, "
            f"extra={extra_indices[:20]}"
        )

    (
        baseline_chunk_records,
        baseline_checkpoint_path,
        baseline_failure_condition,
    ) = read_and_validate_chunk_records(
        tracking_root=baseline_tracking_root,
        expected_condition_count=baseline_condition_count,
        samples_per_condition=baseline_samples_per_condition,
    )
    if baseline_checkpoint_path != checkpoint_path:
        raise ValueError(
            f"Baseline and sweep use different tracking checkpoints: "
            f"{baseline_checkpoint_path} vs {checkpoint_path}"
        )
    if baseline_failure_condition != failure_condition:
        raise ValueError(
            f"Baseline and sweep use different failure conditions: "
            f"{baseline_failure_condition} vs {failure_condition}"
        )
    baseline_tracked_paths_by_condition_index = build_tracked_motion_path_map(
        baseline_tracking_root
    )
    baseline_expected_condition_indices = set(range(baseline_condition_count))
    if (
        set(baseline_tracked_paths_by_condition_index)
        != baseline_expected_condition_indices
    ):
        raise ValueError("Baseline tracked condition indices are incomplete")

    tasks: list[dict[str, Any]] = []
    for mapping_row in mapping_rows:
        condition_index = int(mapping_row["condition_index"])
        tracked_npz_path = tracked_paths_by_condition_index[condition_index]
        chunk_name = os.path.basename(
            os.path.dirname(os.path.dirname(os.path.dirname(tracked_npz_path)))
        )
        source_run_name = str(mapping_row["run"])
        tasks.append(
            {
                "condition_index": condition_index,
                "family": mapping_row["family"],
                "source_run": source_run_name,
                "plot_run": canonical_plot_run_name(source_run_name),
                "step": int(mapping_row["step"]),
                "test_condition_index": int(mapping_row["test_condition_index"]),
                "source_condition_index": int(mapping_row["source_condition_index"]),
                "video_id": mapping_row["video_id"],
                "category": mapping_row["category"],
                "frames": int(mapping_row["frames"]),
                "sample_count": int(mapping_row["samples_per_condition"]),
                "source_npz_path": os.path.join(
                    source_root, mapping_row["output_npz"]
                ),
                "tracked_npz_path": tracked_npz_path,
                "chunk_name": chunk_name,
            }
        )

    baseline_tasks: list[dict[str, Any]] = []
    for baseline_condition_record in baseline_condition_records:
        condition_index = int(baseline_condition_record["condition_index"])
        tracked_npz_path = baseline_tracked_paths_by_condition_index[
            condition_index
        ]
        chunk_name = os.path.basename(
            os.path.dirname(os.path.dirname(os.path.dirname(tracked_npz_path)))
        )
        baseline_tasks.append(
            {
                "condition_index": condition_index,
                "family": "base",
                "source_run": "base_e639",
                "plot_run": "base_e639",
                "step": 0,
                "test_condition_index": condition_index,
                "source_condition_index": int(
                    baseline_condition_record["source_condition_index"]
                ),
                "video_id": baseline_condition_record["video_id"],
                "category": baseline_condition_record["category"],
                "frames": int(baseline_condition_record["frames"]),
                "sample_count": baseline_samples_per_condition,
                "source_npz_path": os.path.join(
                    baseline_source_root, baseline_condition_record["path"]
                ),
                "tracked_npz_path": tracked_npz_path,
                "chunk_name": chunk_name,
            }
        )

    error_log_path = os.path.join(output_directory, "metric_errors.log")
    per_condition_rows: list[dict[str, Any]] = []
    baseline_condition_rows: list[dict[str, Any]] = []
    error_count = 0
    start_time = time.monotonic()
    with open(
        error_log_path, "w", encoding="utf-8", buffering=1
    ) as error_log_file:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            result_iterator = executor.map(
                compute_condition_metrics,
                tasks,
                chunksize=args.worker_chunksize,
            )
            for completed_count, result in enumerate(result_iterator, start=1):
                if result["error"]:
                    error_count += 1
                    error_log_file.write(
                        f"CONDITION {result['condition_index']:06d}\n"
                        f"{result['error']}\n"
                    )
                    error_log_file.flush()
                else:
                    result.pop("error")
                    per_condition_rows.append(result)
                if completed_count % 1000 == 0 or completed_count == len(tasks):
                    elapsed_seconds = time.monotonic() - start_time
                    rate = completed_count / max(elapsed_seconds, 1.0e-9)
                    remaining_seconds = (len(tasks) - completed_count) / max(
                        rate, 1.0e-9
                    )
                    print(
                        f"[metric] {completed_count}/{len(tasks)} conditions; "
                        f"errors={error_count}; rate={rate:.1f}/s; "
                        f"eta={remaining_seconds / 60.0:.1f} min",
                        flush=True,
                    )
        for baseline_task in baseline_tasks:
            result = compute_condition_metrics(baseline_task)
            if result["error"]:
                error_count += 1
                error_log_file.write(
                    f"BASELINE CONDITION {result['condition_index']:06d}\n"
                    f"{result['error']}\n"
                )
                error_log_file.flush()
            else:
                result.pop("error")
                baseline_condition_rows.append(result)
        print(
            f"[baseline] {len(baseline_condition_rows)}/{len(baseline_tasks)} "
            f"conditions; total_errors={error_count}",
            flush=True,
        )
    if error_count > 0:
        raise RuntimeError(
            f"Metric computation failed for {error_count} conditions; "
            f"see {error_log_path}"
        )

    per_condition_rows.sort(key=lambda row: int(row["condition_index"]))
    if len(per_condition_rows) != expected_condition_count:
        raise ValueError(
            f"Computed {len(per_condition_rows)} conditions, expected "
            f"{expected_condition_count}"
        )
    validate_chunk_metric_consistency(chunk_records, per_condition_rows)
    baseline_condition_rows.sort(key=lambda row: int(row["condition_index"]))
    if len(baseline_condition_rows) != baseline_condition_count:
        raise ValueError(
            f"Computed {len(baseline_condition_rows)} baseline conditions, "
            f"expected {baseline_condition_count}"
        )
    validate_chunk_metric_consistency(
        baseline_chunk_records, baseline_condition_rows
    )
    baseline_rollout_count = int(
        sum(int(row["sample_count"]) for row in baseline_condition_rows)
    )
    baseline_success_count = int(
        sum(int(row["success_count"]) for row in baseline_condition_rows)
    )
    baseline_metrics = {
        "label": BASELINE_LABEL,
        "source_model_checkpoint": str(baseline_manifest["checkpoint"]),
        "tracking_checkpoint": baseline_checkpoint_path,
        "tracking_failure_condition": baseline_failure_condition,
        "condition_count": len(baseline_condition_rows),
        "rollout_count": baseline_rollout_count,
        "success_count": baseline_success_count,
        "success_rate_percent": (
            baseline_success_count / baseline_rollout_count * 100.0
        ),
        "mpjpe_mm": float(
            np.mean(
                [float(row["mpjpe_mm"]) for row in baseline_condition_rows]
            )
        ),
        "pa_mpjpe_mm": float(
            np.mean(
                [float(row["pa_mpjpe_mm"]) for row in baseline_condition_rows]
            )
        ),
    }
    checkpoint_rows = summarize_checkpoint_metrics(per_condition_rows)
    family_rows = summarize_family_metrics(per_condition_rows)

    per_condition_csv_rows = [
        {key: value for key, value in row.items() if key != "chunk_name"}
        for row in per_condition_rows
    ]
    atomic_csv_dump(
        os.path.join(output_directory, "per_condition_tracking_metrics.csv"),
        per_condition_csv_rows,
    )
    atomic_csv_dump(
        os.path.join(output_directory, "checkpoint_tracking_metrics.csv"),
        checkpoint_rows,
    )
    atomic_csv_dump(
        os.path.join(output_directory, "family_tracking_metrics.csv"),
        family_rows,
    )
    atomic_csv_dump(
        os.path.join(
            output_directory, "base_model_per_condition_tracking_metrics.csv"
        ),
        [
            {key: value for key, value in row.items() if key != "chunk_name"}
            for row in baseline_condition_rows
        ],
    )
    atomic_csv_dump(
        os.path.join(output_directory, "base_model_tracking_metrics.csv"),
        [baseline_metrics],
    )

    checkpoint_rows_by_run: dict[str, list[dict[str, Any]]] = {}
    for checkpoint_row in checkpoint_rows:
        checkpoint_rows_by_run.setdefault(
            str(checkpoint_row["run"]), []
        ).append(checkpoint_row)
    for run_name, run_checkpoint_rows in sorted(checkpoint_rows_by_run.items()):
        save_combined_plot(
            output_path=os.path.join(
                output_directory, f"{run_name}__deploy_metrics_vs_step.png"
            ),
            run_name=run_name,
            checkpoint_rows=run_checkpoint_rows,
            baseline_metrics=baseline_metrics,
        )

    total_rollout_count = int(
        sum(int(row["sample_count"]) for row in per_condition_rows)
    )
    total_success_count = int(
        sum(int(row["success_count"]) for row in per_condition_rows)
    )
    summary = {
        "format_version": 2,
        "source_root": source_root,
        "tracking_root": tracking_root,
        "baseline_source_root": baseline_source_root,
        "baseline_tracking_root": baseline_tracking_root,
        "tracking_checkpoint": checkpoint_path,
        "tracking_failure_condition": failure_condition,
        "chunk_count": len(chunk_records),
        "family_count": len(family_rows),
        "experiment_count": len(checkpoint_rows_by_run),
        "checkpoint_group_count": len(checkpoint_rows),
        "condition_count": len(per_condition_rows),
        "rollout_count": total_rollout_count,
        "success_count": total_success_count,
        "success_rate_percent": total_success_count / total_rollout_count * 100.0,
        "condition_mean_mpjpe_mm": float(
            np.mean([float(row["mpjpe_mm"]) for row in per_condition_rows])
        ),
        "condition_mean_pa_mpjpe_mm": float(
            np.mean([float(row["pa_mpjpe_mm"]) for row in per_condition_rows])
        ),
        "base_model_baseline": baseline_metrics,
        "figure_count": len(checkpoint_rows_by_run),
        "error_count": error_count,
    }
    atomic_json_dump(os.path.join(output_directory, "summary.json"), summary)
    readme = (
        "# Both/global test279 SONIC Plan B 20k tracking plots\n\n"
        "This bundle validates and summarizes the SONIC Plan B 20k deploy "
        "tracker rollouts for all consolidated both/global test279 checkpoint "
        "groups.\n\n"
        "## Protocol\n\n"
        "- Fixed test set: 279 videos.\n"
        "- Ten inference samples per video and checkpoint.\n"
        "- Tracking success uses `standardized_eval`.\n"
        "- MPJPE removes per-frame root translation from inference and tracked "
        "body positions while retaining their world-frame axes and global yaw.\n"
        "- PA-MPJPE uses per-frame similarity alignment.\n"
        "- Metrics are first averaged within each condition, then equally "
        "across the 279 conditions, matching `summarize_deploy_test279_sweep.py`.\n"
        "- The 74k/80k/90k/94k continuation is merged into the "
        "`both_t100_i100` curve.\n"
        "- Every panel includes a horizontal pre-post-train base e639 baseline "
        "evaluated with the same tracker, test279 set, and metric definitions.\n\n"
        "## Contents\n\n"
        f"- `{len(checkpoint_rows_by_run)}` combined metric PNGs, one per experiment.\n"
        "- `checkpoint_tracking_metrics.csv`: one row per plotted checkpoint.\n"
        "- `per_condition_tracking_metrics.csv`: authoritative condition mapping "
        "and metrics.\n"
        "- `family_tracking_metrics.csv`: both/global aggregate metrics.\n"
        "- `base_model_tracking_metrics.csv`: the plotted base baseline.\n"
        "- `base_model_per_condition_tracking_metrics.csv`: base metrics for "
        "each test video.\n"
        "- `summary.json`: validation and overall aggregate summary.\n"
        "- `metric_errors.log`: empty when all condition computations succeed.\n"
    )
    atomic_text_dump(os.path.join(output_directory, "README.md"), readme)
    print(
        f"[done] success={summary['success_rate_percent']:.2f}% "
        f"mpjpe={summary['condition_mean_mpjpe_mm']:.2f}mm "
        f"pa={summary['condition_mean_pa_mpjpe_mm']:.2f}mm "
        f"baseline_success={baseline_metrics['success_rate_percent']:.2f}% "
        f"baseline_mpjpe={baseline_metrics['mpjpe_mm']:.2f}mm "
        f"baseline_pa={baseline_metrics['pa_mpjpe_mm']:.2f}mm "
        f"figures={summary['figure_count']} output={output_directory}",
        flush=True,
    )


if __name__ == "__main__":
    main()
