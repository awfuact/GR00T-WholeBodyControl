#!/usr/bin/env python3
"""Relabel saved 30 Hz full rollouts with SONIC's original strict criteria.

This is a post-hoc approximation of the online 50 Hz failure flags. It preserves
the original tracked NPZ files and writes a new metrics JSON plus a compact label
sidecar for each completed chunk.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import traceback
from typing import Any

import numpy as np


SONIC_RELEASE_ORIGINAL_ANCHOR_HEIGHT_THRESHOLD_M = 0.15
SONIC_RELEASE_ORIGINAL_ANCHOR_ORIENTATION_SQUARED_THRESHOLD = 0.2
SONIC_RELEASE_ORIGINAL_END_EFFECTOR_HEIGHT_THRESHOLD_M = 0.15
SONIC_RELEASE_ORIGINAL_FOOT_POSITION_THRESHOLD_M = 0.2
SONIC_RELEASE_ORIGINAL_LOW_REFERENCE_ROOT_HEIGHT_M = 0.5
SONIC_RELEASE_ORIGINAL_LOW_MOTION_HEIGHT_THRESHOLD_M = 0.75
SONIC_REFERENCE_ROOT_HEIGHT_EMA_ALPHA_AT_50HZ = 0.1

# IsaacLab G1 30-body order from gear_sonic/envs/manager_env/robots/g1.py.
G1_END_EFFECTOR_BODY_INDICES = np.asarray([18, 19, 28, 29], dtype=np.int64)
G1_FOOT_BODY_INDICES = np.asarray([18, 19], dtype=np.int64)

TRACKED_MOTION_REQUIRED_FIELDS = (
    "joint_pos",
    "root_pos_w",
    "root_quat_w",
    "body_pos_w",
    "is_success",
)


def _load_json(json_path: str) -> dict[str, Any]:
    with open(json_path, encoding="utf-8") as json_file:
        return json.load(json_file)


def _atomic_json_dump(value: dict[str, Any], output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    temporary_output_path = output_path + ".tmp"
    with open(temporary_output_path, "w", encoding="utf-8") as output_file:
        json.dump(value, output_file, indent=2, ensure_ascii=False)
    os.replace(temporary_output_path, output_path)


def _quaternion_multiply_wxyz(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Multiply matching arrays of wxyz quaternions."""
    left_w, left_x, left_y, left_z = np.moveaxis(left, -1, 0)
    right_w, right_x, right_y, right_z = np.moveaxis(right, -1, 0)
    return np.stack(
        [
            left_w * right_w - left_x * right_x - left_y * right_y - left_z * right_z,
            left_w * right_x + left_x * right_w + left_y * right_z - left_z * right_y,
            left_w * right_y - left_x * right_z + left_y * right_w + left_z * right_x,
            left_w * right_z + left_x * right_y - left_y * right_x + left_z * right_w,
        ],
        axis=-1,
    )


def _sonic_heading_twist_from_quaternion_wxyz(quaternion: np.ndarray) -> np.ndarray:
    """Reproduce torch_transform.get_heading_q for wxyz quaternions."""
    w = quaternion[..., 0]
    z = quaternion[..., 3]
    return 2.0 * np.arctan2(z, w)


def _validate_quaternions(quaternion: np.ndarray, array_name: str) -> None:
    quaternion_norm_error = np.abs(np.linalg.norm(quaternion, axis=-1) - 1.0)
    maximum_norm_error = float(quaternion_norm_error.max())
    if maximum_norm_error > 1e-4:
        raise ValueError(
            f"{array_name} contains non-normalized quaternions: "
            f"max norm error={maximum_norm_error}"
        )


def _compute_running_reference_root_height_at_30hz(
    reference_root_height: np.ndarray,
    exported_fps: float,
) -> np.ndarray:
    """Approximate the command's 50 Hz root-height EMA on exported timestamps."""
    equivalent_alpha = 1.0 - (
        1.0 - SONIC_REFERENCE_ROOT_HEIGHT_EMA_ALPHA_AT_50HZ
    ) ** (50.0 / exported_fps)
    running_height = np.empty_like(reference_root_height)
    running_height[:, 0] = reference_root_height[:, 0]
    for frame_index in range(1, reference_root_height.shape[1]):
        running_height[:, frame_index] = (
            equivalent_alpha * reference_root_height[:, frame_index]
            + (1.0 - equivalent_alpha) * running_height[:, frame_index - 1]
        )
    return running_height


def _compute_aligned_reference_body_positions(
    reference_root_pos_w: np.ndarray,
    reference_root_quat_w: np.ndarray,
    reference_body_pos_w: np.ndarray,
    robot_root_pos_w: np.ndarray,
    robot_root_quat_w: np.ndarray,
) -> np.ndarray:
    """Reproduce TrackingCommand.body_pos_relative_w on exported timestamps."""
    inverse_reference_root_quat_w = reference_root_quat_w.copy()
    inverse_reference_root_quat_w[..., 1:] *= -1.0
    robot_to_reference_quat_w = _quaternion_multiply_wxyz(
        robot_root_quat_w,
        inverse_reference_root_quat_w,
    )
    relative_heading = _sonic_heading_twist_from_quaternion_wxyz(
        robot_to_reference_quat_w
    )
    heading_cosine = np.cos(relative_heading)
    heading_sine = np.sin(relative_heading)

    reference_body_offsets = (
        reference_body_pos_w - reference_root_pos_w[:, :, None, :]
    )  # (S, T, 30, 3) float64 CPU, meters
    aligned_body_offsets = reference_body_offsets.copy()
    aligned_body_offsets[..., 0] = (
        heading_cosine[:, :, None] * reference_body_offsets[..., 0]
        - heading_sine[:, :, None] * reference_body_offsets[..., 1]
    )
    aligned_body_offsets[..., 1] = (
        heading_sine[:, :, None] * reference_body_offsets[..., 0]
        + heading_cosine[:, :, None] * reference_body_offsets[..., 1]
    )

    aligned_reference_body_pos_w = aligned_body_offsets
    aligned_reference_body_pos_w[..., 0] += robot_root_pos_w[:, :, None, 0]
    aligned_reference_body_pos_w[..., 1] += robot_root_pos_w[:, :, None, 1]
    aligned_reference_body_pos_w[..., 2] += reference_root_pos_w[:, :, None, 2]
    return aligned_reference_body_pos_w


def _compute_condition_strict_success_at_30hz(
    *,
    source_npz_path: str,
    tracked_npz_path: str,
    expected_sample_count: int,
    expected_frame_count: int,
    exported_fps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return strict labels, first-failure frames, and saved online labels."""
    with np.load(source_npz_path, allow_pickle=False) as source_motion:
        reference_root_pos_w = source_motion["root_pos_w"].astype(np.float64)
        reference_root_quat_w = source_motion["root_quat_w"].astype(np.float64)
        reference_body_pos_w = source_motion["body_pos_w"].astype(np.float64)
    with np.load(tracked_npz_path, allow_pickle=False) as tracked_motion:
        if tuple(tracked_motion.files) != TRACKED_MOTION_REQUIRED_FIELDS:
            raise ValueError(
                f"Unexpected tracked fields in {tracked_npz_path}: {tracked_motion.files}"
            )
        robot_root_pos_w = tracked_motion["root_pos_w"].astype(np.float64)
        robot_root_quat_w = tracked_motion["root_quat_w"].astype(np.float64)
        robot_body_pos_w = tracked_motion["body_pos_w"].astype(np.float64)
        saved_is_success = tracked_motion["is_success"].copy()

    expected_root_shape = (expected_sample_count, expected_frame_count, 3)
    expected_quaternion_shape = (expected_sample_count, expected_frame_count, 4)
    expected_body_shape = (expected_sample_count, expected_frame_count, 30, 3)
    expected_success_shape = (expected_sample_count,)
    observed_shapes = {
        "reference_root_pos_w": reference_root_pos_w.shape,
        "reference_root_quat_w": reference_root_quat_w.shape,
        "reference_body_pos_w": reference_body_pos_w.shape,
        "robot_root_pos_w": robot_root_pos_w.shape,
        "robot_root_quat_w": robot_root_quat_w.shape,
        "robot_body_pos_w": robot_body_pos_w.shape,
        "saved_is_success": saved_is_success.shape,
    }
    expected_shapes = {
        "reference_root_pos_w": expected_root_shape,
        "reference_root_quat_w": expected_quaternion_shape,
        "reference_body_pos_w": expected_body_shape,
        "robot_root_pos_w": expected_root_shape,
        "robot_root_quat_w": expected_quaternion_shape,
        "robot_body_pos_w": expected_body_shape,
        "saved_is_success": expected_success_shape,
    }
    if observed_shapes != expected_shapes:
        raise ValueError(
            f"Unexpected source/tracked shapes for {tracked_npz_path}: "
            f"observed={observed_shapes}, expected={expected_shapes}"
        )
    if saved_is_success.dtype != np.bool_:
        raise TypeError(
            f"Expected bool is_success in {tracked_npz_path}, found {saved_is_success.dtype}"
        )
    for array_name, array in (
        ("reference_root_pos_w", reference_root_pos_w),
        ("reference_root_quat_w", reference_root_quat_w),
        ("reference_body_pos_w", reference_body_pos_w),
        ("robot_root_pos_w", robot_root_pos_w),
        ("robot_root_quat_w", robot_root_quat_w),
        ("robot_body_pos_w", robot_body_pos_w),
    ):
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite values in {array_name} for {tracked_npz_path}")
    _validate_quaternions(reference_root_quat_w, "reference_root_quat_w")
    _validate_quaternions(robot_root_quat_w, "robot_root_quat_w")

    # Evaluation resets the simulated root exactly to the grounded reference pose.
    grounding_offset_z = robot_root_pos_w[:, 0, 2] - reference_root_pos_w[:, 0, 2]
    reference_root_pos_w[:, :, 2] += grounding_offset_z[:, None]
    reference_body_pos_w[:, :, :, 2] += grounding_offset_z[:, None, None]

    anchor_height_error = np.abs(
        reference_root_pos_w[..., 2] - robot_root_pos_w[..., 2]
    )  # (S, T) float64 CPU, meters
    quaternion_dot = np.abs(
        np.sum(reference_root_quat_w * robot_root_quat_w, axis=-1)
    )  # (S, T) float64 CPU
    anchor_orientation_error = 2.0 * np.arccos(
        np.clip(quaternion_dot, 0.0, 1.0)
    )  # (S, T) float64 CPU, radians

    aligned_reference_body_pos_w = _compute_aligned_reference_body_positions(
        reference_root_pos_w=reference_root_pos_w,
        reference_root_quat_w=reference_root_quat_w,
        reference_body_pos_w=reference_body_pos_w,
        robot_root_pos_w=robot_root_pos_w,
        robot_root_quat_w=robot_root_quat_w,
    )  # (S, T, 30, 3) float64 CPU, meters
    body_position_error = (
        aligned_reference_body_pos_w - robot_body_pos_w
    )  # (S, T, 30, 3) float64 CPU, meters
    end_effector_height_error = np.abs(
        body_position_error[..., G1_END_EFFECTOR_BODY_INDICES, 2]
    )  # (S, T, 4) float64 CPU, meters
    foot_position_error = np.linalg.norm(
        body_position_error[..., G1_FOOT_BODY_INDICES, :], axis=-1
    )  # (S, T, 2) float64 CPU, meters

    running_reference_root_height = _compute_running_reference_root_height_at_30hz(
        reference_root_pos_w[..., 2],
        exported_fps,
    )  # (S, T) float64 CPU, meters
    reference_root_is_low = (
        running_reference_root_height
        < SONIC_RELEASE_ORIGINAL_LOW_REFERENCE_ROOT_HEIGHT_M
    )  # (S, T) bool CPU
    adaptive_height_threshold = np.where(
        reference_root_is_low,
        SONIC_RELEASE_ORIGINAL_LOW_MOTION_HEIGHT_THRESHOLD_M,
        SONIC_RELEASE_ORIGINAL_ANCHOR_HEIGHT_THRESHOLD_M,
    )  # (S, T) float64 CPU, meters

    failure_by_frame = np.logical_or.reduce(
        [
            anchor_height_error > adaptive_height_threshold,
            np.square(anchor_orientation_error)
            > SONIC_RELEASE_ORIGINAL_ANCHOR_ORIENTATION_SQUARED_THRESHOLD,
            np.any(
                end_effector_height_error > adaptive_height_threshold[..., None],
                axis=-1,
            ),
            np.any(
                foot_position_error > SONIC_RELEASE_ORIGINAL_FOOT_POSITION_THRESHOLD_M,
                axis=-1,
            ),
        ]
    )  # (S, T) bool CPU
    # The online callback evaluates failure only after the first simulator step;
    # exported frame zero is the reset state and is never tested for termination.
    failure_by_frame[:, 0] = False
    has_failed = np.any(failure_by_frame, axis=1)  # (S,) bool CPU
    first_failure_frame = np.where(
        has_failed,
        np.argmax(failure_by_frame, axis=1),
        -1,
    ).astype(np.int32)  # (S,) int32 CPU
    return ~has_failed, first_failure_frame, saved_is_success


def _get_condition_tracked_npz_path(
    tracked_motion_directory: str,
    condition: dict[str, Any],
) -> str:
    model_name = str(condition["model_name"])
    condition_index = int(condition["condition_index"])
    condition_name = str(condition["condition_name"])
    output_file_name = (
        f"condition_{condition_index:03d}__{condition_name}__tracked_30fps.npz"
    )
    return os.path.join(tracked_motion_directory, model_name, output_file_name)


def _build_motion_keys_for_condition(condition: dict[str, Any]) -> list[str]:
    condition_index = int(condition["condition_index"])
    condition_index_width = int(condition["condition_index_width"])
    return [
        (
            f"{condition['model_name']}__"
            f"condition_{condition_index:0{condition_index_width}d}__"
            f"sample_{sample_offset:03d}"
        )
        for sample_offset in range(int(condition["num_samples"]))
    ]


def _rebuild_metrics_with_strict_labels(
    metrics: dict[str, Any],
    strict_is_success: np.ndarray,
    first_failure_frame: np.ndarray,
    frame_count: int,
    source_result_root: str,
) -> dict[str, Any]:
    relabelled_metrics = dict(metrics)
    all_metrics = dict(metrics["eval/all_metrics_dict"])
    motion_count = len(all_metrics["motion_keys"])
    if strict_is_success.shape != (motion_count,):
        raise ValueError(
            f"Strict label shape {strict_is_success.shape} does not match "
            f"metrics motion count {motion_count}"
        )
    if first_failure_frame.shape != (motion_count,):
        raise ValueError("First-failure frame shape does not match metrics motion count")

    terminated = ~strict_is_success
    progress = np.ones(motion_count, dtype=np.float64)  # (N,) float64 CPU
    progress[terminated] = first_failure_frame[terminated] / max(frame_count - 1, 1)
    all_metrics["terminated"] = terminated.tolist()
    all_metrics["progress"] = progress.tolist()
    relabelled_metrics["eval/all_metrics_dict"] = all_metrics

    failed_indices = np.flatnonzero(terminated)
    failed_motion_keys = [all_metrics["motion_keys"][index] for index in failed_indices]
    relabelled_metrics["failed_idxes"] = failed_indices.tolist()
    relabelled_metrics["failed_keys"] = failed_motion_keys

    failed_metrics: dict[str, Any] = {}
    for metric_name in metrics["eval/failed_metrics_dict"]:
        if metric_name not in all_metrics:
            raise KeyError(f"Missing {metric_name} in eval/all_metrics_dict")
        values = all_metrics[metric_name]
        if len(values) != motion_count:
            raise ValueError(
                f"Per-motion metric {metric_name} has {len(values)} values; "
                f"expected {motion_count}"
            )
        failed_metrics[metric_name] = [values[index] for index in failed_indices]
    relabelled_metrics["eval/failed_metrics_dict"] = failed_metrics

    for metric_key in sorted(metrics):
        if not metric_key.startswith("eval/success/"):
            continue
        metric_name = metric_key.removeprefix("eval/success/")
        if metric_name == "success_rate":
            relabelled_metrics[metric_key] = float(strict_is_success.mean())
        elif metric_name == "progress_rate":
            relabelled_metrics[metric_key] = float(progress.mean())
        elif metric_name in all_metrics:
            metric_values = np.asarray(all_metrics[metric_name], dtype=np.float64)
            relabelled_metrics[metric_key] = (
                float(metric_values[strict_is_success].mean())
                if strict_is_success.any()
                else float("nan")
            )

    relabelled_metrics["full_rollout_tracking"] = True
    relabelled_metrics["full_rollout_tracking_failure_condition"] = (
        "sonic_release_original"
    )
    relabelled_metrics["success_relabel"] = {
        "method": "post_hoc_sonic_release_original_at_exported_30hz",
        "source_result_root": os.path.abspath(source_result_root),
        "exact_online_evaluation_frequency_hz": 50.0,
        "offline_relabel_frequency_hz": 30.0,
        "is_exact_online_label": False,
        "limitation": (
            "A threshold excursion occurring only between exported 30 Hz timestamps "
            "cannot be recovered from the saved trajectories."
        ),
    }
    return relabelled_metrics


def _relabel_one_chunk(
    *,
    chunk_directory: str,
    source_result_root: str,
    output_root: str | None,
    maximum_conditions: int | None,
    validate_against_exported_is_success: bool,
    error_log_file: Any,
) -> dict[str, Any]:
    manifest_path = os.path.join(chunk_directory, "direct_npz_motion_manifest.json")
    metrics_path = os.path.join(chunk_directory, "metrics", "metrics_eval.json")
    tracked_motion_directory = os.path.join(chunk_directory, "tracked_motion_30fps")
    manifest = _load_json(manifest_path)
    metrics = _load_json(metrics_path)
    conditions = list(manifest["conditions"])
    selected_conditions = (
        conditions if maximum_conditions is None else conditions[:maximum_conditions]
    )
    expected_sample_count = int(manifest["samples_per_condition"])
    expected_frame_count = int(manifest["num_frames"])
    exported_fps = float(manifest["source_fps"])

    strict_labels_by_motion_key: dict[str, bool] = {}
    first_failure_frame_by_motion_key: dict[str, int] = {}
    exported_labels_by_motion_key: dict[str, bool] = {}
    failed_conditions: list[str] = []
    for condition in selected_conditions:
        condition_label = (
            f"{condition['model_name']}/{condition['condition_name']}"
        )
        try:
            tracked_npz_path = _get_condition_tracked_npz_path(
                tracked_motion_directory,
                condition,
            )
            strict_success, first_failure_frame, exported_success = (
                _compute_condition_strict_success_at_30hz(
                    source_npz_path=os.path.abspath(str(condition["npz_path"])),
                    tracked_npz_path=tracked_npz_path,
                    expected_sample_count=expected_sample_count,
                    expected_frame_count=expected_frame_count,
                    exported_fps=exported_fps,
                )
            )
            motion_keys = _build_motion_keys_for_condition(condition)
            for sample_offset, motion_key in enumerate(motion_keys):
                strict_labels_by_motion_key[motion_key] = bool(strict_success[sample_offset])
                first_failure_frame_by_motion_key[motion_key] = int(
                    first_failure_frame[sample_offset]
                )
                exported_labels_by_motion_key[motion_key] = bool(
                    exported_success[sample_offset]
                )
        except Exception:
            failed_conditions.append(condition_label)
            error_log_file.write(f"FAILED {condition_label}\n")
            error_log_file.write(traceback.format_exc())
            error_log_file.write("\n")
            error_log_file.flush()

    if failed_conditions:
        raise RuntimeError(
            f"Failed to relabel {len(failed_conditions)} conditions in {chunk_directory}; "
            "see the error log"
        )

    selected_motion_keys = sorted(strict_labels_by_motion_key)
    strict_is_success = np.asarray(
        [strict_labels_by_motion_key[key] for key in selected_motion_keys],
        dtype=np.bool_,
    )  # (N_selected,) bool CPU
    exported_is_success = np.asarray(
        [exported_labels_by_motion_key[key] for key in selected_motion_keys],
        dtype=np.bool_,
    )  # (N_selected,) bool CPU
    confusion = np.zeros((2, 2), dtype=np.int64)  # (2, 2) int64 CPU
    if validate_against_exported_is_success:
        np.add.at(
            confusion,
            (exported_is_success.astype(np.int64), strict_is_success.astype(np.int64)),
            1,
        )

    summary = {
        "chunk_name": os.path.basename(chunk_directory),
        "condition_count": len(selected_conditions),
        "motion_count": len(selected_motion_keys),
        "strict_success_count": int(strict_is_success.sum()),
        "strict_success_rate": float(strict_is_success.mean()),
    }
    if validate_against_exported_is_success:
        summary["exported_success_count"] = int(exported_is_success.sum())
        summary["agreement_count"] = int(np.trace(confusion))
        summary["agreement_rate"] = float(np.trace(confusion) / confusion.sum())
        summary["confusion_rows_exported_columns_offline"] = confusion.tolist()

    if output_root is None:
        return summary
    if len(selected_conditions) != len(conditions):
        raise ValueError("Writing output requires processing every condition in a chunk")

    metric_motion_keys = [
        str(motion_key)
        for motion_key in metrics["eval/all_metrics_dict"]["motion_keys"]
    ]
    if metric_motion_keys != selected_motion_keys:
        raise ValueError(
            f"Metric motion order does not match relabelled motion order in {chunk_directory}"
        )
    ordered_strict_is_success = np.asarray(
        [strict_labels_by_motion_key[key] for key in metric_motion_keys],
        dtype=np.bool_,
    )  # (N,) bool CPU
    ordered_first_failure_frame = np.asarray(
        [first_failure_frame_by_motion_key[key] for key in metric_motion_keys],
        dtype=np.int32,
    )  # (N,) int32 CPU
    relabelled_metrics = _rebuild_metrics_with_strict_labels(
        metrics=metrics,
        strict_is_success=ordered_strict_is_success,
        first_failure_frame=ordered_first_failure_frame,
        frame_count=expected_frame_count,
        source_result_root=source_result_root,
    )

    output_chunk_directory = os.path.join(
        output_root,
        os.path.basename(chunk_directory),
    )
    output_metrics_path = os.path.join(
        output_chunk_directory,
        "metrics",
        "metrics_eval.json",
    )
    output_labels_path = os.path.join(
        output_chunk_directory,
        "sonic_release_original_30hz_success_labels.npz",
    )
    output_manifest_path = os.path.join(
        output_chunk_directory,
        "direct_npz_motion_manifest.json",
    )
    os.makedirs(output_chunk_directory, exist_ok=True)
    _atomic_json_dump(relabelled_metrics, output_metrics_path)
    temporary_labels_path = output_labels_path + ".tmp.npz"
    np.savez_compressed(
        temporary_labels_path,
        motion_keys=np.asarray(metric_motion_keys),
        is_success=ordered_strict_is_success,
        first_failure_frame_30fps=ordered_first_failure_frame,
    )
    os.replace(temporary_labels_path, output_labels_path)
    shutil.copyfile(manifest_path, output_manifest_path)
    summary["output_metrics_path"] = output_metrics_path
    summary["output_labels_path"] = output_labels_path
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-result-root", required=True)
    parser.add_argument(
        "--output-root",
        default=None,
        help="Write relabelled metrics and compact labels here; omit for read-only analysis.",
    )
    parser.add_argument(
        "--chunk-name",
        action="append",
        default=None,
        help="Process only this chunk directory name; repeat to select multiple chunks.",
    )
    parser.add_argument(
        "--maximum-conditions-per-chunk",
        type=int,
        default=None,
        help="Read only the first N conditions for a smoke check; incompatible with output.",
    )
    parser.add_argument(
        "--validate-against-exported-is-success",
        action="store_true",
        help="Report a confusion matrix against labels already stored in tracked NPZ files.",
    )
    parser.add_argument(
        "--error-log",
        default=None,
        help="Defaults to <output-root>/relabel_errors.log or /tmp for read-only analysis.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    tracking_result_root = os.path.abspath(args.tracking_result_root)
    output_root = os.path.abspath(args.output_root) if args.output_root else None
    if output_root == tracking_result_root:
        raise ValueError(
            "--output-root must differ from --tracking-result-root so the relaxed "
            "results are never overwritten in place"
        )
    if args.maximum_conditions_per_chunk is not None:
        if args.maximum_conditions_per_chunk <= 0:
            raise ValueError("--maximum-conditions-per-chunk must be positive")
        if output_root is not None:
            raise ValueError("A partial smoke check cannot write relabelled output")

    chunk_names = sorted(
        entry_name
        for entry_name in os.listdir(tracking_result_root)
        if entry_name.startswith("chunk_")
        and os.path.isdir(os.path.join(tracking_result_root, entry_name))
    )
    if args.chunk_name is not None:
        requested_chunk_names = set(args.chunk_name)
        missing_chunk_names = sorted(requested_chunk_names - set(chunk_names))
        if missing_chunk_names:
            raise FileNotFoundError(f"Missing requested chunks: {missing_chunk_names}")
        chunk_names = [name for name in chunk_names if name in requested_chunk_names]
    if not chunk_names:
        raise ValueError(f"No chunk directories found in {tracking_result_root}")

    error_log_path = args.error_log
    if error_log_path is None:
        error_log_path = os.path.join(
            output_root if output_root is not None else "/tmp",
            "relabel_saved_tracking_success_errors.log",
        )
    error_log_path = os.path.abspath(error_log_path)
    os.makedirs(os.path.dirname(error_log_path), exist_ok=True)

    chunk_summaries: list[dict[str, Any]] = []
    with open(error_log_path, "w", encoding="utf-8", buffering=1) as error_log_file:
        for chunk_name in chunk_names:
            chunk_summary = _relabel_one_chunk(
                chunk_directory=os.path.join(tracking_result_root, chunk_name),
                source_result_root=tracking_result_root,
                output_root=output_root,
                maximum_conditions=args.maximum_conditions_per_chunk,
                validate_against_exported_is_success=(
                    args.validate_against_exported_is_success
                ),
                error_log_file=error_log_file,
            )
            chunk_summaries.append(chunk_summary)
            print(json.dumps(chunk_summary, ensure_ascii=False), flush=True)

    total_motion_count = sum(summary["motion_count"] for summary in chunk_summaries)
    total_success_count = sum(
        summary["strict_success_count"] for summary in chunk_summaries
    )
    overall_summary = {
        "format_version": 1,
        "method": "post_hoc_sonic_release_original_at_exported_30hz",
        "source_result_root": tracking_result_root,
        "output_root": output_root,
        "chunk_count": len(chunk_summaries),
        "motion_count": total_motion_count,
        "strict_success_count": total_success_count,
        "strict_success_rate": total_success_count / total_motion_count,
        "chunks": chunk_summaries,
    }
    if args.validate_against_exported_is_success:
        agreement_count = sum(summary["agreement_count"] for summary in chunk_summaries)
        overall_summary["agreement_count"] = agreement_count
        overall_summary["agreement_rate"] = agreement_count / total_motion_count
    print(json.dumps(overall_summary, indent=2, ensure_ascii=False), flush=True)
    if output_root is not None:
        _atomic_json_dump(
            overall_summary,
            os.path.join(output_root, "offline_strict_relabel_complete.json"),
        )


if __name__ == "__main__":
    main()
