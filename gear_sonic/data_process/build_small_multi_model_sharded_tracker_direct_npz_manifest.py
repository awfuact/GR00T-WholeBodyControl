#!/usr/bin/env python3
"""Build one direct-NPZ manifest for a small multi-model tracker evaluation."""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any

import numpy as np

from gear_sonic.data_process.physmodpo_direct_npz_motion_manifest import (
    SMALL_MULTI_MODEL_SHARDED_TRACKER_DIRECT_NPZ_MANIFEST_FORMAT,
    save_physmodpo_direct_npz_motion_manifest,
)
from gear_sonic.data_process.physmodpo_sharded_tracker_candidate_reader import (
    PHYSMODPO_SHARDED_TRACKER_CANDIDATE_FORMAT,
    PHYSMODPO_TRACKER_ARRAY_NAMES,
)


def _load_and_validate_model_manifest(
    model_directory: str,
) -> tuple[dict[str, Any], list[str], list[int]]:
    model_manifest_path = os.path.join(model_directory, "manifest.json")
    with open(model_manifest_path, encoding="utf-8") as model_manifest_file:
        model_manifest = json.load(model_manifest_file)

    model_name = os.path.basename(model_directory)
    if model_manifest.get("format") != PHYSMODPO_SHARDED_TRACKER_CANDIDATE_FORMAT:
        raise ValueError(f"Unexpected tracker format in {model_manifest_path}")
    if model_manifest.get("model") != model_name:
        raise ValueError(
            f"Model name mismatch in {model_manifest_path}: "
            f"{model_manifest.get('model')!r} != {model_name!r}"
        )
    if model_manifest.get("world_up") != "z":
        raise ValueError(f"Expected world_up='z' in {model_manifest_path}")
    if model_manifest.get("quaternion_order") != "wxyz":
        raise ValueError(f"Expected quaternion_order='wxyz' in {model_manifest_path}")
    if int(model_manifest.get("sample_axis", -1)) != 0:
        raise ValueError(f"Expected sample_axis=0 in {model_manifest_path}")
    if tuple(model_manifest.get("tracker_keys", ())) != PHYSMODPO_TRACKER_ARRAY_NAMES:
        raise ValueError(f"Unexpected tracker keys in {model_manifest_path}")

    condition_count_value = model_manifest.get(
        "source_num_conditions", model_manifest.get("conditions")
    )
    if condition_count_value is None:
        raise KeyError(f"Missing condition count in {model_manifest_path}")
    condition_count = int(condition_count_value)
    condition_names = list(
        model_manifest.get(
            "condition_names",
            [
                f"condition_{condition_index:06d}"
                for condition_index in range(condition_count)
            ],
        )
    )
    if len(condition_names) != condition_count:
        raise ValueError(f"Condition name count mismatch in {model_manifest_path}")
    expected_condition_names = [
        f"condition_{condition_index:06d}"
        for condition_index in range(condition_count)
    ]
    if condition_names != expected_condition_names:
        raise ValueError(f"Unexpected condition names in {model_manifest_path}")

    raw_frame_counts = model_manifest.get("frame_counts")
    if raw_frame_counts is None:
        if "frames" not in model_manifest:
            raise KeyError(f"Missing frame counts in {model_manifest_path}")
        frame_counts = [int(model_manifest["frames"])] * condition_count
    else:
        if set(raw_frame_counts) != set(condition_names):
            raise ValueError(f"Frame-count keys mismatch in {model_manifest_path}")
        frame_counts = [int(raw_frame_counts[name]) for name in condition_names]
    if any(frame_count <= 0 for frame_count in frame_counts):
        raise ValueError(f"Non-positive frame count in {model_manifest_path}")

    if int(model_manifest["completed_conditions"]) != condition_count:
        raise ValueError(f"Incomplete tracker conditions in {model_manifest_path}")
    if int(model_manifest["completed_output_conditions"]) != condition_count:
        raise ValueError(f"Incomplete tracker outputs in {model_manifest_path}")
    if int(model_manifest["candidates_per_condition"]) != int(
        model_manifest["samples_per_condition"]
    ):
        raise ValueError(f"Inconsistent sample count in {model_manifest_path}")
    return model_manifest, condition_names, frame_counts


def _index_and_validate_sharded_condition_paths(
    *,
    model_directory: str,
    model_manifest: dict[str, Any],
    condition_count: int,
) -> list[str]:
    """Return condition NPZ paths after validating a contiguous shard partition."""
    shards_directory = os.path.join(model_directory, "shards")
    shard_directory_names = sorted(os.listdir(shards_directory))
    if not shard_directory_names:
        raise ValueError(f"No shard directories found in {shards_directory}")
    if any(
        not os.path.isdir(os.path.join(shards_directory, shard_directory_name))
        for shard_directory_name in shard_directory_names
    ):
        raise ValueError(f"Unexpected files in {shards_directory}")

    manifest_shard_count = model_manifest.get("shard_count")
    if manifest_shard_count is not None and int(manifest_shard_count) != len(
        shard_directory_names
    ):
        raise ValueError(f"Shard count mismatch in {shards_directory}")
    if int(model_manifest["completed_output_shards"]) != len(shard_directory_names):
        raise ValueError(f"Incomplete tracker shards in {shards_directory}")

    condition_paths: list[str | None] = [None] * condition_count
    expected_next_shard_start = 0
    shard_name_pattern = re.compile(r"shard_(\d{6})_(\d{6})")
    for shard_directory_name in shard_directory_names:
        shard_name_match = shard_name_pattern.fullmatch(shard_directory_name)
        if shard_name_match is None:
            raise ValueError(
                f"Unexpected shard directory name in {shards_directory}: "
                f"{shard_directory_name}"
            )
        shard_start, shard_end = (
            int(value) for value in shard_name_match.groups()
        )
        if (
            shard_start != expected_next_shard_start
            or shard_end <= shard_start
            or shard_end > condition_count
        ):
            raise ValueError(
                f"Non-contiguous shard range {shard_directory_name} in "
                f"{shards_directory}"
            )
        expected_next_shard_start = shard_end

        expected_condition_file_names = [
            f"condition_{condition_index:06d}.npz"
            for condition_index in range(shard_start, shard_end)
        ]
        shard_directory = os.path.join(shards_directory, shard_directory_name)
        actual_condition_file_names = sorted(os.listdir(shard_directory))
        if actual_condition_file_names != expected_condition_file_names:
            raise ValueError(
                f"Unexpected condition files in {shard_directory}: "
                f"{actual_condition_file_names}"
            )
        for condition_index, condition_file_name in zip(
            range(shard_start, shard_end),
            actual_condition_file_names,
            strict=True,
        ):
            condition_paths[condition_index] = os.path.join(
                shard_directory, condition_file_name
            )

    if expected_next_shard_start != condition_count or any(
        condition_path is None for condition_path in condition_paths
    ):
        raise ValueError(
            f"Shards in {shards_directory} do not cover {condition_count} conditions"
        )
    return [str(condition_path) for condition_path in condition_paths]


def _validate_tracker_npz(
    *,
    npz_path: str,
    expected_num_samples: int,
    expected_num_frames: int,
) -> None:
    with np.load(npz_path, allow_pickle=False) as npz_data:
        if tuple(npz_data.files) != PHYSMODPO_TRACKER_ARRAY_NAMES:
            raise ValueError(f"Unexpected arrays in {npz_path}: {tuple(npz_data.files)}")
        arrays = {
            "joint_pos": npz_data["joint_pos"],  # (S, T, 29) float32 CPU
            "root_pos_w": npz_data["root_pos_w"],  # (S, T, 3) float32 CPU
            "root_quat_w": npz_data["root_quat_w"],  # (S, T, 4) float32 CPU, wxyz
            "body_pos_w": npz_data["body_pos_w"],  # (S, T, 30, 3) float32 CPU
        }
        sample_axis = int(np.asarray(npz_data["sample_axis"]).reshape(()))

    expected_shapes = {
        "joint_pos": (expected_num_samples, expected_num_frames, 29),
        "root_pos_w": (expected_num_samples, expected_num_frames, 3),
        "root_quat_w": (expected_num_samples, expected_num_frames, 4),
        "body_pos_w": (expected_num_samples, expected_num_frames, 30, 3),
    }
    if sample_axis != 0:
        raise ValueError(f"Expected sample_axis=0 in {npz_path}, found {sample_axis}")
    for array_name, array in arrays.items():
        if array.shape != expected_shapes[array_name]:
            raise ValueError(
                f"Unexpected {array_name} shape in {npz_path}: {array.shape}, "
                f"expected {expected_shapes[array_name]}"
            )
        if array.dtype != np.float32:
            raise TypeError(
                f"Unexpected {array_name} dtype in {npz_path}: {array.dtype}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite {array_name} values in {npz_path}")
    quaternion_norm_error = np.abs(
        np.linalg.norm(arrays["root_quat_w"], axis=-1) - 1.0
    )  # (S, T) float32 CPU
    if float(quaternion_norm_error.max()) > 1e-4:
        raise ValueError(
            f"root_quat_w is not normalized in {npz_path}: "
            f"max norm error={float(quaternion_norm_error.max())}"
        )


def build_small_multi_model_sharded_tracker_direct_npz_manifest(
    *,
    dataset_root: str,
    source_fps: float,
    selected_model_names: list[str] | None = None,
) -> dict[str, Any]:
    """Index selected models and variable-length conditions for direct evaluation."""
    dataset_root = os.path.abspath(dataset_root)
    if source_fps <= 0.0:
        raise ValueError("source_fps must be positive")
    entry_names = sorted(os.listdir(dataset_root))
    available_model_names = [
        entry_name
        for entry_name in entry_names
        if os.path.isdir(os.path.join(dataset_root, entry_name))
    ]
    if not available_model_names:
        raise ValueError(f"No model directories found in {dataset_root}")
    unexpected_root_files = [
        entry_name
        for entry_name in entry_names
        if not os.path.isdir(os.path.join(dataset_root, entry_name))
    ]
    if unexpected_root_files:
        raise ValueError(f"Unexpected files in {dataset_root}: {unexpected_root_files}")
    if selected_model_names is None:
        model_names = available_model_names
    else:
        model_names = sorted(selected_model_names)
        if not model_names or len(set(model_names)) != len(model_names):
            raise ValueError("selected_model_names must be non-empty and unique")
        missing_model_names = sorted(set(model_names) - set(available_model_names))
        if missing_model_names:
            raise ValueError(
                f"Missing selected models in {dataset_root}: {missing_model_names}"
            )

    condition_records: list[dict[str, Any]] = []
    reference_condition_count: int | None = None
    reference_condition_names: list[str] | None = None
    reference_samples_per_condition: int | None = None
    all_frame_counts: list[int] = []
    for model_name in model_names:
        model_directory = os.path.join(dataset_root, model_name)
        model_manifest, condition_names, frame_counts = (
            _load_and_validate_model_manifest(model_directory)
        )
        condition_count = len(condition_names)
        samples_per_condition = int(model_manifest["samples_per_condition"])
        manifest_source_fps = model_manifest.get("fps")
        if manifest_source_fps is not None and not np.isclose(
            float(manifest_source_fps), source_fps
        ):
            raise ValueError(
                f"FPS mismatch in {model_directory}: "
                f"{float(manifest_source_fps)} != {source_fps}"
            )
        if reference_condition_count is None:
            reference_condition_count = condition_count
            reference_condition_names = condition_names
            reference_samples_per_condition = samples_per_condition
        elif (
            condition_count != reference_condition_count
            or condition_names != reference_condition_names
            or samples_per_condition != reference_samples_per_condition
        ):
            raise ValueError("Tracker grid metadata differs between model directories")

        condition_paths = _index_and_validate_sharded_condition_paths(
            model_directory=model_directory,
            model_manifest=model_manifest,
            condition_count=condition_count,
        )

        for condition_index in range(condition_count):
            npz_path = condition_paths[condition_index]
            num_frames = frame_counts[condition_index]
            _validate_tracker_npz(
                npz_path=npz_path,
                expected_num_samples=samples_per_condition,
                expected_num_frames=num_frames,
            )
            condition_records.append(
                {
                    "model_name": model_name,
                    "condition_index": condition_index,
                    "condition_name": condition_names[condition_index],
                    "condition_index_width": 6,
                    "npz_path": npz_path,
                    "fps": float(source_fps),
                    "num_samples": samples_per_condition,
                    "num_frames": num_frames,
                }
            )
            all_frame_counts.append(num_frames)

    assert reference_condition_count is not None
    assert reference_condition_names is not None
    assert reference_samples_per_condition is not None
    unique_frame_counts = sorted(set(all_frame_counts))
    return {
        "format_version": 2,
        "format": SMALL_MULTI_MODEL_SHARDED_TRACKER_DIRECT_NPZ_MANIFEST_FORMAT,
        "dataset_layout": "small_multi_model_sharded_tracker_candidates",
        "dataset_root": dataset_root,
        "source_manifests": {
            model_name: os.path.join(dataset_root, model_name, "manifest.json")
            for model_name in model_names
        },
        "model_names": model_names,
        "condition_names": reference_condition_names,
        "model_count": len(model_names),
        "condition_count": reference_condition_count,
        "samples_per_condition": reference_samples_per_condition,
        "motion_count": len(condition_records) * reference_samples_per_condition,
        "num_frames": unique_frame_counts[0] if len(unique_frame_counts) == 1 else None,
        "variable_num_frames": len(unique_frame_counts) > 1,
        "frame_count_range": [min(all_frame_counts), max(all_frame_counts)],
        "source_fps": float(source_fps),
        "conditions": condition_records,
        "coordinate_convention": {
            "linear_unit": "meter",
            "world_up_axis": "+Z",
            "root_quaternion_component_order": "wxyz",
            "joint_pos_order": "IsaacLab G1 29-DOF order",
            "body_pos_order": "IsaacLab G1 30-body order",
        },
        "initial_support_grounding": {
            "enabled": True,
            "method": (
                "lazy constant per-motion root-Z shift placing the lowest initial "
                "G1 foot contact sphere at world Z=0"
            ),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument(
        "--model-name",
        action="append",
        dest="selected_model_names",
        help="Select one model directory; repeat to select multiple models.",
    )
    parser.add_argument("--source-fps", type=float, default=30.0)
    parser.add_argument("--output-manifest", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_small_multi_model_sharded_tracker_direct_npz_manifest(
        dataset_root=args.dataset_root,
        source_fps=args.source_fps,
        selected_model_names=args.selected_model_names,
    )
    output_manifest_path = os.path.abspath(args.output_manifest)
    save_physmodpo_direct_npz_motion_manifest(manifest, output_manifest_path)
    print(
        f"Saved direct-NPZ manifest with {manifest['motion_count']} motions "
        f"from {manifest['model_count']} models x {manifest['condition_count']} "
        f"conditions to {output_manifest_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
