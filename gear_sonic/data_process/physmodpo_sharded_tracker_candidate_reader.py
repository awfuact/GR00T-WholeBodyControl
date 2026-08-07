"""Read PhysMoDPO's sharded minimal G1 tracker-candidate dataset."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import numpy as np


PHYSMODPO_SHARDED_TRACKER_CANDIDATE_FORMAT = (
    "gvhmr_new_tracker_candidates_sharded_v1"
)
PHYSMODPO_SOURCE_FORMAT = "physmodpo_sharded_tracker_candidates"
PHYSMODPO_TRACKER_ARRAY_NAMES = (
    "joint_pos",
    "root_pos_w",
    "root_quat_w",
    "body_pos_w",
    "sample_axis",
)
_SHARD_DIRECTORY_PATTERN = re.compile(r"shard_(\d{6})_(\d{6})")
_CONDITION_FILE_PATTERN = re.compile(r"condition_(\d{6})\.npz")


def _read_physmodpo_tracker_manifest(shards_root: str) -> tuple[str, dict[str, Any]]:
    manifest_path = os.path.join(os.path.dirname(shards_root), "manifest.json")
    with open(manifest_path, encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)

    if manifest.get("format") != PHYSMODPO_SHARDED_TRACKER_CANDIDATE_FORMAT:
        raise ValueError(
            f"Unexpected PhysMoDPO tracker format in {manifest_path}: "
            f"{manifest.get('format')!r}"
        )
    if manifest.get("world_up") != "z":
        raise ValueError(f"Expected world_up='z' in {manifest_path}")
    if manifest.get("quaternion_order") != "wxyz":
        raise ValueError(f"Expected quaternion_order='wxyz' in {manifest_path}")
    if int(manifest.get("sample_axis", -1)) != 0:
        raise ValueError(f"Expected sample_axis=0 in {manifest_path}")
    if tuple(manifest.get("tracker_keys", ())) != PHYSMODPO_TRACKER_ARRAY_NAMES:
        raise ValueError(
            f"Unexpected tracker_keys in {manifest_path}: {manifest.get('tracker_keys')!r}"
        )

    condition_count = int(manifest["source_num_conditions"])
    if int(manifest["completed_output_conditions"]) != condition_count:
        raise ValueError(f"PhysMoDPO tracker export is incomplete: {manifest_path}")
    if int(manifest["completed_output_shards"]) != int(manifest["shard_count"]):
        raise ValueError(f"PhysMoDPO tracker shard export is incomplete: {manifest_path}")
    samples_per_condition = int(manifest["samples_per_condition"])
    if int(manifest["candidates_per_condition"]) != samples_per_condition:
        raise ValueError(f"Inconsistent candidate counts in {manifest_path}")
    if samples_per_condition <= 0 or int(manifest["frames"]) <= 0:
        raise ValueError(f"Invalid shape metadata in {manifest_path}")
    return manifest_path, manifest


def read_physmodpo_sharded_tracker_candidate_files(
    shards_root: str,
    source_fps: float,
    condition_start: int = 0,
    condition_end: int | None = None,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Return a strictly ordered condition range from PhysMoDPO tracker shards.

    The NPZ files deliberately contain only five tracker arrays. FPS and sample
    identifiers are supplied here from the dataset contract so downstream SONIC
    conversion never has to infer them from an unrelated directory layout.
    """
    shards_root = os.path.abspath(shards_root)
    if not os.path.isdir(shards_root):
        raise NotADirectoryError(shards_root)
    if source_fps <= 0.0:
        raise ValueError("source_fps must be positive")

    manifest_path, manifest = _read_physmodpo_tracker_manifest(shards_root)
    total_condition_count = int(manifest["source_num_conditions"])
    selected_condition_end = (
        total_condition_count if condition_end is None else condition_end
    )
    if not 0 <= condition_start < selected_condition_end <= total_condition_count:
        raise ValueError(
            "Expected 0 <= condition_start < condition_end <= "
            f"{total_condition_count}, found [{condition_start}, {selected_condition_end})"
        )

    shard_directory_names = sorted(os.listdir(shards_root))
    shard_ranges: list[tuple[int, int, str]] = []
    for shard_directory_name in shard_directory_names:
        shard_directory_path = os.path.join(shards_root, shard_directory_name)
        if not os.path.isdir(shard_directory_path):
            raise ValueError(f"Unexpected non-directory entry in {shards_root}: {shard_directory_name}")
        match = _SHARD_DIRECTORY_PATTERN.fullmatch(shard_directory_name)
        if match is None:
            raise ValueError(f"Unexpected shard directory name: {shard_directory_path}")
        shard_start, shard_end = (int(value) for value in match.groups())
        shard_ranges.append((shard_start, shard_end, shard_directory_path))

    if len(shard_ranges) != int(manifest["shard_count"]):
        raise ValueError(
            f"Found {len(shard_ranges)} shard directories but manifest declares "
            f"{manifest['shard_count']}"
        )
    expected_next_condition_index = 0
    for shard_start, shard_end, shard_directory_path in shard_ranges:
        if shard_start != expected_next_condition_index or shard_end <= shard_start:
            raise ValueError(
                f"Non-contiguous PhysMoDPO shard range at {shard_directory_path}: "
                f"expected start {expected_next_condition_index}, found [{shard_start}, {shard_end})"
            )
        expected_next_condition_index = shard_end
    if expected_next_condition_index != total_condition_count:
        raise ValueError(
            f"Shard ranges end at {expected_next_condition_index}, expected {total_condition_count}"
        )

    experiment_directory = os.path.dirname(os.path.dirname(shards_root))
    model_name = os.path.basename(experiment_directory)
    model_names = [model_name]
    condition_names = [
        f"condition_{condition_index:06d}"
        for condition_index in range(condition_start, selected_condition_end)
    ]
    source_files: list[dict[str, Any]] = []
    for shard_start, shard_end, shard_directory_path in shard_ranges:
        if shard_end <= condition_start or shard_start >= selected_condition_end:
            continue

        npz_file_names = sorted(os.listdir(shard_directory_path))
        expected_npz_file_names = [
            f"condition_{condition_index:06d}.npz"
            for condition_index in range(shard_start, shard_end)
        ]
        if npz_file_names != expected_npz_file_names:
            raise ValueError(
                f"Unexpected condition files in {shard_directory_path}: "
                f"expected={expected_npz_file_names}, found={npz_file_names}"
            )

        selected_start = max(shard_start, condition_start)
        selected_end = min(shard_end, selected_condition_end)
        for condition_index in range(selected_start, selected_end):
            condition_file_name = f"condition_{condition_index:06d}.npz"
            if _CONDITION_FILE_PATTERN.fullmatch(condition_file_name) is None:
                raise ValueError(f"Invalid condition file name: {condition_file_name}")
            source_files.append(
                {
                    "source_format": PHYSMODPO_SOURCE_FORMAT,
                    "model_name": model_name,
                    "condition_index": condition_index,
                    "condition_name": f"condition_{condition_index:06d}",
                    "condition_index_width": 6,
                    "npz_path": os.path.join(shard_directory_path, condition_file_name),
                    "source_manifest": manifest_path,
                    "fps": float(source_fps),
                    "num_samples": int(manifest["samples_per_condition"]),
                    "num_frames": int(manifest["frames"]),
                }
            )

    if len(source_files) != len(condition_names):
        raise ValueError(
            f"Read {len(source_files)} conditions, expected {len(condition_names)}"
        )
    return model_names, condition_names, source_files


def load_physmodpo_sharded_tracker_candidate_file(
    source_file: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Load one PhysMoDPO condition and add explicit SONIC source metadata."""
    npz_path = source_file["npz_path"]
    with np.load(npz_path, allow_pickle=False) as npz_data:
        if tuple(npz_data.files) != PHYSMODPO_TRACKER_ARRAY_NAMES:
            raise ValueError(
                f"Unexpected arrays in {npz_path}: expected "
                f"{PHYSMODPO_TRACKER_ARRAY_NAMES}, found {tuple(npz_data.files)}"
            )
        payload = {
            array_name: np.array(npz_data[array_name], copy=True)
            for array_name in PHYSMODPO_TRACKER_ARRAY_NAMES
        }

    num_samples = int(source_file["num_samples"])
    num_frames = int(source_file["num_frames"])
    expected_shapes = {
        "joint_pos": (num_samples, num_frames, 29),
        "root_pos_w": (num_samples, num_frames, 3),
        "root_quat_w": (num_samples, num_frames, 4),
        "body_pos_w": (num_samples, num_frames, 30, 3),
    }
    for array_name, expected_shape in expected_shapes.items():
        array = payload[array_name]
        if array.shape != expected_shape:
            raise ValueError(
                f"Unexpected {array_name} shape in {npz_path}: "
                f"{array.shape}, expected {expected_shape}"
            )
        if array.dtype != np.float32:
            raise TypeError(
                f"Unexpected {array_name} dtype in {npz_path}: {array.dtype}, expected float32"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite values in {array_name} for {npz_path}")

    sample_axis = int(np.asarray(payload["sample_axis"]).reshape(()))
    if sample_axis != 0:
        raise ValueError(f"Expected sample_axis=0 in {npz_path}, found {sample_axis}")
    quaternion_norm_error = np.abs(
        np.linalg.norm(payload["root_quat_w"], axis=-1) - 1.0
    )  # (S, T) float32
    if float(quaternion_norm_error.max()) > 1e-4:
        raise ValueError(
            f"root_quat_w is not normalized in {npz_path}: "
            f"max norm error={float(quaternion_norm_error.max())}"
        )

    payload["fps"] = np.asarray(source_file["fps"], dtype=np.float32)
    payload["num_samples"] = np.asarray(num_samples, dtype=np.int32)
    payload["sample_indices"] = np.arange(num_samples, dtype=np.int32)  # (S,) int32
    return payload
