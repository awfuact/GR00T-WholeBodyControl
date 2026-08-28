"""Read PhysMoDPO's sharded minimal G1 tracker-candidate dataset."""

from __future__ import annotations

import csv
import json
import os
import re
import zipfile
from typing import Any

import numpy as np


PHYSMODPO_SHARDED_TRACKER_CANDIDATE_FORMAT = (
    "gvhmr_new_tracker_candidates_sharded_v1"
)
TRAINING_SET_VIDEO_SCENE_BALANCED_TRACKER_CANDIDATE_FORMAT = (
    "gvhmr_scene_balanced_tracker_candidates_v1"
)
TEST279_METRIC_TRACKER_CANDIDATE_FORMAT = (
    "test279_metric_tracker_candidates_consolidated_v1"
)
TEST279_CHECKPOINT_TRACKER_INPUT_FORMAT = "test279_checkpoint_tracker_inputs_v1"
SUPPORTED_PHYSMODPO_SHARDED_TRACKER_CANDIDATE_FORMATS = {
    PHYSMODPO_SHARDED_TRACKER_CANDIDATE_FORMAT,
    TRAINING_SET_VIDEO_SCENE_BALANCED_TRACKER_CANDIDATE_FORMAT,
    TEST279_METRIC_TRACKER_CANDIDATE_FORMAT,
    TEST279_CHECKPOINT_TRACKER_INPUT_FORMAT,
}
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


def _read_npz_array_names(npz_path: str) -> tuple[str, ...]:
    """Read NPZ array names without decompressing any array payload."""
    with zipfile.ZipFile(npz_path, "r") as npz_archive:
        archive_member_names = npz_archive.namelist()
    if any(not member_name.endswith(".npy") for member_name in archive_member_names):
        raise ValueError(f"Unexpected non-NPY member in {npz_path}")
    return tuple(member_name.removesuffix(".npy") for member_name in archive_member_names)


def _list_tracker_candidate_npz_file_names(
    shard_directory_path: str,
) -> list[str]:
    """Select tracker NPZs by their arrays so sidecar naming can change safely."""
    tracker_array_name_set = set(PHYSMODPO_TRACKER_ARRAY_NAMES)
    tracker_npz_file_names: list[str] = []
    for file_name in sorted(os.listdir(shard_directory_path)):
        npz_path = os.path.join(shard_directory_path, file_name)
        if not os.path.isfile(npz_path) or not file_name.endswith(".npz"):
            raise ValueError(
                f"Unexpected non-NPZ entry in {shard_directory_path}: {file_name}"
            )
        if set(_read_npz_array_names(npz_path)) == tracker_array_name_set:
            tracker_npz_file_names.append(file_name)
    return tracker_npz_file_names


def _read_numpy_array_header_from_npz(
    npz_path: str,
    array_name: str,
) -> tuple[tuple[int, ...], bool, np.dtype]:
    """Read one compressed NPY header without decompressing its array payload."""
    with zipfile.ZipFile(npz_path, "r") as npz_archive:
        with npz_archive.open(f"{array_name}.npy", "r") as array_file:
            numpy_format_version = np.lib.format.read_magic(array_file)
            if numpy_format_version == (1, 0):
                return np.lib.format.read_array_header_1_0(array_file)
            if numpy_format_version in {(2, 0), (3, 0)}:
                return np.lib.format.read_array_header_2_0(array_file)
            raise ValueError(
                f"Unsupported NPY format version {numpy_format_version} in {npz_path}"
            )


def _read_training_set_video_frame_counts(
    *,
    dataset_directory: str,
    manifest: dict[str, Any],
    condition_count: int,
) -> list[int]:
    """Read variable sequence lengths from the selected condition NPZ headers."""
    condition_mapping_path = os.path.join(
        dataset_directory,
        str(manifest["condition_mapping"]),
    )
    with open(condition_mapping_path, newline="", encoding="utf-8") as mapping_file:
        condition_rows = list(csv.DictReader(mapping_file))
    if len(condition_rows) != condition_count:
        raise ValueError(
            f"Condition mapping has {len(condition_rows)} rows; expected "
            f"{condition_count}: {condition_mapping_path}"
        )

    frame_counts: list[int] = []
    for expected_condition_index, condition_row in enumerate(condition_rows):
        condition_index = int(condition_row["condition_index"])
        if condition_index != expected_condition_index:
            raise ValueError(
                f"Unexpected condition index {condition_index} at row "
                f"{expected_condition_index} in {condition_mapping_path}"
            )
        npz_path = os.path.join(dataset_directory, condition_row["output_path"])
        joint_pos_shape, is_fortran_ordered, joint_pos_dtype = (
            _read_numpy_array_header_from_npz(npz_path, "joint_pos")
        )
        if (
            len(joint_pos_shape) != 3
            or joint_pos_shape[0] != int(manifest["candidates_per_condition"])
            or joint_pos_shape[2] != 29
        ):
            raise ValueError(
                f"Unexpected joint_pos shape in {npz_path}: {joint_pos_shape}"
            )
        if is_fortran_ordered:
            raise ValueError(f"Fortran-ordered joint_pos is unsupported: {npz_path}")
        if joint_pos_dtype != np.dtype(np.float32):
            raise TypeError(
                f"Unexpected joint_pos dtype in {npz_path}: {joint_pos_dtype}"
            )
        frame_counts.append(int(joint_pos_shape[1]))
    return frame_counts


def _read_physmodpo_tracker_manifest(
    shards_root: str,
) -> tuple[str, dict[str, Any], list[int]]:
    manifest_path = os.path.join(os.path.dirname(shards_root), "manifest.json")
    with open(manifest_path, encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)

    manifest_format = manifest.get("format")
    if manifest_format not in SUPPORTED_PHYSMODPO_SHARDED_TRACKER_CANDIDATE_FORMATS:
        raise ValueError(
            f"Unexpected PhysMoDPO tracker format in {manifest_path}: "
            f"{manifest_format!r}"
        )
    world_up = manifest.get("world_up")
    if world_up is None and manifest.get("coordinate_system") == "z-up":
        world_up = "z"
    if world_up != "z":
        raise ValueError(f"Expected world_up='z' in {manifest_path}")
    if manifest.get("quaternion_order") != "wxyz":
        raise ValueError(f"Expected quaternion_order='wxyz' in {manifest_path}")
    if int(manifest.get("sample_axis", -1)) != 0:
        raise ValueError(f"Expected sample_axis=0 in {manifest_path}")
    tracker_array_names = manifest.get(
        "tracker_keys", manifest.get("tracker_fields", ())
    )
    if tuple(tracker_array_names) != PHYSMODPO_TRACKER_ARRAY_NAMES:
        raise ValueError(
            f"Unexpected tracker arrays in {manifest_path}: {tracker_array_names!r}"
        )

    condition_count_value = manifest.get(
        "source_num_conditions", manifest.get("condition_count")
    )
    if (
        condition_count_value is None
        and manifest_format
        == TRAINING_SET_VIDEO_SCENE_BALANCED_TRACKER_CANDIDATE_FORMAT
    ):
        condition_count_value = manifest.get("completed_conditions")
    if condition_count_value is None:
        raise KeyError(f"Missing condition count in {manifest_path}")
    condition_count = int(condition_count_value)
    if (
        manifest_format
        == TRAINING_SET_VIDEO_SCENE_BALANCED_TRACKER_CANDIDATE_FORMAT
        and int(manifest["selection"]["total_conditions"]) != condition_count
    ):
        raise ValueError(f"Training-set condition count mismatch in {manifest_path}")
    completed_condition_count = manifest.get("completed_output_conditions")
    if (
        completed_condition_count is not None
        and int(completed_condition_count) != condition_count
    ):
        raise ValueError(f"PhysMoDPO tracker export is incomplete: {manifest_path}")
    completed_shard_count = manifest.get("completed_output_shards")
    manifest_shard_count = manifest.get("shard_count")
    if (
        completed_shard_count is not None
        and manifest_shard_count is not None
        and int(completed_shard_count) != int(manifest_shard_count)
    ):
        raise ValueError(f"PhysMoDPO tracker shard export is incomplete: {manifest_path}")
    samples_per_condition_value = manifest.get(
        "samples_per_condition", manifest.get("candidates_per_condition")
    )
    if samples_per_condition_value is None:
        raise KeyError(f"Missing samples_per_condition in {manifest_path}")
    samples_per_condition = int(samples_per_condition_value)
    candidates_per_condition_value = manifest.get("candidates_per_condition")
    if (
        candidates_per_condition_value is not None
        and int(candidates_per_condition_value) != samples_per_condition
    ):
        raise ValueError(f"Inconsistent candidate counts in {manifest_path}")
    if samples_per_condition <= 0:
        raise ValueError(f"Invalid shape metadata in {manifest_path}")

    condition_records = manifest.get("conditions")
    if condition_records is None:
        if (
            manifest_format
            == TRAINING_SET_VIDEO_SCENE_BALANCED_TRACKER_CANDIDATE_FORMAT
        ):
            frame_counts = _read_training_set_video_frame_counts(
                dataset_directory=os.path.dirname(shards_root),
                manifest=manifest,
                condition_count=condition_count,
            )
        elif "frames" not in manifest or manifest["frames"] is None:
            raise KeyError(f"Missing frame metadata in {manifest_path}")
        else:
            frame_counts = [int(manifest["frames"])] * condition_count
    else:
        if len(condition_records) != condition_count:
            raise ValueError(f"Condition record count mismatch in {manifest_path}")
        frame_counts = []
        for expected_condition_index, condition_record in enumerate(condition_records):
            condition_index = int(condition_record["condition_index"])
            if condition_index != expected_condition_index:
                raise ValueError(
                    f"Unexpected condition index {condition_index} at position "
                    f"{expected_condition_index} in {manifest_path}"
                )
            frame_counts.append(int(condition_record["frames"]))
    if any(frame_count <= 0 for frame_count in frame_counts):
        raise ValueError(f"Invalid frame metadata in {manifest_path}")
    return manifest_path, manifest, frame_counts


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

    manifest_path, manifest, frame_counts = _read_physmodpo_tracker_manifest(
        shards_root
    )
    total_condition_count_value = manifest.get("source_num_conditions")
    if total_condition_count_value is None:
        total_condition_count_value = manifest.get(
            "condition_count", manifest.get("completed_conditions")
        )
    if total_condition_count_value is None:
        raise KeyError(f"Missing condition count in {manifest_path}")
    total_condition_count = int(total_condition_count_value)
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

    manifest_shard_count = manifest.get("shard_count")
    if manifest_shard_count is not None and len(shard_ranges) != int(
        manifest_shard_count
    ):
        raise ValueError(
            f"Found {len(shard_ranges)} shard directories but manifest declares "
            f"{manifest_shard_count}"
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

    dataset_directory = os.path.dirname(shards_root)
    experiment_directory = (
        os.path.dirname(dataset_directory)
        if os.path.basename(dataset_directory) == "tracker_candidates_minimal"
        else dataset_directory
    )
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

        tracker_npz_file_names = _list_tracker_candidate_npz_file_names(
            shard_directory_path
        )
        expected_npz_file_names = [
            f"condition_{condition_index:06d}.npz"
            for condition_index in range(shard_start, shard_end)
        ]
        if tracker_npz_file_names != expected_npz_file_names:
            raise ValueError(
                f"Unexpected tracker condition files in {shard_directory_path}: "
                f"expected={expected_npz_file_names}, found={tracker_npz_file_names}"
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
                    "num_samples": int(
                        manifest.get(
                            "samples_per_condition",
                            manifest.get("candidates_per_condition"),
                        )
                    ),
                    "num_frames": frame_counts[condition_index],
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
