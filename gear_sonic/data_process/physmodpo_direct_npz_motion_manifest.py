"""Compact manifests for reading PhysMoDPO tracker candidates directly from NPZ."""

from __future__ import annotations

import json
import os
from typing import Any

from gear_sonic.data_process.bedlam_sharded_normalized_x0_candidate_reader import (
    BEDLAM_SHARDED_NORMALIZED_X0_MOTION_MANIFEST_FORMAT,
)
from gear_sonic.data_process.physmodpo_sharded_tracker_candidate_reader import (
    PHYSMODPO_SOURCE_FORMAT,
    read_physmodpo_sharded_tracker_candidate_files,
)


PHYSMODPO_DIRECT_NPZ_MANIFEST_FORMAT = "physmodpo_direct_npz_motion_v1"
SMALL_MULTI_MODEL_SHARDED_TRACKER_DIRECT_NPZ_MANIFEST_FORMAT = (
    "small_multi_model_sharded_tracker_direct_npz_v1"
)
SUPPORTED_DIRECT_NPZ_MOTION_MANIFEST_FORMATS = {
    PHYSMODPO_DIRECT_NPZ_MANIFEST_FORMAT,
    SMALL_MULTI_MODEL_SHARDED_TRACKER_DIRECT_NPZ_MANIFEST_FORMAT,
    BEDLAM_SHARDED_NORMALIZED_X0_MOTION_MANIFEST_FORMAT,
}


def _atomic_json_dump(value: Any, output_path: str) -> None:
    temporary_output_path = output_path + ".tmp"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(temporary_output_path, "w", encoding="utf-8") as output_file:
        json.dump(value, output_file, indent=2, ensure_ascii=False)
    os.replace(temporary_output_path, output_path)


def build_physmodpo_direct_npz_motion_manifest(
    *,
    shards_root: str,
    source_fps: float,
    condition_start: int,
    condition_end: int,
) -> dict[str, Any]:
    """Describe one condition range without expanding it into per-sample files."""
    model_names, condition_names, source_files = (
        read_physmodpo_sharded_tracker_candidate_files(
            shards_root=shards_root,
            source_fps=source_fps,
            condition_start=condition_start,
            condition_end=condition_end,
        )
    )
    if len(model_names) != 1:
        raise ValueError(f"Expected one PhysMoDPO model, found {model_names}")

    samples_per_condition_values = {
        int(source_file["num_samples"]) for source_file in source_files
    }
    num_frames_values = sorted(
        {int(source_file["num_frames"]) for source_file in source_files}
    )
    if len(samples_per_condition_values) != 1:
        raise ValueError("PhysMoDPO sample counts are not uniform")
    samples_per_condition = samples_per_condition_values.pop()
    num_frames = num_frames_values[0] if len(num_frames_values) == 1 else None

    conditions = [
        {
            "model_name": source_file["model_name"],
            "condition_index": int(source_file["condition_index"]),
            "condition_name": source_file["condition_name"],
            "condition_index_width": int(source_file["condition_index_width"]),
            "npz_path": os.path.abspath(source_file["npz_path"]),
            "fps": float(source_file["fps"]),
            "num_samples": int(source_file["num_samples"]),
            "num_frames": int(source_file["num_frames"]),
        }
        for source_file in source_files
    ]
    return {
        "format_version": 2,
        "format": PHYSMODPO_DIRECT_NPZ_MANIFEST_FORMAT,
        "dataset_layout": PHYSMODPO_SOURCE_FORMAT,
        "dataset_root": os.path.abspath(shards_root),
        "model_names": model_names,
        "condition_names": condition_names,
        "model_count": len(model_names),
        "condition_count": len(conditions),
        "samples_per_condition": samples_per_condition,
        "motion_count": len(conditions) * samples_per_condition,
        "num_frames": num_frames,
        "variable_num_frames": len(num_frames_values) > 1,
        "frame_count_range": [num_frames_values[0], num_frames_values[-1]],
        "source_fps": float(source_fps),
        "conditions": conditions,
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


def save_physmodpo_direct_npz_motion_manifest(
    manifest: dict[str, Any],
    output_path: str,
) -> None:
    _atomic_json_dump(manifest, os.path.abspath(output_path))


def slice_physmodpo_direct_npz_motion_manifest(
    manifest: dict[str, Any],
    *,
    condition_start: int,
    condition_end: int,
) -> dict[str, Any]:
    """Select an absolute condition-index range from an already indexed dataset."""
    selected_conditions = [
        condition
        for condition in manifest["conditions"]
        if condition_start <= int(condition["condition_index"]) < condition_end
    ]
    if len(selected_conditions) != condition_end - condition_start:
        raise ValueError(
            f"Direct NPZ manifest does not cover [{condition_start}, {condition_end})"
        )
    sliced_manifest = dict(manifest)
    sliced_manifest["condition_names"] = [
        condition["condition_name"] for condition in selected_conditions
    ]
    sliced_manifest["condition_count"] = len(selected_conditions)
    sliced_manifest["motion_count"] = len(selected_conditions) * int(
        manifest["samples_per_condition"]
    )
    selected_num_frames_values = sorted(
        {int(condition["num_frames"]) for condition in selected_conditions}
    )
    sliced_manifest["num_frames"] = (
        selected_num_frames_values[0]
        if len(selected_num_frames_values) == 1
        else None
    )
    sliced_manifest["variable_num_frames"] = len(selected_num_frames_values) > 1
    sliced_manifest["frame_count_range"] = [
        selected_num_frames_values[0],
        selected_num_frames_values[-1],
    ]
    sliced_manifest["conditions"] = selected_conditions
    return sliced_manifest


def load_physmodpo_direct_npz_motion_manifest(manifest_path: str) -> dict[str, Any]:
    manifest = load_direct_npz_motion_manifest(manifest_path)
    if manifest.get("format") != PHYSMODPO_DIRECT_NPZ_MANIFEST_FORMAT:
        raise ValueError(f"Unexpected PhysMoDPO direct NPZ format: {manifest_path}")
    return manifest


def load_direct_npz_motion_manifest(manifest_path: str) -> dict[str, Any]:
    """Load either supported direct-NPZ manifest without changing its motion order."""
    with open(manifest_path, encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    if not is_direct_npz_motion_manifest(manifest):
        raise ValueError(f"Unexpected direct NPZ manifest format: {manifest_path}")
    if int(manifest.get("format_version", -1)) != 2:
        raise ValueError(f"Unexpected direct NPZ manifest version: {manifest_path}")
    expected_condition_record_count = int(manifest["model_count"]) * int(
        manifest["condition_count"]
    )
    if len(manifest["conditions"]) != expected_condition_record_count:
        raise ValueError(f"Condition count mismatch in {manifest_path}")
    if int(manifest["motion_count"]) != expected_condition_record_count * int(
        manifest["samples_per_condition"]
    ):
        raise ValueError(f"Motion count mismatch in {manifest_path}")
    return manifest


def is_direct_npz_motion_manifest(manifest: dict[str, Any]) -> bool:
    return manifest.get("format") in SUPPORTED_DIRECT_NPZ_MOTION_MANIFEST_FORMATS


def is_bedlam_sharded_normalized_x0_motion_manifest(
    manifest: dict[str, Any],
) -> bool:
    return (
        manifest.get("format")
        == BEDLAM_SHARDED_NORMALIZED_X0_MOTION_MANIFEST_FORMAT
    )


def expand_physmodpo_direct_npz_motion_records(
    manifest: dict[str, Any],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Expand compact condition metadata into deterministic per-sample records."""
    samples_per_condition = int(manifest["samples_per_condition"])
    motion_records: list[dict[str, Any]] = []
    for condition in manifest["conditions"]:
        condition_index = int(condition["condition_index"])
        condition_index_width = int(condition["condition_index_width"])
        if int(condition["num_samples"]) != samples_per_condition:
            raise ValueError(
                f"Condition {condition_index} contains {condition['num_samples']} samples, "
                f"expected {samples_per_condition}"
            )
        for sample_offset in range(samples_per_condition):
            motion_key = (
                f"{condition['model_name']}__"
                f"condition_{condition_index:0{condition_index_width}d}__"
                f"sample_{sample_offset:03d}"
            )
            motion_record = {
                "motion_key": motion_key,
                "model_name": condition["model_name"],
                "condition_index": condition_index,
                "condition_name": condition["condition_name"],
                "sample_offset": sample_offset,
                "source_sample_index": sample_offset,
                "num_frames": int(condition["num_frames"]),
                "fps": float(condition["fps"]),
            }
            if is_bedlam_sharded_normalized_x0_motion_manifest(manifest):
                motion_record["source_pt"] = condition["source_pt"]
                motion_record["source_record_index"] = int(
                    condition["source_record_index"]
                )
                motion_record["padded_num_frames"] = int(
                    condition["padded_num_frames"]
                )
            else:
                motion_record["source_npz"] = condition["npz_path"]
            motion_records.append(motion_record)
    motion_records.sort(key=lambda record: record["motion_key"])
    motion_keys = [record["motion_key"] for record in motion_records]
    if len(motion_keys) != int(manifest["motion_count"]):
        raise ValueError("Expanded direct NPZ motion count does not match the manifest")
    if motion_keys != sorted(motion_keys) or len(set(motion_keys)) != len(motion_keys):
        raise ValueError("Expanded direct NPZ motion keys are not sorted and unique")
    return motion_keys, motion_records


def get_motion_keys_and_records_from_manifest(
    manifest: dict[str, Any],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Return one deterministic per-motion view for legacy and direct manifests."""
    if is_direct_npz_motion_manifest(manifest):
        return expand_physmodpo_direct_npz_motion_records(manifest)

    motion_keys = list(manifest["motion_keys"])
    motion_records = list(manifest["motions"])
    record_motion_keys = [record["motion_key"] for record in motion_records]
    if record_motion_keys != motion_keys:
        raise ValueError("Manifest motions and motion_keys are not in the same order")
    return motion_keys, motion_records
