#!/usr/bin/env python3
"""Convert a model/condition grid of batched G1 samples into SONIC motion-lib files."""

from __future__ import annotations

import argparse
import json
import os
import traceback
from typing import Any

import joblib
import numpy as np
from scipy.spatial import transform
import torch

from gear_sonic.data_process.convert_soma_csv_to_motion_lib import DOF_AXIS, MJ_TO_IL
from gear_sonic.data_process.physmodpo_sharded_tracker_candidate_reader import (
    PHYSMODPO_SOURCE_FORMAT,
    load_physmodpo_sharded_tracker_candidate_file,
    read_physmodpo_sharded_tracker_candidate_files,
)


MODEL_CONDITION_GRID_SOURCE_FORMAT = "model_condition_grid"
SUPPORTED_DATASET_LAYOUTS = (
    MODEL_CONDITION_GRID_SOURCE_FORMAT,
    PHYSMODPO_SOURCE_FORMAT,
)
STANDARD_BATCHED_G1_ARRAY_NAMES = (
    "joint_pos",
    "root_pos_w",
    "root_quat_w",
    "body_pos_w",
    "fps",
    "num_samples",
    "sample_indices",
    "sample_axis",
)


# MuJoCo body indices for the two ankle-roll links. Each foot has four spherical
# contact geoms whose local centers/radius are defined in g1_29dof_rev_1_0.xml.
MUJOCO_ANKLE_ROLL_BODY_INDICES = np.asarray([6, 12], dtype=np.int64)
FOOT_CONTACT_SPHERE_CENTERS_M = np.asarray(
    [
        [-0.05, 0.025, -0.03],
        [-0.05, -0.025, -0.03],
        [0.12, 0.03, -0.03],
        [0.12, -0.03, -0.03],
    ],
    dtype=np.float32,
)
FOOT_CONTACT_SPHERE_RADIUS_M = 0.005

# Indexing an IsaacLab-ordered body tensor with this array produces MuJoCo/MJCF order.
# This cannot be imported from robots/g1.py in a preprocessing-only process because that
# module imports IsaacLab and requires an initialized Isaac Sim Python environment.
ISAACLAB_TO_MUJOCO_BODY = np.asarray(
    [
        0,
        1,
        4,
        7,
        10,
        14,
        18,
        2,
        5,
        8,
        11,
        15,
        19,
        3,
        6,
        9,
        12,
        16,
        20,
        22,
        24,
        26,
        28,
        13,
        17,
        21,
        23,
        25,
        27,
        29,
    ],
    dtype=np.int64,
)


def _sorted_subdirectory_names(directory_path: str) -> list[str]:
    entry_names = sorted(os.listdir(directory_path))
    return [
        entry_name
        for entry_name in entry_names
        if os.path.isdir(os.path.join(directory_path, entry_name))
    ]


def _find_condition_npz(condition_directory: str) -> str:
    entry_names = sorted(os.listdir(condition_directory))
    npz_names = [entry_name for entry_name in entry_names if entry_name.endswith(".npz")]
    if len(npz_names) != 1:
        raise ValueError(
            f"Expected exactly one .npz in {condition_directory}, found {len(npz_names)}"
        )
    return os.path.join(condition_directory, npz_names[0])


def discover_source_files(dataset_root: str) -> tuple[list[str], list[str], list[dict[str, str]]]:
    """Discover a model/condition grid in deterministic order."""
    model_names = _sorted_subdirectory_names(dataset_root)
    if not model_names:
        raise ValueError(f"No model directories found in {dataset_root}")

    condition_names_by_model: dict[str, list[str]] = {}
    source_files: list[dict[str, str]] = []
    for model_name in model_names:
        model_directory = os.path.join(dataset_root, model_name)
        condition_names = _sorted_subdirectory_names(model_directory)
        if not condition_names:
            raise ValueError(f"No condition directories found for model {model_name}")
        condition_names_by_model[model_name] = condition_names
        for condition_index, condition_name in enumerate(condition_names):
            condition_directory = os.path.join(model_directory, condition_name)
            source_files.append(
                {
                    "source_format": MODEL_CONDITION_GRID_SOURCE_FORMAT,
                    "model_name": model_name,
                    "condition_index": condition_index,
                    "condition_name": condition_name,
                    "condition_index_width": 3,
                    "npz_path": _find_condition_npz(condition_directory),
                }
            )

    reference_condition_names = condition_names_by_model[model_names[0]]
    for model_name in model_names[1:]:
        if condition_names_by_model[model_name] != reference_condition_names:
            raise ValueError(
                f"Condition directories differ between {model_names[0]} and {model_name}"
            )

    return model_names, reference_condition_names, source_files


def load_batched_g1_motion_source_file(source_file: dict[str, Any]) -> dict[str, np.ndarray]:
    """Load one condition using its layout-specific reader."""
    if source_file["source_format"] == PHYSMODPO_SOURCE_FORMAT:
        return load_physmodpo_sharded_tracker_candidate_file(source_file)
    if source_file["source_format"] != MODEL_CONDITION_GRID_SOURCE_FORMAT:
        raise ValueError(f"Unsupported source format: {source_file['source_format']}")

    npz_path = source_file["npz_path"]
    with np.load(npz_path, allow_pickle=False) as npz_data:
        missing_keys = sorted(set(STANDARD_BATCHED_G1_ARRAY_NAMES) - set(npz_data.files))
        if missing_keys:
            raise KeyError(f"Missing required arrays in {npz_path}: {missing_keys}")
        return {
            array_name: np.array(npz_data[array_name], copy=True)
            for array_name in STANDARD_BATCHED_G1_ARRAY_NAMES
        }


def _validate_npz_shapes(
    npz_data: dict[str, np.ndarray], npz_path: str
) -> tuple[int, int, float]:
    missing_keys = sorted(set(STANDARD_BATCHED_G1_ARRAY_NAMES) - set(npz_data))
    if missing_keys:
        raise KeyError(f"Missing required arrays in {npz_path}: {missing_keys}")

    joint_pos = npz_data["joint_pos"]  # (S, T, 29) float32
    root_pos_w = npz_data["root_pos_w"]  # (S, T, 3) float32, meters, Z-up
    root_quat_w = npz_data["root_quat_w"]  # (S, T, 4) float32, wxyz
    body_pos_w = npz_data["body_pos_w"]  # (S, T, 30, 3) float32, IsaacLab order
    sample_indices = npz_data["sample_indices"]  # (S,) int32

    num_samples = int(npz_data["num_samples"].item())
    sample_axis = int(npz_data["sample_axis"].item())
    fps = float(npz_data["fps"].item())
    if sample_axis != 0:
        raise ValueError(f"Expected sample_axis=0 in {npz_path}, found {sample_axis}")
    if num_samples <= 0:
        raise ValueError(f"Expected at least one sample in {npz_path}, found {num_samples}")
    if joint_pos.ndim != 3 or joint_pos.shape[0] != num_samples or joint_pos.shape[2] != 29:
        raise ValueError(f"Unexpected joint_pos shape in {npz_path}: {joint_pos.shape}")

    num_frames = joint_pos.shape[1]
    expected_shapes = {
        "root_pos_w": (num_samples, num_frames, 3),
        "root_quat_w": (num_samples, num_frames, 4),
        "body_pos_w": (num_samples, num_frames, 30, 3),
        "sample_indices": (num_samples,),
    }
    actual_arrays = {
        "root_pos_w": root_pos_w,
        "root_quat_w": root_quat_w,
        "body_pos_w": body_pos_w,
        "sample_indices": sample_indices,
    }
    for array_name, expected_shape in expected_shapes.items():
        if actual_arrays[array_name].shape != expected_shape:
            raise ValueError(
                f"Unexpected {array_name} shape in {npz_path}: "
                f"{actual_arrays[array_name].shape}, expected {expected_shape}"
            )

    for array_name in ("joint_pos", "root_pos_w", "root_quat_w", "body_pos_w"):
        if not np.isfinite(npz_data[array_name]).all():
            raise ValueError(f"Non-finite values in {array_name} for {npz_path}")

    quaternion_norms = np.linalg.norm(root_quat_w, axis=-1)  # (S, T) float32
    max_quaternion_norm_error = float(np.abs(quaternion_norms - 1.0).max())
    if max_quaternion_norm_error > 1e-4:
        raise ValueError(
            f"root_quat_w is not normalized in {npz_path}: "
            f"max norm error={max_quaternion_norm_error}"
        )

    return num_samples, num_frames, fps


def _sample_indices(length: int, maximum_count: int) -> np.ndarray:
    if length <= maximum_count:
        return np.arange(length, dtype=np.int64)
    return np.unique(np.linspace(0, length - 1, maximum_count, dtype=np.int64))


def validate_coordinate_convention(
    source_files: list[dict[str, str]],
    maximum_samples_per_file: int,
    maximum_frames_per_file: int,
    tolerance_m: float,
) -> dict[str, Any]:
    """Verify coordinate/order assumptions by reconstructing stored body positions with G1 FK."""
    from gear_sonic.data_process.convert_soma_csv_to_motion_lib import init_humanoid_fk

    humanoid_fk = init_humanoid_fk()
    per_file_results: list[dict[str, Any]] = []
    global_max_initial_frame_error_m = 0.0
    initial_frame_error_sum = 0.0
    validated_initial_body_position_count = 0
    sampled_trajectory_max_error_m = 0.0
    sampled_trajectory_error_sum = 0.0
    validated_sampled_trajectory_body_position_count = 0
    root_body_max_error_m = 0.0
    root_body_error_sum = 0.0
    root_body_position_count = 0

    for source_file in source_files:
        npz_path = source_file["npz_path"]
        npz_data = load_batched_g1_motion_source_file(source_file)
        num_samples, num_frames, _ = _validate_npz_shapes(npz_data, npz_path)
        sample_indices = _sample_indices(num_samples, maximum_samples_per_file)
        frame_indices = _sample_indices(num_frames, maximum_frames_per_file)

        root_pos_w = torch.from_numpy(
            npz_data["root_pos_w"][sample_indices][:, frame_indices]
        ).float()  # (Sv, Tv, 3) float32 CPU, meters
        root_quat_wxyz = torch.from_numpy(
            npz_data["root_quat_w"][sample_indices][:, frame_indices]
        ).float()  # (Sv, Tv, 4) float32 CPU, wxyz
        joint_pos_isaaclab = torch.from_numpy(
            npz_data["joint_pos"][sample_indices][:, frame_indices]
        ).float()  # (Sv, Tv, 29) float32 CPU, radians
        joint_pos_mujoco = joint_pos_isaaclab[..., MJ_TO_IL]  # (Sv, Tv, 29) float32 CPU
        body_pos_isaaclab = torch.from_numpy(
            npz_data["body_pos_w"][sample_indices][:, frame_indices]
        ).float()  # (Sv, Tv, 30, 3) float32 CPU, meters
        body_pos_mujoco = body_pos_isaaclab[
            ..., ISAACLAB_TO_MUJOCO_BODY, :
        ]  # (Sv, Tv, 30, 3) float32 CPU, meters
        root_body_error_m = torch.linalg.vector_norm(
            body_pos_isaaclab[..., 0, :] - root_pos_w,
            dim=-1,
        )  # (Sv, Tv) float32 CPU, meters

        qpos_mujoco = torch.cat(
            [root_pos_w, root_quat_wxyz, joint_pos_mujoco], dim=-1
        )  # (Sv, Tv, 36) float32 CPU
        reconstructed_body_pos_mujoco, _ = humanoid_fk.qpos_to_global_transforms(
            qpos_mujoco,
            root_quat_wxyz=True,
            use_parallel_fk=True,
        )  # (Sv, Tv, 30, 3) float32 CPU, meters
        body_position_error_m = torch.linalg.vector_norm(
            reconstructed_body_pos_mujoco - body_pos_mujoco,
            dim=-1,
        )  # (Sv, Tv, 30) float32 CPU, meters

        # Frame zero is shared by the generator outputs and provides an exact convention
        # check. Later body_pos_w frames are a separate auxiliary prediction and are not
        # guaranteed to be FK-consistent with root_pos_w/root_quat_w/joint_pos.
        initial_frame_error_m = body_position_error_m[:, 0, :]  # (Sv, 30) float32 CPU
        file_max_initial_frame_error_m = float(initial_frame_error_m.max().item())
        file_mean_initial_frame_error_m = float(initial_frame_error_m.mean().item())
        global_max_initial_frame_error_m = max(
            global_max_initial_frame_error_m,
            file_max_initial_frame_error_m,
        )
        initial_frame_error_sum += float(initial_frame_error_m.sum().item())
        validated_initial_body_position_count += initial_frame_error_m.numel()

        file_max_sampled_trajectory_error_m = float(body_position_error_m.max().item())
        file_mean_sampled_trajectory_error_m = float(body_position_error_m.mean().item())
        sampled_trajectory_max_error_m = max(
            sampled_trajectory_max_error_m,
            file_max_sampled_trajectory_error_m,
        )
        sampled_trajectory_error_sum += float(body_position_error_m.sum().item())
        validated_sampled_trajectory_body_position_count += body_position_error_m.numel()

        file_max_root_body_error_m = float(root_body_error_m.max().item())
        file_mean_root_body_error_m = float(root_body_error_m.mean().item())
        root_body_max_error_m = max(root_body_max_error_m, file_max_root_body_error_m)
        root_body_error_sum += float(root_body_error_m.sum().item())
        root_body_position_count += root_body_error_m.numel()
        per_file_results.append(
            {
                "model_name": source_file["model_name"],
                "condition_name": source_file["condition_name"],
                "npz_path": npz_path,
                "validated_sample_count": int(len(sample_indices)),
                "validated_frame_count_per_sample": int(len(frame_indices)),
                "mean_initial_frame_fk_body_position_error_m": (
                    file_mean_initial_frame_error_m
                ),
                "max_initial_frame_fk_body_position_error_m": (
                    file_max_initial_frame_error_m
                ),
                "mean_sampled_trajectory_fk_body_position_error_m": (
                    file_mean_sampled_trajectory_error_m
                ),
                "max_sampled_trajectory_fk_body_position_error_m": (
                    file_max_sampled_trajectory_error_m
                ),
                "mean_sampled_root_vs_body_pelvis_error_m": file_mean_root_body_error_m,
                "max_sampled_root_vs_body_pelvis_error_m": file_max_root_body_error_m,
            }
        )

    mean_initial_frame_error_m = (
        initial_frame_error_sum / validated_initial_body_position_count
    )
    mean_sampled_trajectory_error_m = (
        sampled_trajectory_error_sum / validated_sampled_trajectory_body_position_count
    )
    mean_root_body_error_m = root_body_error_sum / root_body_position_count
    if global_max_initial_frame_error_m > tolerance_m:
        raise ValueError(
            "Batched G1 coordinate validation failed: "
            f"max initial-frame FK body-position error "
            f"{global_max_initial_frame_error_m:.8f} m exceeds "
            f"tolerance {tolerance_m:.8f} m"
        )

    return {
        "coordinate_convention": {
            "linear_unit": "meter",
            "world_up_axis": "+Z",
            "root_quaternion_component_order": "wxyz",
            "root_quaternion_semantics": "local G1 root orientation in world frame",
            "joint_pos_order": "IsaacLab G1 29-DOF order",
            "body_pos_order": "IsaacLab G1 30-body order",
            "motion_lib_joint_and_body_order": "MuJoCo/MJCF G1 order",
            "conversion": "IsaacLab order -> MuJoCo order; no spatial-axis transform",
            "canonical_motion_fields": ["root_pos_w", "root_quat_w", "joint_pos"],
            "body_pos_w_usage": (
                "Coordinate-convention validation only; not used to build motion-lib files"
            ),
        },
        "validation_tolerance_m": tolerance_m,
        "validated_source_file_count": len(source_files),
        "validated_initial_body_position_count": validated_initial_body_position_count,
        "mean_initial_frame_fk_body_position_error_m": mean_initial_frame_error_m,
        "max_initial_frame_fk_body_position_error_m": global_max_initial_frame_error_m,
        "validated_sampled_trajectory_body_position_count": (
            validated_sampled_trajectory_body_position_count
        ),
        "mean_sampled_trajectory_fk_body_position_error_m": (
            mean_sampled_trajectory_error_m
        ),
        "max_sampled_trajectory_fk_body_position_error_m": (
            sampled_trajectory_max_error_m
        ),
        "mean_sampled_root_vs_body_pelvis_error_m": mean_root_body_error_m,
        "max_sampled_root_vs_body_pelvis_error_m": root_body_max_error_m,
        "diagnostic_note": (
            "body_pos_w is FK-consistent with root_pos_w, root_quat_w, and joint_pos "
            "over the sampled trajectory."
            if sampled_trajectory_max_error_m <= tolerance_m
            else "body_pos_w diverges from the canonical qpos fields after frame zero. "
            "The evaluator intentionally reconstructs motion from root_pos_w, "
            "root_quat_w, and joint_pos."
        ),
        "per_file": per_file_results,
    }


def _convert_sample_to_motion_entry(
    joint_pos_isaaclab: np.ndarray,
    root_pos_w: np.ndarray,
    root_quat_wxyz: np.ndarray,
    fps: float,
) -> dict[str, Any]:
    num_frames = joint_pos_isaaclab.shape[0]
    joint_pos_mujoco = joint_pos_isaaclab[:, MJ_TO_IL]  # (T, 29) float32, radians
    root_quat_xyzw = root_quat_wxyz[:, [1, 2, 3, 0]]  # (T, 4) float32, xyzw

    pose_aa = np.zeros((num_frames, 30, 3), dtype=np.float32)  # (T, 30, 3) float32
    pose_aa[:, 0, :] = transform.Rotation.from_quat(root_quat_xyzw).as_rotvec().astype(
        np.float32
    )
    pose_aa[:, 1:, :] = (
        DOF_AXIS[None, :, :] * joint_pos_mujoco[:, :, None]
    )  # (T, 29, 3) float32

    return {
        "root_trans_offset": root_pos_w.astype(np.float32),  # (T, 3) float32, meters
        "pose_aa": pose_aa,  # (T, 30, 3) float32, axis-angle radians
        "dof": joint_pos_mujoco.astype(np.float32),  # (T, 29) float32, radians
        "root_rot": root_quat_xyzw.astype(np.float32),  # (T, 4) float32, xyzw
        "smpl_joints": np.zeros((num_frames, 24, 3), dtype=np.float32),
        "fps": float(fps),
    }


def _compute_initial_support_grounding_offsets(
    joint_pos_isaaclab: np.ndarray,
    root_pos_w: np.ndarray,
    root_quat_wxyz: np.ndarray,
    humanoid_fk: Any,
) -> np.ndarray:
    """Return one constant root-Z shift per sample that places the lowest foot contact at Z=0."""
    joint_pos_mujoco = joint_pos_isaaclab[:, 0, MJ_TO_IL]  # (S, 29) float32, radians
    initial_qpos_mujoco = torch.cat(
        [
            torch.from_numpy(root_pos_w[:, 0]).float(),  # (S, 3) float32 CPU, meters
            torch.from_numpy(root_quat_wxyz[:, 0]).float(),  # (S, 4) float32 CPU, wxyz
            torch.from_numpy(joint_pos_mujoco).float(),  # (S, 29) float32 CPU, radians
        ],
        dim=-1,
    )  # (S, 36) float32 CPU
    initial_body_pos_mujoco, initial_body_rot_mujoco = (
        humanoid_fk.qpos_to_global_transforms(
            initial_qpos_mujoco,
            root_quat_wxyz=True,
            use_parallel_fk=True,
        )
    )

    foot_body_pos = initial_body_pos_mujoco[
        :, MUJOCO_ANKLE_ROLL_BODY_INDICES
    ]  # (S, 2, 3) float32 CPU, meters
    foot_body_rot = initial_body_rot_mujoco[
        :, MUJOCO_ANKLE_ROLL_BODY_INDICES
    ]  # (S, 2, 3, 3) float32 CPU
    contact_centers_local = torch.from_numpy(
        FOOT_CONTACT_SPHERE_CENTERS_M
    )  # (4, 3) float32 CPU, meters
    contact_centers_world = foot_body_pos[:, :, None, :] + torch.einsum(
        "sfij,pj->sfpi",
        foot_body_rot,
        contact_centers_local,
    )  # (S, 2, 4, 3) float32 CPU, meters
    lowest_contact_z = (
        contact_centers_world[..., 2].amin(dim=(1, 2)) - FOOT_CONTACT_SPHERE_RADIUS_M
    )  # (S,) float32 CPU, meters
    return (-lowest_contact_z).cpu().numpy().astype(np.float32)  # (S,) float32, meters


def _atomic_joblib_dump(value: Any, output_path: str) -> None:
    temporary_path = output_path + ".tmp"
    joblib.dump(value, temporary_path, compress=3)
    os.replace(temporary_path, output_path)


def _atomic_json_dump(value: Any, output_path: str) -> None:
    temporary_path = output_path + ".tmp"
    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False)
    os.replace(temporary_path, output_path)


def prepare_motion_lib(
    dataset_root: str,
    output_root: str,
    dataset_layout: str,
    source_fps: float,
    condition_start: int,
    condition_end: int | None,
    validate_coordinates: bool,
    maximum_validation_samples_per_file: int,
    maximum_validation_frames_per_file: int,
    validation_tolerance_m: float,
    ground_initial_support: bool,
    overwrite_existing_motions: bool,
) -> str:
    """Convert the selected model/condition/sample entries and return the manifest path."""
    dataset_root = os.path.abspath(dataset_root)
    output_root = os.path.abspath(output_root)
    motion_lib_directory = os.path.join(output_root, "motions")
    os.makedirs(motion_lib_directory, exist_ok=True)

    if dataset_layout == MODEL_CONDITION_GRID_SOURCE_FORMAT:
        if condition_start != 0 or condition_end is not None:
            raise ValueError(
                "condition_start/condition_end are only supported for "
                f"dataset_layout={PHYSMODPO_SOURCE_FORMAT}"
            )
        model_names, condition_names, source_files = discover_source_files(dataset_root)
    elif dataset_layout == PHYSMODPO_SOURCE_FORMAT:
        model_names, condition_names, source_files = (
            read_physmodpo_sharded_tracker_candidate_files(
                shards_root=dataset_root,
                source_fps=source_fps,
                condition_start=condition_start,
                condition_end=condition_end,
            )
        )
    else:
        raise ValueError(
            f"Unsupported dataset_layout={dataset_layout!r}; expected one of "
            f"{SUPPORTED_DATASET_LAYOUTS}"
        )
    coordinate_validation = None
    if validate_coordinates:
        coordinate_validation = validate_coordinate_convention(
            source_files=source_files,
            maximum_samples_per_file=maximum_validation_samples_per_file,
            maximum_frames_per_file=maximum_validation_frames_per_file,
            tolerance_m=validation_tolerance_m,
        )

    grounding_humanoid_fk = None
    if ground_initial_support:
        from gear_sonic.data_process.convert_soma_csv_to_motion_lib import init_humanoid_fk

        grounding_humanoid_fk = init_humanoid_fk()

    error_log_path = os.path.join(output_root, "conversion_errors.log")
    motion_records: list[dict[str, Any]] = []
    applied_root_z_offsets_m: list[float] = []
    failed_motion_count = 0
    samples_per_condition: int | None = None
    with open(error_log_path, "a", encoding="utf-8", buffering=1) as error_log:
        for source_file in source_files:
            model_name = source_file["model_name"]
            condition_name = source_file["condition_name"]
            npz_path = source_file["npz_path"]
            condition_index = int(source_file["condition_index"])
            condition_index_width = int(source_file["condition_index_width"])
            output_directory = os.path.join(
                motion_lib_directory,
                model_name,
                f"condition_{condition_index:0{condition_index_width}d}",
            )
            os.makedirs(output_directory, exist_ok=True)

            try:
                npz_data = load_batched_g1_motion_source_file(source_file)
                num_samples, num_frames, fps = _validate_npz_shapes(npz_data, npz_path)
                if samples_per_condition is None:
                    samples_per_condition = num_samples
                elif num_samples != samples_per_condition:
                    raise ValueError(
                        f"Expected {samples_per_condition} samples per condition, but "
                        f"{npz_path} contains {num_samples}"
                    )
                joint_pos = npz_data["joint_pos"]  # (S, T, 29) float32, IsaacLab order
                root_pos_w = npz_data["root_pos_w"]  # (S, T, 3) float32, meters
                root_quat_wxyz = npz_data["root_quat_w"]  # (S, T, 4) float32, wxyz
                source_sample_indices = npz_data["sample_indices"].astype(np.int64)
                if ground_initial_support:
                    root_z_offsets_m = _compute_initial_support_grounding_offsets(
                        joint_pos_isaaclab=joint_pos,
                        root_pos_w=root_pos_w,
                        root_quat_wxyz=root_quat_wxyz,
                        humanoid_fk=grounding_humanoid_fk,
                    )  # (S,) float32, meters
                else:
                    root_z_offsets_m = np.zeros(num_samples, dtype=np.float32)  # (S,) float32

                for sample_offset in range(num_samples):
                    source_sample_index = int(source_sample_indices[sample_offset])
                    motion_key = (
                        f"{model_name}__"
                        f"condition_{condition_index:0{condition_index_width}d}__"
                        f"sample_{source_sample_index:03d}"
                    )
                    output_path = os.path.join(output_directory, motion_key + ".pkl")
                    try:
                        root_z_offset_m = float(root_z_offsets_m[sample_offset])
                        if overwrite_existing_motions or not os.path.exists(output_path):
                            grounded_root_pos_w = root_pos_w[sample_offset].copy()
                            grounded_root_pos_w[:, 2] += root_z_offset_m
                            motion_entry = _convert_sample_to_motion_entry(
                                joint_pos_isaaclab=joint_pos[sample_offset],
                                root_pos_w=grounded_root_pos_w,
                                root_quat_wxyz=root_quat_wxyz[sample_offset],
                                fps=fps,
                            )
                            _atomic_joblib_dump({motion_key: motion_entry}, output_path)
                        applied_root_z_offsets_m.append(root_z_offset_m)
                        motion_records.append(
                            {
                                "motion_key": motion_key,
                                "model_name": model_name,
                                "condition_index": condition_index,
                                "condition_name": condition_name,
                                "sample_offset": sample_offset,
                                "source_sample_index": source_sample_index,
                                "num_frames": num_frames,
                                "fps": fps,
                                "root_z_offset_m": root_z_offset_m,
                                "source_npz": npz_path,
                                "motion_pkl": output_path,
                            }
                        )
                    except Exception:
                        failed_motion_count += 1
                        error_log.write(
                            f"FAILED {model_name}/{condition_name}/"
                            f"sample_{source_sample_index:03d}\n"
                        )
                        error_log.write(traceback.format_exc())
                        error_log.write("\n")
                        error_log.flush()
            except Exception:
                failed_motion_count += samples_per_condition or 1
                error_log.write(f"FAILED SOURCE {model_name}/{condition_name}: {npz_path}\n")
                error_log.write(traceback.format_exc())
                error_log.write("\n")
                error_log.flush()

    if samples_per_condition is None:
        raise RuntimeError(f"No valid condition files were found. See {error_log_path}")
    expected_motion_count = len(model_names) * len(condition_names) * samples_per_condition
    motion_records.sort(key=lambda record: record["motion_key"])
    if failed_motion_count > 0 or len(motion_records) != expected_motion_count:
        raise RuntimeError(
            f"Converted {len(motion_records)}/{expected_motion_count} motions with "
            f"{failed_motion_count} failures. See {error_log_path}"
        )

    motion_keys = [record["motion_key"] for record in motion_records]
    if len(set(motion_keys)) != len(motion_keys):
        raise ValueError("Generated motion keys are not unique")

    manifest = {
        "format_version": 1,
        "dataset_layout": dataset_layout,
        "dataset_root": dataset_root,
        "motion_lib_dir": motion_lib_directory,
        "model_names": model_names,
        "condition_names": condition_names,
        "model_count": len(model_names),
        "condition_count": len(condition_names),
        "samples_per_condition": samples_per_condition,
        "motion_count": len(motion_records),
        "motion_keys": motion_keys,
        "motions": motion_records,
        "coordinate_validation": coordinate_validation,
        "initial_support_grounding": {
            "enabled": ground_initial_support,
            "method": (
                "constant per-motion root-Z shift placing the lowest initial G1 foot "
                "contact sphere at world Z=0"
            ),
            "foot_body_order": "MuJoCo/MJCF",
            "foot_body_indices": MUJOCO_ANKLE_ROLL_BODY_INDICES.tolist(),
            "contact_sphere_centers_m": FOOT_CONTACT_SPHERE_CENTERS_M.tolist(),
            "contact_sphere_radius_m": FOOT_CONTACT_SPHERE_RADIUS_M,
            "minimum_root_z_offset_m": float(np.min(applied_root_z_offsets_m)),
            "maximum_root_z_offset_m": float(np.max(applied_root_z_offsets_m)),
            "mean_root_z_offset_m": float(np.mean(applied_root_z_offsets_m)),
        },
    }
    manifest_path = os.path.join(output_root, "manifest.json")
    _atomic_json_dump(manifest, manifest_path)
    print(f"Prepared {len(motion_records)} motions in {motion_lib_directory}")
    print(f"Saved manifest to {manifest_path}")
    if coordinate_validation is not None:
        print(
            "Coordinate validation: "
            "initial-frame mean FK error="
            f"{coordinate_validation['mean_initial_frame_fk_body_position_error_m']:.3e} m, "
            "initial-frame max FK error="
            f"{coordinate_validation['max_initial_frame_fk_body_position_error_m']:.3e} m"
        )
    return manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--dataset-layout",
        choices=SUPPORTED_DATASET_LAYOUTS,
        default=MODEL_CONDITION_GRID_SOURCE_FORMAT,
    )
    parser.add_argument(
        "--source-fps",
        type=float,
        default=30.0,
        help="FPS injected by readers whose minimal source files omit it.",
    )
    parser.add_argument(
        "--condition-start",
        type=int,
        default=0,
        help="Inclusive global condition index for the PhysMoDPO shard reader.",
    )
    parser.add_argument(
        "--condition-end",
        type=int,
        default=None,
        help="Exclusive global condition index for the PhysMoDPO shard reader.",
    )
    parser.add_argument("--skip-coordinate-validation", action="store_true")
    parser.add_argument("--maximum-validation-samples-per-file", type=int, default=128)
    parser.add_argument("--maximum-validation-frames-per-file", type=int, default=32)
    parser.add_argument("--validation-tolerance-m", type=float, default=1e-4)
    parser.add_argument(
        "--no-ground-initial-support",
        action="store_true",
        help="Keep the source root height instead of grounding the initial foot contacts.",
    )
    parser.add_argument("--overwrite-existing-motions", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_motion_lib(
        dataset_root=args.dataset_root,
        output_root=args.output_root,
        dataset_layout=args.dataset_layout,
        source_fps=args.source_fps,
        condition_start=args.condition_start,
        condition_end=args.condition_end,
        validate_coordinates=not args.skip_coordinate_validation,
        maximum_validation_samples_per_file=args.maximum_validation_samples_per_file,
        maximum_validation_frames_per_file=args.maximum_validation_frames_per_file,
        validation_tolerance_m=args.validation_tolerance_m,
        ground_initial_support=not args.no_ground_initial_support,
        overwrite_existing_motions=args.overwrite_existing_motions,
    )


if __name__ == "__main__":
    main()
