"""Index and decode BEDLAM normalized-x0 candidate shards for SONIC tracking."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
import torch.nn.functional as torch_functional
from gear_sonic.trl.utils.rotation_conversion import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    matrix_to_quaternion,
    quaternion_to_matrix,
    rotation_6d_to_matrix,
)


BEDLAM_SHARDED_NORMALIZED_X0_SOURCE_FORMAT = (
    "generic_diffusion_dpo_candidates_sharded_v1"
)
BEDLAM_NORMALIZED_X0_SHARD_FORMAT = "generic_diffusion_dpo_candidates_v1"
BEDLAM_SHARDED_NORMALIZED_X0_MOTION_MANIFEST_FORMAT = (
    "bedlam_sharded_normalized_x0_motion_v1"
)
BEDLAM_SHARDED_NORMALIZED_X0_DATASET_LAYOUT = (
    "bedlam_generic_diffusion_dpo_candidates_sharded"
)
BEDLAM_NORMALIZED_X0_DIMENSION = 189
BEDLAM_G1_DOF_COUNT = 29


def torch_load_cpu_with_mmap(path: str) -> Any:
    """Load tensor metadata lazily so indexing does not read an entire 200 MB shard."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_bedlam_sharded_candidate_source_manifest(
    candidates_manifest_path: str,
) -> dict[str, Any]:
    candidates_manifest_path = os.path.abspath(candidates_manifest_path)
    source_manifest = torch_load_cpu_with_mmap(candidates_manifest_path)
    if source_manifest.get("format") != BEDLAM_SHARDED_NORMALIZED_X0_SOURCE_FORMAT:
        raise ValueError(
            f"Unexpected BEDLAM candidate format in {candidates_manifest_path}: "
            f"{source_manifest.get('format')!r}"
        )
    condition_count = int(source_manifest["num_conditions"])
    samples_per_condition = int(source_manifest["candidates_per_condition"])
    if condition_count <= 0 or samples_per_condition <= 0:
        raise ValueError(f"Invalid BEDLAM candidate counts in {candidates_manifest_path}")
    if int(source_manifest.get("completed_conditions", -1)) != condition_count:
        raise ValueError(f"Incomplete BEDLAM candidate generation: {candidates_manifest_path}")

    expected_condition_start = 0
    shard_entries = list(source_manifest["shards"])
    for shard_entry in shard_entries:
        condition_start = int(shard_entry["condition_start"])
        condition_end = int(shard_entry["condition_end"])
        if condition_start != expected_condition_start or condition_end <= condition_start:
            raise ValueError(
                f"Non-contiguous BEDLAM shard range [{condition_start}, {condition_end}) "
                f"in {candidates_manifest_path}"
            )
        source_shard_path = os.path.abspath(
            os.path.join(os.path.dirname(candidates_manifest_path), shard_entry["path"])
        )
        if not os.path.isfile(source_shard_path):
            raise FileNotFoundError(source_shard_path)
        expected_condition_start = condition_end
    if expected_condition_start != condition_count:
        raise ValueError(
            f"BEDLAM shards end at {expected_condition_start}, expected {condition_count}"
        )
    return source_manifest


def build_bedlam_sharded_normalized_x0_motion_manifest(
    *,
    candidates_manifest_path: str,
    pred_stats_path: str,
    source_fps: float,
    condition_start: int,
    condition_end: int,
) -> dict[str, Any]:
    """Build one compact SONIC manifest while reading only selected shard metadata."""
    candidates_manifest_path = os.path.abspath(candidates_manifest_path)
    pred_stats_path = os.path.abspath(pred_stats_path)
    if source_fps <= 0.0:
        raise ValueError("source_fps must be positive")
    if not os.path.isfile(pred_stats_path):
        raise FileNotFoundError(pred_stats_path)
    with np.load(pred_stats_path, allow_pickle=False) as pred_stats:
        if set(pred_stats.files) < {"pred_mean", "pred_std"}:
            raise KeyError(f"Missing pred_mean/pred_std in {pred_stats_path}")
        if pred_stats["pred_mean"].shape != (BEDLAM_NORMALIZED_X0_DIMENSION,):
            raise ValueError(f"Unexpected pred_mean shape in {pred_stats_path}")
        if pred_stats["pred_std"].shape != (BEDLAM_NORMALIZED_X0_DIMENSION,):
            raise ValueError(f"Unexpected pred_std shape in {pred_stats_path}")

    source_manifest = load_bedlam_sharded_candidate_source_manifest(
        candidates_manifest_path
    )
    total_condition_count = int(source_manifest["num_conditions"])
    samples_per_condition = int(source_manifest["candidates_per_condition"])
    if not 0 <= condition_start < condition_end <= total_condition_count:
        raise ValueError(
            f"Invalid condition range [{condition_start}, {condition_end}) for "
            f"{total_condition_count} BEDLAM conditions"
        )

    model_name = os.path.basename(os.path.dirname(candidates_manifest_path))
    condition_records: list[dict[str, Any]] = []
    for shard_entry in source_manifest["shards"]:
        shard_condition_start = int(shard_entry["condition_start"])
        shard_condition_end = int(shard_entry["condition_end"])
        if shard_condition_end <= condition_start or shard_condition_start >= condition_end:
            continue
        source_shard_path = os.path.abspath(
            os.path.join(os.path.dirname(candidates_manifest_path), shard_entry["path"])
        )
        source_shard = torch_load_cpu_with_mmap(source_shard_path)
        if source_shard.get("format") != BEDLAM_NORMALIZED_X0_SHARD_FORMAT:
            raise ValueError(f"Unexpected BEDLAM source shard format: {source_shard_path}")
        if (
            int(source_shard["condition_start"]) != shard_condition_start
            or int(source_shard["condition_end"]) != shard_condition_end
        ):
            raise ValueError(f"BEDLAM source shard range mismatch: {source_shard_path}")
        source_records = list(source_shard["records"])
        if len(source_records) != shard_condition_end - shard_condition_start:
            raise ValueError(f"BEDLAM source shard record count mismatch: {source_shard_path}")

        for source_record_index, source_record in enumerate(source_records):
            condition_index = int(source_record["condition_index"])
            expected_condition_index = shard_condition_start + source_record_index
            if condition_index != expected_condition_index:
                raise ValueError(
                    f"Unexpected condition index {condition_index} in {source_shard_path}; "
                    f"expected {expected_condition_index}"
                )
            if not condition_start <= condition_index < condition_end:
                continue
            candidates = source_record["candidates"]
            if (
                candidates.ndim != 3
                or candidates.shape[0] != samples_per_condition
                or candidates.shape[2] != BEDLAM_NORMALIZED_X0_DIMENSION
                or candidates.dtype != torch.float32
            ):
                raise ValueError(
                    f"Unexpected candidates tensor in {source_shard_path}, condition "
                    f"{condition_index}: shape={tuple(candidates.shape)}, dtype={candidates.dtype}"
                )
            padded_num_frames = int(candidates.shape[1])
            condition = source_record["condition"]
            num_frames = int(condition["length"].item())
            if not 2 <= num_frames <= padded_num_frames:
                raise ValueError(
                    f"Invalid length={num_frames} for condition {condition_index} in "
                    f"{source_shard_path}"
                )
            condition_fps = float(condition["gt"]["fps"].item())
            if abs(condition_fps - source_fps) > 1e-6:
                raise ValueError(
                    f"Condition {condition_index} fps={condition_fps}, expected {source_fps}"
                )
            condition_records.append(
                {
                    "model_name": model_name,
                    "condition_index": condition_index,
                    "condition_name": f"condition_{condition_index:06d}",
                    "condition_index_width": 6,
                    "source_pt": source_shard_path,
                    "source_record_index": source_record_index,
                    "fps": float(source_fps),
                    "num_samples": samples_per_condition,
                    "num_frames": num_frames,
                    "padded_num_frames": padded_num_frames,
                }
            )
        del source_shard

    if len(condition_records) != condition_end - condition_start:
        raise ValueError(
            f"Indexed {len(condition_records)} BEDLAM conditions, expected "
            f"{condition_end - condition_start}"
        )
    condition_records.sort(key=lambda record: int(record["condition_index"]))
    frame_counts = [int(record["num_frames"]) for record in condition_records]
    return {
        "format_version": 2,
        "format": BEDLAM_SHARDED_NORMALIZED_X0_MOTION_MANIFEST_FORMAT,
        "dataset_layout": BEDLAM_SHARDED_NORMALIZED_X0_DATASET_LAYOUT,
        "dataset_root": os.path.dirname(candidates_manifest_path),
        "source_candidates_manifest": candidates_manifest_path,
        "pred_stats_path": pred_stats_path,
        "model_names": [model_name],
        "condition_names": [
            record["condition_name"] for record in condition_records
        ],
        "model_count": 1,
        "condition_count": len(condition_records),
        "samples_per_condition": samples_per_condition,
        "motion_count": len(condition_records) * samples_per_condition,
        "num_frames": frame_counts[0] if len(set(frame_counts)) == 1 else None,
        "variable_num_frames": len(set(frame_counts)) > 1,
        "frame_count_range": [min(frame_counts), max(frame_counts)],
        "source_fps": float(source_fps),
        "conditions": condition_records,
        "coordinate_convention": {
            "source_world_up_axis": "+Y",
            "tracker_world_up_axis": "+Z",
            "root_quaternion_component_order": "wxyz",
            "joint_pos_order": "IsaacLab G1 29-DOF order",
        },
        "initial_support_grounding": {
            "enabled": True,
            "method": (
                "lazy constant per-motion root-Z shift placing the lowest initial "
                "G1 foot contact sphere at world Z=0"
            ),
        },
    }


def _gaussian_smooth_along_frames(
    values: torch.Tensor,
    sigma: float = 3.0,
) -> torch.Tensor:
    """Match GVHMR's radius-4-sigma replicate-padded Gaussian smoothing."""
    radius = int(4.0 * sigma + 0.5)
    coordinates = torch.arange(
        -radius,
        radius + 1,
        device=values.device,
        dtype=values.dtype,
    )
    kernel = torch.exp(-0.5 * (coordinates / sigma).square())
    kernel = (kernel / kernel.sum()).reshape(1, 1, -1)  # (1, 1, K) float32 device
    # (B * C, 1, T) float32 device
    channels_first = values.transpose(1, 2).reshape(-1, 1, values.shape[1])
    padded = torch_functional.pad(
        channels_first,
        (radius, radius),
        mode="replicate",
    )
    smoothed = torch_functional.conv1d(padded, kernel)
    return smoothed.reshape(values.shape[0], values.shape[2], values.shape[1]).transpose(
        1, 2
    )


def _replace_near_identity_rotations(rotations: torch.Tensor) -> torch.Tensor:
    # (..., 3, 3) float32 device
    identity = torch.eye(
        3, device=rotations.device, dtype=rotations.dtype
    ).expand_as(rotations)
    is_identity = (rotations - identity).abs().amax(dim=(-1, -2)) < 1e-5
    return torch.where(is_identity[..., None, None], identity, rotations)


def _recover_gvhmr_world_root_axis_angle(
    root_orientation_camera_axis_angle: torch.Tensor,
    root_orientation_gravity_view_axis_angle: torch.Tensor,
    camera_angular_velocity_6d: torch.Tensor,
) -> torch.Tensor:
    """Reproduce GVHMR get_smpl_params_w_Rt_v2 for a fully valid prefix."""
    batch_size, num_frames = camera_angular_velocity_6d.shape[:2]
    camera_step_rotations = _replace_near_identity_rotations(
        rotation_6d_to_matrix(camera_angular_velocity_6d)
    )  # (B, T, 3, 3) float32 device
    root_rotation_gravity_view = axis_angle_to_matrix(
        root_orientation_gravity_view_axis_angle
    )  # (B, T, 3, 3) float32 device
    root_rotation_camera = axis_angle_to_matrix(
        root_orientation_camera_axis_angle
    )  # (B, T, 3, 3) float32 device
    camera_to_gravity_view = root_rotation_gravity_view @ root_rotation_camera.mT
    view_axis = camera_to_gravity_view[..., :, 2]  # (B, T, 3) float32 device
    next_view_axis = (
        camera_to_gravity_view @ camera_step_rotations.mT
    )[..., 2]  # (B, T, 3) float32 device

    first_horizontal_axis = view_axis.clone()
    first_horizontal_axis[..., 1] = 0.0
    first_horizontal_axis = first_horizontal_axis / first_horizontal_axis.norm(
        dim=-1, keepdim=True
    ).clamp(min=1e-6)
    second_horizontal_axis = next_view_axis.clone()
    second_horizontal_axis[..., 1] = 0.0
    second_horizontal_axis = second_horizontal_axis / second_horizontal_axis.norm(
        dim=-1, keepdim=True
    ).clamp(min=1e-6)

    camera_rotation_axis_angle = second_horizontal_axis.cross(
        first_horizontal_axis, dim=-1
    )  # (B, T, 3) float32 device
    cross_norm = camera_rotation_axis_angle.norm(dim=-1, keepdim=True)
    dot_product = (
        first_horizontal_axis * second_horizontal_axis
    ).sum(dim=-1, keepdim=True)
    rotation_angle = torch.atan2(cross_norm, dot_product)
    camera_rotation_axis_angle = (
        camera_rotation_axis_angle / cross_norm.clamp(min=1e-6) * rotation_angle
    )
    valid_transition_count = num_frames - 1
    smoothed_valid_transitions = _gaussian_smooth_along_frames(
        camera_rotation_axis_angle[:, :valid_transition_count]
    )
    camera_rotation_axis_angle[:, :valid_transition_count] = (
        smoothed_valid_transitions
    )
    camera_rotation_axis_angle[:, valid_transition_count:] = (
        smoothed_valid_transitions[:, -1:]
    )
    inverse_camera_step_rotations = axis_angle_to_matrix(
        camera_rotation_axis_angle
    ).mT  # (B, T, 3, 3) float32 device

    accumulated_rotations = [
        torch.eye(
            3,
            device=camera_step_rotations.device,
            dtype=camera_step_rotations.dtype,
        )
        .unsqueeze(0)
        .expand(batch_size, -1, -1)
    ]
    for frame_index in range(1, num_frames):
        accumulated_rotations.append(
            accumulated_rotations[-1]
            @ inverse_camera_step_rotations[:, frame_index - 1]
        )
    camera_frame_to_initial_frame = _replace_near_identity_rotations(
        torch.stack(accumulated_rotations, dim=1)
    )  # (B, T, 3, 3) float32 device
    root_orientation_arbitrary_y_up = matrix_to_axis_angle(
        camera_frame_to_initial_frame @ root_rotation_gravity_view
    )

    # GVHMR's "any->ay" transform is a pi rotation around +Z.
    arbitrary_to_y_up = axis_angle_to_matrix(
        torch.tensor(
            [0.0, 0.0, torch.pi],
            device=root_orientation_arbitrary_y_up.device,
            dtype=root_orientation_arbitrary_y_up.dtype,
        )
    )
    return matrix_to_axis_angle(
        arbitrary_to_y_up
        @ axis_angle_to_matrix(root_orientation_arbitrary_y_up)
    )


def _rollout_local_root_velocity(
    local_root_velocity: torch.Tensor,
    root_orientation_axis_angle: torch.Tensor,
    initial_root_position: torch.Tensor,
) -> torch.Tensor:
    root_rotation = axis_angle_to_matrix(
        root_orientation_axis_angle
    )  # (B, T, 3, 3) float32 device
    world_root_velocity = torch.einsum(
        "...tij,...tj->...ti", root_rotation, local_root_velocity
    )
    first_position_and_velocities = torch.cat(
        [initial_root_position[:, None], world_root_velocity[:, :-1]],
        dim=1,
    )
    return torch.cumsum(first_position_and_velocities, dim=1)


@torch.inference_mode()
def decode_bedlam_normalized_x0_to_tracker_kinematics(
    normalized_x0: torch.Tensor,
    camera_angular_velocity_6d: torch.Tensor,
    initial_root_position_y_up: torch.Tensor,
    pred_mean: torch.Tensor,
    pred_std: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode selected candidates to joint/root trajectories without loading GVHMR."""
    if normalized_x0.ndim != 3 or normalized_x0.shape[-1] != 189:
        raise ValueError(f"Unexpected normalized_x0 shape: {tuple(normalized_x0.shape)}")
    batch_size, num_frames = normalized_x0.shape[:2]
    if camera_angular_velocity_6d.shape != (num_frames, 6):
        raise ValueError(
            "Unexpected camera_angular_velocity_6d shape: "
            f"{tuple(camera_angular_velocity_6d.shape)}"
        )
    if initial_root_position_y_up.shape != (3,):
        raise ValueError(
            f"Unexpected initial root position shape: {initial_root_position_y_up.shape}"
        )
    if pred_mean.shape != (189,) or pred_std.shape != (189,):
        raise ValueError("BEDLAM decoder stats must both have shape (189,)")

    decoded_x0 = normalized_x0 * (pred_std + 1e-8) + pred_mean
    body_pose_6d = decoded_x0[..., :174].reshape(
        batch_size, num_frames, BEDLAM_G1_DOF_COUNT, 6
    )  # (B, T, 29, 6) float32 device
    root_orientation_camera_6d = decoded_x0[..., 174:180]
    root_orientation_gravity_view_6d = decoded_x0[..., 180:186]
    local_root_velocity = decoded_x0[..., 186:189]

    body_pose_rotations = rotation_6d_to_matrix(
        body_pose_6d
    )  # (B, T, 29, 3, 3) float32 device
    joint_pos = torch.atan2(
        body_pose_rotations[..., 0, 2],
        body_pose_rotations[..., 0, 0],
    )  # (B, T, 29) float32 device
    root_orientation_camera_axis_angle = matrix_to_axis_angle(
        rotation_6d_to_matrix(root_orientation_camera_6d)
    )
    root_orientation_gravity_view_axis_angle = matrix_to_axis_angle(
        rotation_6d_to_matrix(root_orientation_gravity_view_6d)
    )
    repeated_camera_angular_velocity = camera_angular_velocity_6d.unsqueeze(0).expand(
        batch_size, -1, -1
    )  # (B, T, 6) float32 device
    root_orientation_y_up_axis_angle = _recover_gvhmr_world_root_axis_angle(
        root_orientation_camera_axis_angle,
        root_orientation_gravity_view_axis_angle,
        repeated_camera_angular_velocity,
    )
    repeated_initial_root_position = initial_root_position_y_up.unsqueeze(0).expand(
        batch_size, -1
    )  # (B, 3) float32 device
    root_pos_y_up = _rollout_local_root_velocity(
        local_root_velocity,
        root_orientation_y_up_axis_angle,
        repeated_initial_root_position,
    )  # (B, T, 3) float32 device
    root_quat_y_up = matrix_to_quaternion(
        axis_angle_to_matrix(root_orientation_y_up_axis_angle)
    )  # (B, T, 4) float32 device, wxyz

    y_up_to_z_up = torch.tensor(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        device=normalized_x0.device,
        dtype=normalized_x0.dtype,
    )
    root_pos_z_up = root_pos_y_up @ y_up_to_z_up
    root_quat_z_up = matrix_to_quaternion(
        y_up_to_z_up.mT @ quaternion_to_matrix(root_quat_y_up)
    )
    root_quat_z_up = torch_functional.normalize(root_quat_z_up, dim=-1)
    return joint_pos, root_pos_z_up, root_quat_z_up
