"""Resample tracked G1 motion fields at caller-provided timestamps.

This module is intentionally independent of SONIC's FPS-based interpolation utilities. It
does not assume that either timestamp sequence is uniformly spaced.
"""

from __future__ import annotations

import torch


def _validate_and_copy_explicit_timestamps_to_value_device(
    source_timestamps_seconds: torch.Tensor,
    target_timestamps_seconds: torch.Tensor,
    value_device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate timestamp ordering and copy timestamps to the tensor value device."""

    if source_timestamps_seconds.ndim != 1 or target_timestamps_seconds.ndim != 1:
        raise ValueError("Source and target timestamps must both be one-dimensional")
    if source_timestamps_seconds.numel() < 2:
        raise ValueError("At least two source timestamps are required")
    if target_timestamps_seconds.numel() == 0:
        raise ValueError("At least one target timestamp is required")
    if not torch.is_floating_point(source_timestamps_seconds) or not torch.is_floating_point(
        target_timestamps_seconds
    ):
        raise TypeError("Source and target timestamps must use a floating-point dtype")

    source_timestamps_seconds = source_timestamps_seconds.to(device=value_device)
    target_timestamps_seconds = target_timestamps_seconds.to(
        device=value_device, dtype=source_timestamps_seconds.dtype
    )
    # (T_source - 1,) float, value device
    source_timestamp_differences = torch.diff(source_timestamps_seconds)
    # (T_target - 1,) float, value device
    target_timestamp_differences = torch.diff(target_timestamps_seconds)
    if not bool(torch.all(source_timestamp_differences > 0)):
        raise ValueError("Source timestamps must be strictly increasing")
    if not bool(torch.all(target_timestamp_differences >= 0)):
        raise ValueError("Target timestamps must be nondecreasing")
    if bool(target_timestamps_seconds[0] < source_timestamps_seconds[0]) or bool(
        target_timestamps_seconds[-1] > source_timestamps_seconds[-1]
    ):
        raise ValueError(
            "Target timestamps must lie inside the closed source timestamp interval "
            f"[{source_timestamps_seconds[0].item()}, {source_timestamps_seconds[-1].item()}]"
        )
    return source_timestamps_seconds, target_timestamps_seconds


def _find_explicit_timestamp_interpolation_neighbors(
    source_timestamps_seconds: torch.Tensor,
    target_timestamps_seconds: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return left/right source indices and interpolation weights for each target time."""

    # (T_target,) int64, timestamp device
    right_source_indices = torch.searchsorted(
        source_timestamps_seconds, target_timestamps_seconds, right=False
    ).clamp(min=1, max=source_timestamps_seconds.numel() - 1)
    # (T_target,) int64, timestamp device
    left_source_indices = right_source_indices - 1
    # (T_target,) float, timestamp device
    left_source_timestamps = source_timestamps_seconds[left_source_indices]
    # (T_target,) float, timestamp device
    right_source_timestamps = source_timestamps_seconds[right_source_indices]
    # (T_target,) float, timestamp device
    interpolation_weights = (target_timestamps_seconds - left_source_timestamps) / (
        right_source_timestamps - left_source_timestamps
    )
    return left_source_indices, right_source_indices, interpolation_weights


def linearly_resample_motion_tensor_at_explicit_timestamps(
    motion_tensor: torch.Tensor,
    source_timestamps_seconds: torch.Tensor,
    target_timestamps_seconds: torch.Tensor,
    time_dimension: int,
) -> torch.Tensor:
    """Linearly resample one floating-point tensor along its time dimension.

    Args:
        motion_tensor: Tensor whose ``time_dimension`` has length ``T_source``.
        source_timestamps_seconds: Source sample times, shape ``(T_source,)``.
        target_timestamps_seconds: Requested sample times, shape ``(T_target,)``.
        time_dimension: Dimension of ``motion_tensor`` representing time.

    Returns:
        Tensor with the same shape as ``motion_tensor``, except its time dimension has
        length ``T_target``.
    """

    if not torch.is_floating_point(motion_tensor):
        raise TypeError("motion_tensor must use a floating-point dtype")
    normalized_time_dimension = time_dimension % motion_tensor.ndim
    source_timestamps_seconds, target_timestamps_seconds = (
        _validate_and_copy_explicit_timestamps_to_value_device(
            source_timestamps_seconds,
            target_timestamps_seconds,
            motion_tensor.device,
        )
    )
    if motion_tensor.shape[normalized_time_dimension] != source_timestamps_seconds.numel():
        raise ValueError(
            f"motion_tensor time dimension has length "
            f"{motion_tensor.shape[normalized_time_dimension]}, but source timestamps have "
            f"length {source_timestamps_seconds.numel()}"
        )

    left_source_indices, right_source_indices, interpolation_weights = (
        _find_explicit_timestamp_interpolation_neighbors(
            source_timestamps_seconds, target_timestamps_seconds
        )
    )
    # (T_source, ...) float, motion tensor device
    time_first_motion_tensor = motion_tensor.movedim(normalized_time_dimension, 0)
    # (T_target, ...) float, motion tensor device
    left_motion_values = time_first_motion_tensor.index_select(0, left_source_indices)
    # (T_target, ...) float, motion tensor device
    right_motion_values = time_first_motion_tensor.index_select(0, right_source_indices)
    interpolation_weight_shape = (interpolation_weights.numel(),) + (1,) * (
        time_first_motion_tensor.ndim - 1
    )
    # (T_target, 1, ...) float, motion tensor device
    broadcast_interpolation_weights = interpolation_weights.to(motion_tensor.dtype).reshape(
        interpolation_weight_shape
    )
    # (T_target, ...) float, motion tensor device
    resampled_time_first_motion_tensor = torch.lerp(
        left_motion_values, right_motion_values, broadcast_interpolation_weights
    )
    return resampled_time_first_motion_tensor.movedim(0, normalized_time_dimension)


def spherically_resample_wxyz_quaternion_tensor_at_explicit_timestamps(
    quaternion_tensor_wxyz: torch.Tensor,
    source_timestamps_seconds: torch.Tensor,
    target_timestamps_seconds: torch.Tensor,
    time_dimension: int,
) -> torch.Tensor:
    """SLERP-resample ``wxyz`` quaternions along an explicitly identified time dimension."""

    if not torch.is_floating_point(quaternion_tensor_wxyz):
        raise TypeError("quaternion_tensor_wxyz must use a floating-point dtype")
    if quaternion_tensor_wxyz.shape[-1] != 4:
        raise ValueError("The final quaternion dimension must have length four in wxyz order")
    normalized_time_dimension = time_dimension % quaternion_tensor_wxyz.ndim
    if normalized_time_dimension == quaternion_tensor_wxyz.ndim - 1:
        raise ValueError("The time dimension cannot be the quaternion component dimension")

    source_timestamps_seconds, target_timestamps_seconds = (
        _validate_and_copy_explicit_timestamps_to_value_device(
            source_timestamps_seconds,
            target_timestamps_seconds,
            quaternion_tensor_wxyz.device,
        )
    )
    if (
        quaternion_tensor_wxyz.shape[normalized_time_dimension]
        != source_timestamps_seconds.numel()
    ):
        raise ValueError(
            f"quaternion_tensor_wxyz time dimension has length "
            f"{quaternion_tensor_wxyz.shape[normalized_time_dimension]}, but source timestamps "
            f"have length {source_timestamps_seconds.numel()}"
        )

    # (..., 1) float, quaternion tensor device
    quaternion_norms = torch.linalg.vector_norm(quaternion_tensor_wxyz, dim=-1, keepdim=True)
    if bool(torch.any(quaternion_norms <= torch.finfo(quaternion_tensor_wxyz.dtype).eps)):
        raise ValueError("Cannot interpolate a zero-norm quaternion")
    # (..., 4) float, quaternion tensor device
    normalized_quaternion_tensor_wxyz = quaternion_tensor_wxyz / quaternion_norms

    left_source_indices, right_source_indices, interpolation_weights = (
        _find_explicit_timestamp_interpolation_neighbors(
            source_timestamps_seconds, target_timestamps_seconds
        )
    )
    # (T_source, ..., 4) float, quaternion tensor device
    time_first_quaternion_tensor_wxyz = normalized_quaternion_tensor_wxyz.movedim(
        normalized_time_dimension, 0
    )
    # (T_target, ..., 4) float, quaternion tensor device
    left_quaternions_wxyz = time_first_quaternion_tensor_wxyz.index_select(
        0, left_source_indices
    )
    # (T_target, ..., 4) float, quaternion tensor device
    right_quaternions_wxyz = time_first_quaternion_tensor_wxyz.index_select(
        0, right_source_indices
    )
    # (T_target, ...) float, quaternion tensor device
    quaternion_dot_products = torch.sum(
        left_quaternions_wxyz * right_quaternions_wxyz, dim=-1
    )
    # (T_target, ..., 1) bool, quaternion tensor device
    use_opposite_quaternion_sign = (quaternion_dot_products < 0).unsqueeze(-1)
    right_quaternions_wxyz = torch.where(
        use_opposite_quaternion_sign, -right_quaternions_wxyz, right_quaternions_wxyz
    )
    # (T_target, ...) float, quaternion tensor device
    shortest_path_dot_products = torch.abs(quaternion_dot_products).clamp(min=0.0, max=1.0)

    interpolation_weight_shape = (interpolation_weights.numel(),) + (1,) * (
        shortest_path_dot_products.ndim - 1
    )
    # (T_target, 1, ...) float, quaternion tensor device
    broadcast_interpolation_weights = interpolation_weights.to(
        quaternion_tensor_wxyz.dtype
    ).reshape(interpolation_weight_shape)
    # (T_target, ...) float, quaternion tensor device
    rotation_angles = torch.acos(shortest_path_dot_products)
    rotation_angle_sines = torch.sin(rotation_angles)
    use_linear_interpolation = shortest_path_dot_products > 0.9995
    safe_rotation_angle_sines = torch.where(
        use_linear_interpolation, torch.ones_like(rotation_angle_sines), rotation_angle_sines
    )
    # (T_target, ..., 1) float, quaternion tensor device
    left_spherical_weights = (
        torch.sin((1.0 - broadcast_interpolation_weights) * rotation_angles)
        / safe_rotation_angle_sines
    ).unsqueeze(-1)
    # (T_target, ..., 1) float, quaternion tensor device
    right_spherical_weights = (
        torch.sin(broadcast_interpolation_weights * rotation_angles)
        / safe_rotation_angle_sines
    ).unsqueeze(-1)
    # (T_target, ..., 4) float, quaternion tensor device
    spherically_interpolated_quaternions_wxyz = (
        left_spherical_weights * left_quaternions_wxyz
        + right_spherical_weights * right_quaternions_wxyz
    )

    # Linear interpolation is better conditioned when the two rotations are almost equal.
    # (T_target, ..., 4) float, quaternion tensor device
    linearly_interpolated_quaternions_wxyz = torch.lerp(
        left_quaternions_wxyz,
        right_quaternions_wxyz,
        broadcast_interpolation_weights.unsqueeze(-1),
    )
    resampled_time_first_quaternions_wxyz = torch.where(
        use_linear_interpolation.unsqueeze(-1),
        linearly_interpolated_quaternions_wxyz,
        spherically_interpolated_quaternions_wxyz,
    )
    resampled_time_first_quaternions_wxyz = torch.nn.functional.normalize(
        resampled_time_first_quaternions_wxyz, dim=-1
    )
    return resampled_time_first_quaternions_wxyz.movedim(0, normalized_time_dimension)


def resample_g1_tracked_motion_fields_at_explicit_timestamps(
    joint_pos: torch.Tensor,
    root_pos_w: torch.Tensor,
    root_quat_w: torch.Tensor,
    body_pos_w: torch.Tensor,
    source_timestamps_seconds: torch.Tensor,
    target_timestamps_seconds: torch.Tensor,
    time_dimension: int = 1,
) -> dict[str, torch.Tensor]:
    """Resample exactly the four tracked G1 motion fields intended for NPZ export.

    The default ``time_dimension=1`` matches batched arrays shaped ``(S, T, ...)``.
    ``joint_pos``, ``root_pos_w``, and ``body_pos_w`` use linear interpolation;
    ``root_quat_w`` uses shortest-path quaternion SLERP in ``wxyz`` order.
    """

    return {
        "joint_pos": linearly_resample_motion_tensor_at_explicit_timestamps(
            joint_pos,
            source_timestamps_seconds,
            target_timestamps_seconds,
            time_dimension,
        ),
        "root_pos_w": linearly_resample_motion_tensor_at_explicit_timestamps(
            root_pos_w,
            source_timestamps_seconds,
            target_timestamps_seconds,
            time_dimension,
        ),
        "root_quat_w": spherically_resample_wxyz_quaternion_tensor_at_explicit_timestamps(
            root_quat_w,
            source_timestamps_seconds,
            target_timestamps_seconds,
            time_dimension,
        ),
        "body_pos_w": linearly_resample_motion_tensor_at_explicit_timestamps(
            body_pos_w,
            source_timestamps_seconds,
            target_timestamps_seconds,
            time_dimension,
        ),
    }
