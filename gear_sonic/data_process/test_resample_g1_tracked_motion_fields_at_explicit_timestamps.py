"""Focused tests for explicit-timestamp tracked-motion resampling."""

import torch

from gear_sonic.data_process.resample_g1_tracked_motion_fields_at_explicit_timestamps import (
    linearly_resample_motion_tensor_at_explicit_timestamps,
    resample_g1_tracked_motion_fields_at_explicit_timestamps,
    spherically_resample_wxyz_quaternion_tensor_at_explicit_timestamps,
)


def test_linear_interpolation_uses_requested_nonuniform_timestamps() -> None:
    # (6,) float64 CPU, seconds
    source_timestamps_seconds = torch.tensor(
        [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=torch.float64
    )
    # (3,) float64 CPU, seconds
    target_timestamps_seconds = torch.tensor([0.33, 0.67, 1.0], dtype=torch.float64)
    # (6, 1) float32 CPU
    source_values = (10.0 * source_timestamps_seconds).float().unsqueeze(-1)

    # (3, 1) float32 CPU
    resampled_values = linearly_resample_motion_tensor_at_explicit_timestamps(
        source_values,
        source_timestamps_seconds,
        target_timestamps_seconds,
        time_dimension=0,
    )

    expected_values = torch.tensor([[3.3], [6.7], [10.0]], dtype=torch.float32)
    torch.testing.assert_close(resampled_values, expected_values)


def test_wxyz_slerp_uses_requested_nonuniform_timestamps() -> None:
    # (6,) float64 CPU, seconds
    source_timestamps_seconds = torch.tensor(
        [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=torch.float64
    )
    # (3,) float64 CPU, seconds
    target_timestamps_seconds = torch.tensor([0.33, 0.67, 1.0], dtype=torch.float64)
    # (6,) float32 CPU, radians
    source_yaw_angles = source_timestamps_seconds.float()
    # (6, 4) float32 CPU, wxyz
    source_quaternions_wxyz = torch.stack(
        [
            torch.cos(source_yaw_angles / 2.0),
            torch.zeros_like(source_yaw_angles),
            torch.zeros_like(source_yaw_angles),
            torch.sin(source_yaw_angles / 2.0),
        ],
        dim=-1,
    )

    # (3, 4) float32 CPU, wxyz
    resampled_quaternions_wxyz = (
        spherically_resample_wxyz_quaternion_tensor_at_explicit_timestamps(
            source_quaternions_wxyz,
            source_timestamps_seconds,
            target_timestamps_seconds,
            time_dimension=0,
        )
    )
    # (3,) float32 CPU, radians
    expected_yaw_angles = target_timestamps_seconds.float()
    # (3, 4) float32 CPU, wxyz
    expected_quaternions_wxyz = torch.stack(
        [
            torch.cos(expected_yaw_angles / 2.0),
            torch.zeros_like(expected_yaw_angles),
            torch.zeros_like(expected_yaw_angles),
            torch.sin(expected_yaw_angles / 2.0),
        ],
        dim=-1,
    )
    torch.testing.assert_close(resampled_quaternions_wxyz, expected_quaternions_wxyz)


def test_four_field_helper_preserves_batched_export_shapes() -> None:
    num_samples = 2
    num_source_frames = 6
    num_target_frames = 3
    # (6,) float32 CPU, seconds
    source_timestamps_seconds = torch.linspace(0.0, 1.0, num_source_frames)
    # (3,) float32 CPU, seconds
    target_timestamps_seconds = torch.tensor([0.33, 0.67, 1.0])
    # (2, 6, 29) float32 CPU, radians
    joint_pos = torch.randn(num_samples, num_source_frames, 29)
    # (2, 6, 3) float32 CPU, meters
    root_pos_w = torch.randn(num_samples, num_source_frames, 3)
    # (2, 6, 4) float32 CPU, wxyz
    root_quat_w = torch.nn.functional.normalize(
        torch.randn(num_samples, num_source_frames, 4), dim=-1
    )
    # (2, 6, 30, 3) float32 CPU, meters
    body_pos_w = torch.randn(num_samples, num_source_frames, 30, 3)

    resampled_fields = resample_g1_tracked_motion_fields_at_explicit_timestamps(
        joint_pos=joint_pos,
        root_pos_w=root_pos_w,
        root_quat_w=root_quat_w,
        body_pos_w=body_pos_w,
        source_timestamps_seconds=source_timestamps_seconds,
        target_timestamps_seconds=target_timestamps_seconds,
    )

    assert resampled_fields["joint_pos"].shape == (num_samples, num_target_frames, 29)
    assert resampled_fields["root_pos_w"].shape == (num_samples, num_target_frames, 3)
    assert resampled_fields["root_quat_w"].shape == (num_samples, num_target_frames, 4)
    assert resampled_fields["body_pos_w"].shape == (num_samples, num_target_frames, 30, 3)
    torch.testing.assert_close(
        torch.linalg.vector_norm(resampled_fields["root_quat_w"], dim=-1),
        torch.ones(num_samples, num_target_frames),
    )
