"""Evaluate MuJoCo tracking success with SONIC's Isaac standardized criteria.

This file is intentionally standalone: it depends only on NumPy and does not
import SONIC, Isaac Lab, or MuJoCo.  The optional MuJoCo state reader uses the
standard ``model.body(name).id`` and ``data.xpos/xquat`` interfaces through
duck typing, so importing this module still does not require MuJoCo.

The implementation matches the standardized full-rollout criterion in
``gear_sonic/trl/callbacks/im_eval_callback.py``:

1. The absolute pelvis height error is greater than 0.25 m; or
2. The squared full pelvis orientation error is greater than 1.0 rad^2; or
3. The absolute world-Z error of either ankle or wrist is greater than 0.25 m.

Failure is latched if any active motion frame violates any condition.  A
simulation timeout is not a failure by itself.  Falling, joint limits, global
XY error, and end-effector XY error are not separate failure conditions.

Important integration requirements:

* All reference and robot positions must be expressed in the same world frame.
* Quaternions must use scalar-first ``(w, x, y, z)`` order.  MuJoCo
  ``data.xquat`` already uses this order.
* Compare synchronized reference and robot states at every control frame.  For
  SONIC this is normally 50 Hz; the thresholds themselves are frequency-free.
* Do not update the accumulator on padded frames after the reference motion has
  ended.  This reproduces Isaac eval's active-frame mask.

Minimal online usage::

    success_tracker = SonicStandardizedSuccessAccumulator()
    for frame_index in range(reference_frame_count):
        robot_state = read_sonic_tracking_state_from_mujoco(model, data)
        reference_state = select_sonic_tracking_state_from_reference_bodies(
            reference_body_positions_w[frame_index],
            reference_body_quaternions_wxyz[frame_index],
            reference_body_names,
        )
        success_tracker.update(
            reference_anchor_position_w=reference_state.anchor_position_w,
            robot_anchor_position_w=robot_state.anchor_position_w,
            reference_anchor_quaternion_wxyz=reference_state.anchor_quaternion_wxyz,
            robot_anchor_quaternion_wxyz=robot_state.anchor_quaternion_wxyz,
            reference_end_effector_positions_w=reference_state.end_effector_positions_w,
            robot_end_effector_positions_w=robot_state.end_effector_positions_w,
        )

    print(success_tracker.is_success)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


SONIC_ANCHOR_BODY_NAME = "pelvis"
SONIC_END_EFFECTOR_BODY_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)

SONIC_STANDARDIZED_ANCHOR_HEIGHT_THRESHOLD_M = 0.25
SONIC_STANDARDIZED_ANCHOR_ORIENTATION_SQUARED_THRESHOLD_RAD2 = 1.0
SONIC_STANDARDIZED_END_EFFECTOR_HEIGHT_THRESHOLD_M = 0.25


@dataclass(frozen=True)
class SonicTrackingState:
    """The body states required by the SONIC standardized success criterion."""

    anchor_position_w: np.ndarray  # (3,) float64, world frame
    anchor_quaternion_wxyz: np.ndarray  # (4,) float64, world frame
    end_effector_positions_w: np.ndarray  # (4, 3) float64, world frame


@dataclass(frozen=True)
class SonicStandardizedFrameResult:
    """Detailed result for one synchronized reference/robot frame."""

    anchor_height_error_m: float
    anchor_orientation_error_rad: float
    end_effector_height_errors_m: np.ndarray  # (4,) float64
    failed_anchor_height: bool
    failed_anchor_orientation: bool
    failed_end_effector_height: bool

    @property
    def is_failure(self) -> bool:
        return (
            self.failed_anchor_height
            or self.failed_anchor_orientation
            or self.failed_end_effector_height
        )


@dataclass(frozen=True)
class SonicStandardizedTrajectoryResult:
    """Detailed result for one complete reference/robot trajectory."""

    is_success: bool
    first_failure_frame_index: int | None
    valid_frame_mask: np.ndarray  # (T,) bool
    failure_per_frame: np.ndarray  # (T,) bool
    failed_anchor_height_per_frame: np.ndarray  # (T,) bool
    failed_anchor_orientation_per_frame: np.ndarray  # (T,) bool
    failed_end_effector_height_per_frame: np.ndarray  # (T,) bool
    anchor_height_errors_m: np.ndarray  # (T,) float64
    anchor_orientation_errors_rad: np.ndarray  # (T,) float64
    end_effector_height_errors_m: np.ndarray  # (T, 4) float64


def _require_array_shape(
    array: np.ndarray,
    expected_shape: tuple[int, ...],
    array_name: str,
) -> None:
    if array.shape != expected_shape:
        raise ValueError(
            f"{array_name} must have shape {expected_shape}, got {array.shape}."
        )


def _quaternion_multiply_wxyz(
    first_quaternion_wxyz: np.ndarray,
    second_quaternion_wxyz: np.ndarray,
) -> np.ndarray:
    """Multiply scalar-first quaternions with matching leading dimensions."""

    first_w, first_x, first_y, first_z = np.moveaxis(
        first_quaternion_wxyz, -1, 0
    )
    second_w, second_x, second_y, second_z = np.moveaxis(
        second_quaternion_wxyz, -1, 0
    )
    return np.stack(
        (
            first_w * second_w
            - first_x * second_x
            - first_y * second_y
            - first_z * second_z,
            first_w * second_x
            + first_x * second_w
            + first_y * second_z
            - first_z * second_y,
            first_w * second_y
            - first_x * second_z
            + first_y * second_w
            + first_z * second_x,
            first_w * second_z
            + first_x * second_y
            - first_y * second_x
            + first_z * second_w,
        ),
        axis=-1,
    )


def _quaternion_error_magnitude_wxyz(
    reference_quaternion_wxyz: np.ndarray,
    robot_quaternion_wxyz: np.ndarray,
) -> np.ndarray:
    """Match Isaac Lab ``quat_error_magnitude`` for unit quaternions."""

    if reference_quaternion_wxyz.shape != robot_quaternion_wxyz.shape:
        raise ValueError(
            "Reference and robot quaternion shapes must match, got "
            f"{reference_quaternion_wxyz.shape} and "
            f"{robot_quaternion_wxyz.shape}."
        )
    if reference_quaternion_wxyz.shape[-1] != 4:
        raise ValueError(
            "Quaternions must have final dimension 4 in (w, x, y, z) order."
        )

    robot_quaternion_conjugate_wxyz = robot_quaternion_wxyz.copy()
    robot_quaternion_conjugate_wxyz[..., 1:] *= -1.0
    quaternion_difference_wxyz = _quaternion_multiply_wxyz(
        reference_quaternion_wxyz,
        robot_quaternion_conjugate_wxyz,
    )

    # Isaac Lab flips negative-w quaternions before converting to axis-angle,
    # which selects the shortest equivalent rotation in [0, pi].
    quaternion_difference_wxyz = np.where(
        quaternion_difference_wxyz[..., 0:1] < 0.0,
        -quaternion_difference_wxyz,
        quaternion_difference_wxyz,
    )
    vector_magnitude = np.linalg.norm(
        quaternion_difference_wxyz[..., 1:], axis=-1
    )
    half_angle_rad = np.arctan2(
        vector_magnitude,
        quaternion_difference_wxyz[..., 0],
    )
    angle_rad = np.asarray(2.0 * half_angle_rad, dtype=np.float64)

    # Keep Isaac Lab's small-angle Taylor branch instead of assuming perfectly
    # normalized inputs.  This also makes the numerical behavior match its
    # axis_angle_from_quat implementation.
    sin_half_angle_over_angle = np.asarray(
        0.5 - angle_rad**2 / 48.0,
        dtype=np.float64,
    ).copy()
    np.divide(
        np.sin(half_angle_rad),
        angle_rad,
        out=sin_half_angle_over_angle,
        where=np.abs(angle_rad) > 1.0e-6,
    )
    axis_angle_error = (
        quaternion_difference_wxyz[..., 1:]
        / sin_half_angle_over_angle[..., None]
    )
    return np.linalg.norm(axis_angle_error, axis=-1)


def evaluate_sonic_standardized_frame(
    reference_anchor_position_w: np.ndarray,
    robot_anchor_position_w: np.ndarray,
    reference_anchor_quaternion_wxyz: np.ndarray,
    robot_anchor_quaternion_wxyz: np.ndarray,
    reference_end_effector_positions_w: np.ndarray,
    robot_end_effector_positions_w: np.ndarray,
    anchor_height_threshold_m: float = SONIC_STANDARDIZED_ANCHOR_HEIGHT_THRESHOLD_M,
    anchor_orientation_squared_threshold_rad2: float = (
        SONIC_STANDARDIZED_ANCHOR_ORIENTATION_SQUARED_THRESHOLD_RAD2
    ),
    end_effector_height_threshold_m: float = (
        SONIC_STANDARDIZED_END_EFFECTOR_HEIGHT_THRESHOLD_M
    ),
) -> SonicStandardizedFrameResult:
    """Evaluate one synchronized frame using SONIC standardized thresholds."""

    reference_anchor_position_w = np.asarray(
        reference_anchor_position_w, dtype=np.float64
    )
    robot_anchor_position_w = np.asarray(robot_anchor_position_w, dtype=np.float64)
    reference_anchor_quaternion_wxyz = np.asarray(
        reference_anchor_quaternion_wxyz, dtype=np.float64
    )
    robot_anchor_quaternion_wxyz = np.asarray(
        robot_anchor_quaternion_wxyz, dtype=np.float64
    )
    reference_end_effector_positions_w = np.asarray(
        reference_end_effector_positions_w, dtype=np.float64
    )
    robot_end_effector_positions_w = np.asarray(
        robot_end_effector_positions_w, dtype=np.float64
    )

    _require_array_shape(reference_anchor_position_w, (3,), "reference_anchor_position_w")
    _require_array_shape(robot_anchor_position_w, (3,), "robot_anchor_position_w")
    _require_array_shape(
        reference_anchor_quaternion_wxyz,
        (4,),
        "reference_anchor_quaternion_wxyz",
    )
    _require_array_shape(
        robot_anchor_quaternion_wxyz,
        (4,),
        "robot_anchor_quaternion_wxyz",
    )
    _require_array_shape(
        reference_end_effector_positions_w,
        (len(SONIC_END_EFFECTOR_BODY_NAMES), 3),
        "reference_end_effector_positions_w",
    )
    _require_array_shape(
        robot_end_effector_positions_w,
        (len(SONIC_END_EFFECTOR_BODY_NAMES), 3),
        "robot_end_effector_positions_w",
    )

    anchor_height_error_m = float(
        abs(reference_anchor_position_w[2] - robot_anchor_position_w[2])
    )
    anchor_orientation_error_rad = float(
        _quaternion_error_magnitude_wxyz(
            reference_anchor_quaternion_wxyz,
            robot_anchor_quaternion_wxyz,
        )
    )
    end_effector_height_errors_m = np.abs(
        reference_end_effector_positions_w[:, 2]
        - robot_end_effector_positions_w[:, 2]
    )  # (4,) float64

    failed_anchor_height = anchor_height_error_m > anchor_height_threshold_m
    failed_anchor_orientation = (
        anchor_orientation_error_rad**2
        > anchor_orientation_squared_threshold_rad2
    )
    failed_end_effector_height = bool(
        np.any(end_effector_height_errors_m > end_effector_height_threshold_m)
    )

    return SonicStandardizedFrameResult(
        anchor_height_error_m=anchor_height_error_m,
        anchor_orientation_error_rad=anchor_orientation_error_rad,
        end_effector_height_errors_m=end_effector_height_errors_m,
        failed_anchor_height=failed_anchor_height,
        failed_anchor_orientation=failed_anchor_orientation,
        failed_end_effector_height=failed_end_effector_height,
    )


class SonicStandardizedSuccessAccumulator:
    """Latch SONIC standardized failure over an online MuJoCo rollout."""

    def __init__(
        self,
        anchor_height_threshold_m: float = (
            SONIC_STANDARDIZED_ANCHOR_HEIGHT_THRESHOLD_M
        ),
        anchor_orientation_squared_threshold_rad2: float = (
            SONIC_STANDARDIZED_ANCHOR_ORIENTATION_SQUARED_THRESHOLD_RAD2
        ),
        end_effector_height_threshold_m: float = (
            SONIC_STANDARDIZED_END_EFFECTOR_HEIGHT_THRESHOLD_M
        ),
    ) -> None:
        self.anchor_height_threshold_m = anchor_height_threshold_m
        self.anchor_orientation_squared_threshold_rad2 = (
            anchor_orientation_squared_threshold_rad2
        )
        self.end_effector_height_threshold_m = end_effector_height_threshold_m
        self.reset()

    def reset(self) -> None:
        """Start accumulating a new motion."""

        self.processed_frame_count = 0
        self.active_frame_count = 0
        self.first_failure_frame_index: int | None = None
        self.failed_anchor_height = False
        self.failed_anchor_orientation = False
        self.failed_end_effector_height = False

    @property
    def is_success(self) -> bool:
        """Return true after at least one active frame and no latched failure."""

        return self.active_frame_count > 0 and self.first_failure_frame_index is None

    def update(
        self,
        reference_anchor_position_w: np.ndarray,
        robot_anchor_position_w: np.ndarray,
        reference_anchor_quaternion_wxyz: np.ndarray,
        robot_anchor_quaternion_wxyz: np.ndarray,
        reference_end_effector_positions_w: np.ndarray,
        robot_end_effector_positions_w: np.ndarray,
        frame_is_active: bool = True,
    ) -> SonicStandardizedFrameResult:
        """Evaluate one frame and latch failures only when the frame is active."""

        frame_result = evaluate_sonic_standardized_frame(
            reference_anchor_position_w=reference_anchor_position_w,
            robot_anchor_position_w=robot_anchor_position_w,
            reference_anchor_quaternion_wxyz=reference_anchor_quaternion_wxyz,
            robot_anchor_quaternion_wxyz=robot_anchor_quaternion_wxyz,
            reference_end_effector_positions_w=reference_end_effector_positions_w,
            robot_end_effector_positions_w=robot_end_effector_positions_w,
            anchor_height_threshold_m=self.anchor_height_threshold_m,
            anchor_orientation_squared_threshold_rad2=(
                self.anchor_orientation_squared_threshold_rad2
            ),
            end_effector_height_threshold_m=self.end_effector_height_threshold_m,
        )

        frame_index = self.processed_frame_count
        self.processed_frame_count += 1
        if not frame_is_active:
            return frame_result

        self.active_frame_count += 1
        self.failed_anchor_height |= frame_result.failed_anchor_height
        self.failed_anchor_orientation |= frame_result.failed_anchor_orientation
        self.failed_end_effector_height |= frame_result.failed_end_effector_height
        if frame_result.is_failure and self.first_failure_frame_index is None:
            self.first_failure_frame_index = frame_index
        return frame_result


def evaluate_sonic_standardized_trajectory(
    reference_anchor_positions_w: np.ndarray,
    robot_anchor_positions_w: np.ndarray,
    reference_anchor_quaternions_wxyz: np.ndarray,
    robot_anchor_quaternions_wxyz: np.ndarray,
    reference_end_effector_positions_w: np.ndarray,
    robot_end_effector_positions_w: np.ndarray,
    valid_frame_mask: np.ndarray | None = None,
    anchor_height_threshold_m: float = SONIC_STANDARDIZED_ANCHOR_HEIGHT_THRESHOLD_M,
    anchor_orientation_squared_threshold_rad2: float = (
        SONIC_STANDARDIZED_ANCHOR_ORIENTATION_SQUARED_THRESHOLD_RAD2
    ),
    end_effector_height_threshold_m: float = (
        SONIC_STANDARDIZED_END_EFFECTOR_HEIGHT_THRESHOLD_M
    ),
) -> SonicStandardizedTrajectoryResult:
    """Evaluate a complete trajectory, optionally excluding padded frames."""

    reference_anchor_positions_w = np.asarray(
        reference_anchor_positions_w, dtype=np.float64
    )
    robot_anchor_positions_w = np.asarray(robot_anchor_positions_w, dtype=np.float64)
    reference_anchor_quaternions_wxyz = np.asarray(
        reference_anchor_quaternions_wxyz, dtype=np.float64
    )
    robot_anchor_quaternions_wxyz = np.asarray(
        robot_anchor_quaternions_wxyz, dtype=np.float64
    )
    reference_end_effector_positions_w = np.asarray(
        reference_end_effector_positions_w, dtype=np.float64
    )
    robot_end_effector_positions_w = np.asarray(
        robot_end_effector_positions_w, dtype=np.float64
    )

    if reference_anchor_positions_w.ndim != 2:
        raise ValueError(
            "reference_anchor_positions_w must have shape (T, 3), got "
            f"{reference_anchor_positions_w.shape}."
        )
    frame_count = reference_anchor_positions_w.shape[0]
    expected_shapes = {
        "reference_anchor_positions_w": (frame_count, 3),
        "robot_anchor_positions_w": (frame_count, 3),
        "reference_anchor_quaternions_wxyz": (frame_count, 4),
        "robot_anchor_quaternions_wxyz": (frame_count, 4),
        "reference_end_effector_positions_w": (
            frame_count,
            len(SONIC_END_EFFECTOR_BODY_NAMES),
            3,
        ),
        "robot_end_effector_positions_w": (
            frame_count,
            len(SONIC_END_EFFECTOR_BODY_NAMES),
            3,
        ),
    }
    trajectory_arrays = {
        "reference_anchor_positions_w": reference_anchor_positions_w,
        "robot_anchor_positions_w": robot_anchor_positions_w,
        "reference_anchor_quaternions_wxyz": reference_anchor_quaternions_wxyz,
        "robot_anchor_quaternions_wxyz": robot_anchor_quaternions_wxyz,
        "reference_end_effector_positions_w": reference_end_effector_positions_w,
        "robot_end_effector_positions_w": robot_end_effector_positions_w,
    }
    for array_name, expected_shape in expected_shapes.items():
        _require_array_shape(
            trajectory_arrays[array_name], expected_shape, array_name
        )

    if valid_frame_mask is None:
        valid_frame_mask = np.ones(frame_count, dtype=bool)  # (T,) bool
    else:
        valid_frame_mask = np.asarray(valid_frame_mask, dtype=bool)
        _require_array_shape(valid_frame_mask, (frame_count,), "valid_frame_mask")
    if not np.any(valid_frame_mask):
        raise ValueError("valid_frame_mask must contain at least one active frame.")

    anchor_height_errors_m = np.abs(
        reference_anchor_positions_w[:, 2] - robot_anchor_positions_w[:, 2]
    )  # (T,) float64
    anchor_orientation_errors_rad = _quaternion_error_magnitude_wxyz(
        reference_anchor_quaternions_wxyz,
        robot_anchor_quaternions_wxyz,
    )  # (T,) float64
    end_effector_height_errors_m = np.abs(
        reference_end_effector_positions_w[:, :, 2]
        - robot_end_effector_positions_w[:, :, 2]
    )  # (T, 4) float64

    exceeded_anchor_height_per_frame = (
        anchor_height_errors_m > anchor_height_threshold_m
    )  # (T,) bool
    exceeded_anchor_orientation_per_frame = (
        anchor_orientation_errors_rad**2
        > anchor_orientation_squared_threshold_rad2
    )  # (T,) bool
    exceeded_end_effector_height_per_frame = np.any(
        end_effector_height_errors_m > end_effector_height_threshold_m,
        axis=-1,
    )  # (T,) bool
    failed_anchor_height_per_frame = np.logical_and(
        valid_frame_mask,
        exceeded_anchor_height_per_frame,
    )  # (T,) bool
    failed_anchor_orientation_per_frame = np.logical_and(
        valid_frame_mask,
        exceeded_anchor_orientation_per_frame,
    )  # (T,) bool
    failed_end_effector_height_per_frame = np.logical_and(
        valid_frame_mask,
        exceeded_end_effector_height_per_frame,
    )  # (T,) bool
    failure_per_frame = np.logical_or(
        np.logical_or(
            failed_anchor_height_per_frame,
            failed_anchor_orientation_per_frame,
        ),
        failed_end_effector_height_per_frame,
    )  # (T,) bool

    failure_frame_indices = np.flatnonzero(failure_per_frame)  # (F,) int64
    first_failure_frame_index = (
        int(failure_frame_indices[0]) if failure_frame_indices.size > 0 else None
    )
    return SonicStandardizedTrajectoryResult(
        is_success=first_failure_frame_index is None,
        first_failure_frame_index=first_failure_frame_index,
        valid_frame_mask=valid_frame_mask,
        failure_per_frame=failure_per_frame,
        failed_anchor_height_per_frame=failed_anchor_height_per_frame,
        failed_anchor_orientation_per_frame=failed_anchor_orientation_per_frame,
        failed_end_effector_height_per_frame=(
            failed_end_effector_height_per_frame
        ),
        anchor_height_errors_m=anchor_height_errors_m,
        anchor_orientation_errors_rad=anchor_orientation_errors_rad,
        end_effector_height_errors_m=end_effector_height_errors_m,
    )


def read_sonic_tracking_state_from_mujoco(
    model: Any,
    data: Any,
    anchor_body_name: str = SONIC_ANCHOR_BODY_NAME,
    end_effector_body_names: Sequence[str] = SONIC_END_EFFECTOR_BODY_NAMES,
) -> SonicTrackingState:
    """Read pelvis and end-effector world states from a MuJoCo ``MjData``."""

    anchor_body_id = int(model.body(anchor_body_name).id)
    end_effector_body_ids = [
        int(model.body(body_name).id) for body_name in end_effector_body_names
    ]
    return SonicTrackingState(
        anchor_position_w=np.asarray(
            data.xpos[anchor_body_id], dtype=np.float64
        ).copy(),  # (3,) float64, world frame
        anchor_quaternion_wxyz=np.asarray(
            data.xquat[anchor_body_id], dtype=np.float64
        ).copy(),  # (4,) float64, world frame
        end_effector_positions_w=np.asarray(
            data.xpos[end_effector_body_ids], dtype=np.float64
        ).copy(),  # (4, 3) float64, world frame
    )


def select_sonic_tracking_state_from_reference_bodies(
    reference_body_positions_w: np.ndarray,
    reference_body_quaternions_wxyz: np.ndarray,
    reference_body_names: Sequence[str],
    anchor_body_name: str = SONIC_ANCHOR_BODY_NAME,
    end_effector_body_names: Sequence[str] = SONIC_END_EFFECTOR_BODY_NAMES,
) -> SonicTrackingState:
    """Select the required named bodies from one reference-motion frame."""

    reference_body_positions_w = np.asarray(
        reference_body_positions_w, dtype=np.float64
    )
    reference_body_quaternions_wxyz = np.asarray(
        reference_body_quaternions_wxyz, dtype=np.float64
    )
    body_count = len(reference_body_names)
    _require_array_shape(
        reference_body_positions_w,
        (body_count, 3),
        "reference_body_positions_w",
    )
    _require_array_shape(
        reference_body_quaternions_wxyz,
        (body_count, 4),
        "reference_body_quaternions_wxyz",
    )

    body_name_to_index = {
        body_name: body_index
        for body_index, body_name in enumerate(reference_body_names)
    }
    anchor_body_index = body_name_to_index[anchor_body_name]
    end_effector_body_indices = [
        body_name_to_index[body_name] for body_name in end_effector_body_names
    ]
    return SonicTrackingState(
        anchor_position_w=reference_body_positions_w[anchor_body_index].copy(),
        anchor_quaternion_wxyz=reference_body_quaternions_wxyz[
            anchor_body_index
        ].copy(),
        end_effector_positions_w=reference_body_positions_w[
            end_effector_body_indices
        ].copy(),
    )


def _run_self_test() -> None:
    frame_count = 4
    reference_anchor_positions_w = np.zeros((frame_count, 3), dtype=np.float64)
    robot_anchor_positions_w = reference_anchor_positions_w.copy()
    reference_anchor_quaternions_wxyz = np.zeros(
        (frame_count, 4), dtype=np.float64
    )
    reference_anchor_quaternions_wxyz[:, 0] = 1.0
    robot_anchor_quaternions_wxyz = reference_anchor_quaternions_wxyz.copy()
    reference_end_effector_positions_w = np.zeros(
        (frame_count, len(SONIC_END_EFFECTOR_BODY_NAMES), 3), dtype=np.float64
    )
    robot_end_effector_positions_w = reference_end_effector_positions_w.copy()

    robot_anchor_positions_w[1, 2] = 0.251
    robot_end_effector_positions_w[2, 0, 2] = 0.251
    orientation_error_rad = 1.01
    robot_anchor_quaternions_wxyz[3] = np.array(
        [
            np.cos(orientation_error_rad / 2.0),
            np.sin(orientation_error_rad / 2.0),
            0.0,
            0.0,
        ],
        dtype=np.float64,
    )

    trajectory_result = evaluate_sonic_standardized_trajectory(
        reference_anchor_positions_w=reference_anchor_positions_w,
        robot_anchor_positions_w=robot_anchor_positions_w,
        reference_anchor_quaternions_wxyz=reference_anchor_quaternions_wxyz,
        robot_anchor_quaternions_wxyz=robot_anchor_quaternions_wxyz,
        reference_end_effector_positions_w=reference_end_effector_positions_w,
        robot_end_effector_positions_w=robot_end_effector_positions_w,
    )
    assert not trajectory_result.is_success
    assert trajectory_result.first_failure_frame_index == 1
    assert trajectory_result.failure_per_frame.tolist() == [False, True, True, True]

    valid_frame_mask = np.array([True, False, False, False], dtype=bool)
    masked_result = evaluate_sonic_standardized_trajectory(
        reference_anchor_positions_w=reference_anchor_positions_w,
        robot_anchor_positions_w=robot_anchor_positions_w,
        reference_anchor_quaternions_wxyz=reference_anchor_quaternions_wxyz,
        robot_anchor_quaternions_wxyz=robot_anchor_quaternions_wxyz,
        reference_end_effector_positions_w=reference_end_effector_positions_w,
        robot_end_effector_positions_w=robot_end_effector_positions_w,
        valid_frame_mask=valid_frame_mask,
    )
    assert masked_result.is_success

    success_accumulator = SonicStandardizedSuccessAccumulator()
    for frame_index in range(frame_count):
        success_accumulator.update(
            reference_anchor_position_w=reference_anchor_positions_w[frame_index],
            robot_anchor_position_w=robot_anchor_positions_w[frame_index],
            reference_anchor_quaternion_wxyz=(
                reference_anchor_quaternions_wxyz[frame_index]
            ),
            robot_anchor_quaternion_wxyz=robot_anchor_quaternions_wxyz[frame_index],
            reference_end_effector_positions_w=(
                reference_end_effector_positions_w[frame_index]
            ),
            robot_end_effector_positions_w=(
                robot_end_effector_positions_w[frame_index]
            ),
            frame_is_active=bool(valid_frame_mask[frame_index]),
        )
    assert success_accumulator.is_success == masked_result.is_success
    print("SONIC MuJoCo standardized success evaluator self-test passed.")


if __name__ == "__main__":
    _run_self_test()
