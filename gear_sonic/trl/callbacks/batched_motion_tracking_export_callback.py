"""Batched motion evaluation callback with per-condition tracked-motion export."""

from __future__ import annotations

import json
import os
import traceback
from typing import Any

import numpy as np
import torch

from gear_sonic.data_process.physmodpo_direct_npz_motion_manifest import (
    get_motion_keys_and_records_from_manifest,
)
from gear_sonic.data_process.resample_g1_tracked_motion_fields_at_explicit_timestamps import (
    resample_g1_tracked_motion_fields_at_explicit_timestamps,
)
from gear_sonic.trl.callbacks.im_eval_callback import ImEvalCallback


TRACKED_MOTION_TRAJECTORY_FIELD_NAMES = (
    "joint_pos",
    "root_pos_w",
    "root_quat_w",
    "body_pos_w",
)
EXPORTED_TRACKED_MOTION_FIELD_NAMES = (*TRACKED_MOTION_TRAJECTORY_FIELD_NAMES, "is_success")


class BatchedMotionTrackingExportCallback(ImEvalCallback):
    """Run full tracking rollout and export tracked G1 states at 30 Hz.

    This export-only callback skips body-error metrics and sanitizes numerically invalid
    tracked samples so one unstable simulation cannot discard the rest of a large job.
    """

    def __init__(
        self,
        motion_dataset_manifest_path: str,
        tracked_motion_output_dir: str,
        tracked_motion_target_fps: float = 30.0,
        compute_body_metrics: bool = False,
        **im_eval_callback_arguments: Any,
    ) -> None:
        im_eval_callback_arguments["skip_body_metrics"] = not bool(compute_body_metrics)
        super().__init__(**im_eval_callback_arguments)
        self.motion_dataset_manifest_path = os.path.abspath(motion_dataset_manifest_path)
        self.tracked_motion_output_dir = os.path.abspath(tracked_motion_output_dir)
        self.tracked_motion_target_fps = float(tracked_motion_target_fps)
        if self.tracked_motion_target_fps <= 0.0:
            raise ValueError("tracked_motion_target_fps must be positive")

        with open(self.motion_dataset_manifest_path, encoding="utf-8") as manifest_file:
            self.motion_dataset_manifest = json.load(manifest_file)
        _, self.motion_dataset_records = (
            get_motion_keys_and_records_from_manifest(self.motion_dataset_manifest)
        )

        self.expected_condition_count = int(self.motion_dataset_manifest["model_count"]) * int(
            self.motion_dataset_manifest["condition_count"]
        )
        self.expected_samples_per_condition = int(
            self.motion_dataset_manifest["samples_per_condition"]
        )
        condition_sample_offsets: dict[tuple[str, int, str], list[int]] = {}
        for record in self.motion_dataset_records:
            condition_identity = (
                record["model_name"],
                int(record["condition_index"]),
                record["condition_name"],
            )
            condition_sample_offsets.setdefault(condition_identity, []).append(
                int(record["sample_offset"])
            )
        self.expected_condition_identities = set(condition_sample_offsets)
        if len(self.expected_condition_identities) != self.expected_condition_count:
            raise ValueError(
                f"Manifest contains {len(self.expected_condition_identities)} unique conditions; "
                f"expected {self.expected_condition_count}"
            )
        for condition_identity, sample_offsets in condition_sample_offsets.items():
            sorted_sample_offsets = sorted(sample_offsets)
            if sorted_sample_offsets != list(range(self.expected_samples_per_condition)):
                raise ValueError(
                    f"Condition {condition_identity} has unexpected sample offsets: "
                    f"{sorted_sample_offsets}"
                )
        self.tracked_motion_export_error_log_path = ""
        self.tracked_motion_sanitization_log_path = ""

    def run_batched_motion_tracking_evaluation(
        self,
        *,
        args: Any,
        env: Any,
        model: Any,
        accelerator: Any,
    ) -> dict[str, Any]:
        """Run one dataset job without triggering the base callback's process exit.

        ``ImEvalCallback.evaluate_policy`` exits the process when ``eval_frequency``
        is one. Batched job sequences call this method directly with a non-one
        frequency so the same Isaac simulator can evaluate the next MotionLib.
        """
        if self.eval_frequency == 1:
            raise ValueError(
                "Repeated batched evaluation requires eval_frequency != 1 because the "
                "base ImEvalCallback exits the process after frequency-one evaluation"
            )
        self.args = args
        self.env = env
        self.model = model
        self.accelerator = accelerator
        self.device = accelerator.device
        self.model.eval()
        if not hasattr(self.model.policy, "distribution"):
            # SONIC's clear_rollout() unconditionally deletes this attribute. The
            # inference path does not recreate it before a second evaluation job.
            self.model.policy.distribution = None
        if getattr(self.model.policy, "has_aux_loss", False):
            # Older SONIC actors also delete these training-only attributes after
            # every rollout, while deterministic inference never recreates them.
            if not hasattr(self.model.policy, "aux_losses"):
                self.model.policy.aux_losses = None
            if not hasattr(self.model.policy, "aux_loss_coef"):
                self.model.policy.aux_loss_coef = None
        return self.evaluate_policy()

    def save_metrics_eval(self, metrics_eval: dict[str, Any]) -> None:
        """Write metrics when possible without allowing them to block motion export."""
        if self.accelerator.is_main_process:
            try:
                super().save_metrics_eval(metrics_eval)
            except Exception:  # noqa: BLE001
                os.makedirs(self.output_dir, exist_ok=True)
                metrics_error_log_path = os.path.join(
                    self.output_dir, "metrics_eval_errors.log"
                )
                with open(metrics_error_log_path, "a", encoding="utf-8") as error_log:
                    error_log.write(traceback.format_exc())
                    error_log.write("\n")
                    error_log.flush()

                metrics_output_path = os.path.join(self.output_dir, "metrics_eval.json")
                temporary_metrics_output_path = metrics_output_path + ".tmp"
                fallback_metrics = {
                    "body_metrics_skipped": True,
                    "metrics_write_failed": True,
                    "full_rollout_tracking": bool(self.full_rollout_tracking),
                    "full_rollout_tracking_failure_condition": (
                        self.full_rollout_tracking_failure_condition
                    ),
                }
                with open(
                    temporary_metrics_output_path, "w", encoding="utf-8"
                ) as metrics_file:
                    json.dump(fallback_metrics, metrics_file, indent=4)
                os.replace(temporary_metrics_output_path, metrics_output_path)
                print(
                    "Metric serialization failed after tracked motions were exported; "
                    f"wrote fallback metrics and logged the traceback to {metrics_error_log_path}"
                )
        self.accelerator.wait_for_everyone()

    def _pre_evaluate_policy(self, reset_env: bool = True) -> None:
        super()._pre_evaluate_policy(reset_env=reset_env)
        if self.env.num_envs % self.expected_samples_per_condition != 0:
            raise ValueError(
                f"num_envs={self.env.num_envs} must be divisible by "
                f"samples_per_condition={self.expected_samples_per_condition}. This keeps each "
                "condition on exactly one distributed rank and prevents concurrent NPZ writes."
            )
        os.makedirs(self.tracked_motion_output_dir, exist_ok=True)
        process_index = int(self.accelerator.process_index)
        self.tracked_motion_export_error_log_path = os.path.join(
            self.tracked_motion_output_dir,
            f"tracking_motion_export_errors_rank_{process_index:03d}.log",
        )
        self.tracked_motion_sanitization_log_path = os.path.join(
            self.tracked_motion_output_dir,
            f"tracking_motion_sanitized_samples_rank_{process_index:03d}.log",
        )
        # Create diagnostic logs lazily only when a failure or sanitized sample occurs.

        self._current_export_batch_has_initial_state = False
        self._current_export_batch_valid_environment_count = 0
        self._current_export_batch_global_motion_indices = torch.empty(0, dtype=torch.long)
        self._current_export_batch_motion_num_steps = torch.empty(0, dtype=torch.long)
        self._current_export_batch_motion_fps = torch.empty(0, dtype=torch.float64)
        self._current_export_batch_terminated = torch.empty(0, dtype=torch.bool)
        self._current_export_batch_frames: dict[str, list[torch.Tensor]] = {
            field_name: [] for field_name in TRACKED_MOTION_TRAJECTORY_FIELD_NAMES
        }
        self._pending_condition_segments: dict[
            tuple[str, int, str], dict[str, Any]
        ] = {}
        self._exported_condition_identities: set[tuple[str, int, str]] = set()
        self._tracked_motion_export_failures: list[str] = []
        self._sanitized_motion_count = 0
        self._clamped_condition_endpoint_count = 0

    def _pre_eval_env_step(self, actor_state: dict) -> dict:
        if not self._current_export_batch_has_initial_state:
            self._begin_current_tracking_motion_export_batch()
            if self._current_export_batch_valid_environment_count > 0:
                self._append_current_simulator_state_to_export_batch()
            self._current_export_batch_has_initial_state = True
        return super()._pre_eval_env_step(actor_state)

    def env_step(self, actor_state: dict) -> dict:
        actor_state = super().env_step(actor_state)
        if self._current_export_batch_valid_environment_count > 0:
            if not self.full_rollout_tracking:
                died_before_timeout = actor_state["dones"].bool().clone()
                died_before_timeout[actor_state["extras"]["time_outs"].bool()] = False
                # (num_envs,) bool cuda, true through the reference motion's timeout step
                motion_is_active = self.curr_steps <= (
                    self.env._motion_lib.get_motion_num_steps(self.env.motion_ids) - 1
                )
                newly_terminated = torch.logical_and(
                    died_before_timeout, motion_is_active
                )  # (num_envs,) bool cuda
                valid_environment_count = self._current_export_batch_valid_environment_count
                self._current_export_batch_terminated |= (
                    newly_terminated[:valid_environment_count].detach().cpu()
                )
            self._append_current_simulator_state_to_export_batch()
        return actor_state

    def _compute_full_rollout_tracking_failure(self) -> torch.Tensor:
        tracking_failure = super()._compute_full_rollout_tracking_failure()
        valid_environment_count = self._current_export_batch_valid_environment_count
        if valid_environment_count > 0:
            # (num_envs,) bool cuda, matches the active-frame mask used by ImEvalCallback
            motion_is_active = self.curr_steps <= (
                self.env._motion_lib.get_motion_num_steps(self.env.motion_ids) - 1
            )
            newly_failed = torch.logical_and(
                tracking_failure, motion_is_active
            )  # (num_envs,) bool cuda
            self._current_export_batch_terminated |= (
                newly_failed[:valid_environment_count].detach().cpu()
            )
        return tracking_failure

    def _post_eval_env_step(self, actor_state: dict) -> dict:
        previous_evaluation_loop_index = self.env_eval_loop_idx
        actor_state = super()._post_eval_env_step(actor_state)
        completed_one_motion_batch = self.env_eval_loop_idx > previous_evaluation_loop_index
        if completed_one_motion_batch:
            self._resample_and_accumulate_current_tracking_motion_export_batch()
            self._clear_current_tracking_motion_export_batch()

        if actor_state.get("end_eval", False):
            self._validate_completed_tracking_motion_export()
        return actor_state

    def _begin_current_tracking_motion_export_batch(self) -> None:
        batch_start_motion_index = int(self.env.start_idx)
        remaining_motion_count = len(self.motion_dataset_records) - batch_start_motion_index
        valid_environment_count = min(self.env.num_envs, max(remaining_motion_count, 0))
        self._current_export_batch_valid_environment_count = valid_environment_count
        if valid_environment_count == 0:
            self._current_export_batch_global_motion_indices = torch.empty(0, dtype=torch.long)
            self._current_export_batch_motion_num_steps = torch.empty(0, dtype=torch.long)
            self._current_export_batch_motion_fps = torch.empty(0, dtype=torch.float64)
            self._current_export_batch_terminated = torch.empty(0, dtype=torch.bool)
            return

        # (N_valid,) int64 cuda, indices into the currently loaded MotionLib batch
        current_motion_ids = self.env.motion_ids[:valid_environment_count]
        # (N_valid,) int64 CPU, indices into manifest['motions']
        global_motion_indices = (
            batch_start_motion_index + current_motion_ids.detach().cpu().to(torch.long)
        )
        expected_global_motion_indices = torch.arange(
            batch_start_motion_index,
            batch_start_motion_index + valid_environment_count,
            dtype=torch.long,
        )  # (N_valid,) int64 CPU
        if not torch.equal(global_motion_indices, expected_global_motion_indices):
            raise ValueError(
                "Evaluation environments are not assigned consecutive manifest motion indices: "
                f"actual={global_motion_indices[:10].tolist()}, "
                f"expected={expected_global_motion_indices[:10].tolist()}"
            )

        # (N_valid,) int32 CPU, number of valid 50 Hz states including the initial state
        motion_num_steps = (
            self.env._motion_lib.get_motion_num_steps(current_motion_ids).detach().cpu().to(torch.long)
        )
        # (N_valid,) float64 CPU, actual reference/tracker frame rates
        motion_fps = (
            self.env._motion_lib._motion_fps[current_motion_ids]
            .detach()
            .cpu()
            .to(torch.float64)
        )
        if not bool(torch.all(motion_fps == motion_fps[0])):
            raise ValueError("A tracking export batch contains more than one MotionLib FPS")

        # (N_valid,) int64 CPU, global indices selected when this MotionLib batch was loaded
        loaded_global_motion_indices = (
            self.env._motion_lib._curr_motion_ids[current_motion_ids]
            .detach()
            .cpu()
            .to(torch.long)
        )
        if not torch.equal(loaded_global_motion_indices, global_motion_indices):
            raise ValueError(
                "Loaded MotionLib global indices do not match the rank assignment: "
                f"loaded={loaded_global_motion_indices[:10].tolist()}, "
                f"expected={global_motion_indices[:10].tolist()}"
            )
        loaded_motion_keys = self.env._motion_lib._motion_data_keys[
            loaded_global_motion_indices.numpy()
        ].tolist()
        expected_motion_keys = [
            self.motion_dataset_records[global_motion_index]["motion_key"]
            for global_motion_index in global_motion_indices.tolist()
        ]
        if loaded_motion_keys != expected_motion_keys:
            raise ValueError(
                "Loaded MotionLib keys do not match manifest order: "
                f"loaded={loaded_motion_keys[:3]}, expected={expected_motion_keys[:3]}"
            )

        self._current_export_batch_global_motion_indices = global_motion_indices
        self._current_export_batch_motion_num_steps = motion_num_steps
        self._current_export_batch_motion_fps = motion_fps
        self._current_export_batch_terminated = torch.zeros(
            valid_environment_count, dtype=torch.bool
        )  # (N_valid,) bool CPU

    def _append_current_simulator_state_to_export_batch(self) -> None:
        valid_environment_count = self._current_export_batch_valid_environment_count
        robot = self.env.motion_command.robot
        # (N_valid, 3) float32 cuda, per-environment Isaac world origins
        environment_origins = self.env.env.scene.env_origins[:valid_environment_count]

        # (N_valid, 29) float32 CPU, radians in IsaacLab G1 joint order
        joint_pos = robot.data.joint_pos[:valid_environment_count].detach().cpu().clone()
        # (N_valid, 3) float32 CPU, meters in the motion-local world frame
        root_pos_w = (
            robot.data.root_pos_w[:valid_environment_count] - environment_origins
        ).detach().cpu().clone()
        # (N_valid, 4) float32 CPU, wxyz root orientation in world frame
        root_quat_w = robot.data.root_quat_w[:valid_environment_count].detach().cpu().clone()
        # (N_valid, 30, 3) float32 CPU, meters in IsaacLab body order and motion-local world frame
        body_pos_w = (
            robot.data.body_pos_w[:valid_environment_count]
            - environment_origins[:, None, :]
        ).detach().cpu().clone()

        if joint_pos.shape[1:] != (29,):
            raise ValueError(f"Expected exported joint_pos shape (N, 29), found {joint_pos.shape}")
        if root_pos_w.shape[1:] != (3,):
            raise ValueError(f"Expected exported root_pos_w shape (N, 3), found {root_pos_w.shape}")
        if root_quat_w.shape[1:] != (4,):
            raise ValueError(f"Expected exported root_quat_w shape (N, 4), found {root_quat_w.shape}")
        if body_pos_w.shape[1:] != (30, 3):
            raise ValueError(
                f"Expected exported body_pos_w shape (N, 30, 3), found {body_pos_w.shape}"
            )

        self._current_export_batch_frames["joint_pos"].append(joint_pos)
        self._current_export_batch_frames["root_pos_w"].append(root_pos_w)
        self._current_export_batch_frames["root_quat_w"].append(root_quat_w)
        self._current_export_batch_frames["body_pos_w"].append(body_pos_w)

    def _resample_and_accumulate_current_tracking_motion_export_batch(self) -> None:
        if self._current_export_batch_valid_environment_count == 0:
            return
        recorded_frame_count = len(self._current_export_batch_frames["joint_pos"])
        maximum_required_frame_count = int(self._current_export_batch_motion_num_steps.max().item())
        if recorded_frame_count < maximum_required_frame_count:
            raise ValueError(
                f"Recorded {recorded_frame_count} simulator states, but the longest motion requires "
                f"{maximum_required_frame_count} valid states"
            )

        grouped_local_environment_indices: dict[tuple[str, int, str], list[int]] = {}
        for local_environment_index, global_motion_index in enumerate(
            self._current_export_batch_global_motion_indices.tolist()
        ):
            motion_record = self.motion_dataset_records[global_motion_index]
            condition_identity = (
                motion_record["model_name"],
                int(motion_record["condition_index"]),
                motion_record["condition_name"],
            )
            grouped_local_environment_indices.setdefault(condition_identity, []).append(
                local_environment_index
            )

        for condition_identity in sorted(grouped_local_environment_indices):
            local_environment_indices = grouped_local_environment_indices[condition_identity]
            try:
                self._resample_and_accumulate_one_condition_segment(
                    condition_identity=condition_identity,
                    local_environment_indices=local_environment_indices,
                )
            except Exception:
                condition_label = "/".join(
                    [condition_identity[0], f"condition_{condition_identity[1]:03d}"]
                )
                self._tracked_motion_export_failures.append(condition_label)
                with open(
                    self.tracked_motion_export_error_log_path,
                    "a",
                    encoding="utf-8",
                    buffering=1,
                ) as error_log:
                    error_log.write(f"FAILED {condition_label}\n")
                    error_log.write(traceback.format_exc())
                    error_log.write("\n")
                    error_log.flush()

    def _resample_and_accumulate_one_condition_segment(
        self,
        condition_identity: tuple[str, int, str],
        local_environment_indices: list[int],
    ) -> None:
        # (S_segment,) int64 CPU, indices into the current environment batch
        local_environment_index_tensor = torch.tensor(local_environment_indices, dtype=torch.long)
        segment_global_motion_indices = self._current_export_batch_global_motion_indices[
            local_environment_index_tensor
        ]  # (S_segment,) int64 CPU
        segment_motion_records = [
            self.motion_dataset_records[global_motion_index]
            for global_motion_index in segment_global_motion_indices.tolist()
        ]

        segment_sample_offsets = [int(record["sample_offset"]) for record in segment_motion_records]
        segment_is_success = ~self._current_export_batch_terminated[
            local_environment_index_tensor
        ]  # (S_segment,) bool CPU
        segment_motion_num_steps = self._current_export_batch_motion_num_steps[
            local_environment_index_tensor
        ]  # (S_segment,) int64 CPU
        unique_motion_num_steps = torch.unique(segment_motion_num_steps)
        if unique_motion_num_steps.numel() != 1:
            raise ValueError(
                f"Condition segment {condition_identity} has different motion lengths: "
                f"{unique_motion_num_steps.tolist()}"
            )
        valid_source_frame_count = int(unique_motion_num_steps.item())

        segment_motion_fps = self._current_export_batch_motion_fps[
            local_environment_index_tensor
        ]  # (S_segment,) float64 CPU
        unique_motion_fps = torch.unique(segment_motion_fps)
        if unique_motion_fps.numel() != 1:
            raise ValueError(
                f"Condition segment {condition_identity} has different source FPS values: "
                f"{unique_motion_fps.tolist()}"
            )
        source_tracking_fps = float(unique_motion_fps.item())

        original_frame_counts = {int(record["num_frames"]) for record in segment_motion_records}
        original_fps_values = {float(record["fps"]) for record in segment_motion_records}
        if len(original_frame_counts) != 1 or len(original_fps_values) != 1:
            raise ValueError(f"Condition segment {condition_identity} has inconsistent source metadata")
        original_frame_count = original_frame_counts.pop()
        original_fps = original_fps_values.pop()
        original_duration_seconds = (original_frame_count - 1) / original_fps
        target_frame_count = (
            int(np.floor(original_duration_seconds * self.tracked_motion_target_fps + 1e-9)) + 1
        )

        # (S_segment, T_source, 29) float32 CPU, radians
        joint_pos = torch.stack(
            [
                frame[local_environment_index_tensor]
                for frame in self._current_export_batch_frames["joint_pos"][
                    :valid_source_frame_count
                ]
            ],
            dim=1,
        )
        # (S_segment, T_source, 3) float32 CPU, meters
        root_pos_w = torch.stack(
            [
                frame[local_environment_index_tensor]
                for frame in self._current_export_batch_frames["root_pos_w"][
                    :valid_source_frame_count
                ]
            ],
            dim=1,
        )
        # (S_segment, T_source, 4) float32 CPU, wxyz
        root_quat_w = torch.stack(
            [
                frame[local_environment_index_tensor]
                for frame in self._current_export_batch_frames["root_quat_w"][
                    :valid_source_frame_count
                ]
            ],
            dim=1,
        )
        # (S_segment, T_source, 30, 3) float32 CPU, meters
        body_pos_w = torch.stack(
            [
                frame[local_environment_index_tensor]
                for frame in self._current_export_batch_frames["body_pos_w"][
                    :valid_source_frame_count
                ]
            ],
            dim=1,
        )

        source_segment_fields = {
            "joint_pos": joint_pos,
            "root_pos_w": root_pos_w,
            "root_quat_w": root_quat_w,
            "body_pos_w": body_pos_w,
        }
        # (S_segment,) bool CPU; any invalid frame invalidates the complete motion sample.
        invalid_source_sample_mask = torch.zeros(
            len(segment_sample_offsets), dtype=torch.bool
        )
        for source_field in source_segment_fields.values():
            invalid_source_sample_mask |= ~torch.isfinite(source_field).reshape(
                source_field.shape[0], -1
            ).all(dim=1)
        root_quaternion_norms = torch.linalg.vector_norm(root_quat_w, dim=-1)
        invalid_source_sample_mask |= (
            ~torch.isfinite(root_quaternion_norms).all(dim=1)
            | (
                root_quaternion_norms
                <= torch.finfo(root_quat_w.dtype).eps
            ).any(dim=1)
        )
        if bool(invalid_source_sample_mask.any()):
            # SLERP requires valid source quaternions. These temporary safe values are
            # overwritten with all-zero exported trajectories after resampling.
            for source_field in source_segment_fields.values():
                source_field[invalid_source_sample_mask] = 0.0
            root_quat_w[invalid_source_sample_mask, :, 0] = 1.0
            segment_is_success[invalid_source_sample_mask] = False

        # (T_source,) float64 CPU, seconds; the initial state is at t=0
        source_timestamps_seconds = (
            torch.arange(valid_source_frame_count, dtype=torch.float64) / source_tracking_fps
        )
        # (T_target,) float64 CPU, seconds at the original 30 Hz timestamps
        target_timestamps_seconds = (
            torch.arange(target_frame_count, dtype=torch.float64) / self.tracked_motion_target_fps
        )
        endpoint_overrun_seconds = float(
            target_timestamps_seconds[-1] - source_timestamps_seconds[-1]
        )
        if endpoint_overrun_seconds > 0.0:
            maximum_allowed_endpoint_overrun_seconds = 1.0 / source_tracking_fps
            if endpoint_overrun_seconds > maximum_allowed_endpoint_overrun_seconds + 1e-9:
                raise ValueError(
                    f"Target endpoint exceeds tracked endpoint by {endpoint_overrun_seconds:.9f}s, "
                    f"more than one {source_tracking_fps:g} Hz timestep"
                )
            # MotionLib's canonical 30->50 interpolation omits the original final timestamp.
            # Holding the final valid simulated state preserves the original 30 Hz frame count.
            target_timestamps_seconds[-1] = source_timestamps_seconds[-1]
            self._clamped_condition_endpoint_count += 1

        resampled_segment_fields = resample_g1_tracked_motion_fields_at_explicit_timestamps(
            joint_pos=joint_pos,
            root_pos_w=root_pos_w,
            root_quat_w=root_quat_w,
            body_pos_w=body_pos_w,
            source_timestamps_seconds=source_timestamps_seconds,
            target_timestamps_seconds=target_timestamps_seconds,
            time_dimension=1,
        )
        # (S_segment,) bool CPU
        invalid_resampled_sample_mask = torch.zeros(
            len(segment_sample_offsets), dtype=torch.bool
        )
        for resampled_field in resampled_segment_fields.values():
            invalid_resampled_sample_mask |= ~torch.isfinite(resampled_field).reshape(
                resampled_field.shape[0], -1
            ).all(dim=1)
        sanitized_sample_mask = torch.logical_or(
            invalid_source_sample_mask,
            invalid_resampled_sample_mask,
        )  # (S_segment,) bool CPU
        if bool(sanitized_sample_mask.any()):
            for resampled_field in resampled_segment_fields.values():
                resampled_field[sanitized_sample_mask] = 0.0
            segment_is_success[sanitized_sample_mask] = False
            sanitized_sample_offsets = [
                sample_offset
                for sample_offset, should_sanitize in zip(
                    segment_sample_offsets,
                    sanitized_sample_mask.tolist(),
                    strict=True,
                )
                if should_sanitize
            ]
            self._sanitized_motion_count += len(sanitized_sample_offsets)
            condition_label = "/".join(
                [condition_identity[0], f"condition_{condition_identity[1]:03d}"]
            )
            with open(
                self.tracked_motion_sanitization_log_path,
                "a",
                encoding="utf-8",
                buffering=1,
            ) as sanitization_log:
                sanitization_log.write(
                    f"SANITIZED {condition_label} sample_offsets="
                    f"{sanitized_sample_offsets}\n"
                )
                sanitization_log.flush()
        self._accumulate_resampled_condition_segment(
            condition_identity=condition_identity,
            segment_sample_offsets=segment_sample_offsets,
            resampled_segment_fields=resampled_segment_fields,
            segment_is_success=segment_is_success,
        )

    def _accumulate_resampled_condition_segment(
        self,
        condition_identity: tuple[str, int, str],
        segment_sample_offsets: list[int],
        resampled_segment_fields: dict[str, torch.Tensor],
        segment_is_success: torch.Tensor,
    ) -> None:
        pending_condition = self._pending_condition_segments.setdefault(
            condition_identity,
            {
                "sample_offsets": [],
                "trajectory_fields": {
                    field_name: [] for field_name in TRACKED_MOTION_TRAJECTORY_FIELD_NAMES
                },
                "is_success": [],
            },
        )
        pending_condition["sample_offsets"].extend(segment_sample_offsets)
        for field_name in TRACKED_MOTION_TRAJECTORY_FIELD_NAMES:
            pending_condition["trajectory_fields"][field_name].append(
                resampled_segment_fields[field_name]
            )
        pending_condition["is_success"].append(segment_is_success)

        accumulated_sample_count = len(pending_condition["sample_offsets"])
        if accumulated_sample_count > self.expected_samples_per_condition:
            raise ValueError(
                f"Condition {condition_identity} accumulated {accumulated_sample_count} samples; "
                f"expected {self.expected_samples_per_condition}"
            )
        if accumulated_sample_count < self.expected_samples_per_condition:
            return

        # (S_condition,) int64 CPU, positions restoring the source NPZ sample-axis order
        sorted_sample_positions = torch.argsort(
            torch.tensor(pending_condition["sample_offsets"], dtype=torch.long)
        )
        sorted_sample_offsets = [
            pending_condition["sample_offsets"][position]
            for position in sorted_sample_positions.tolist()
        ]
        if sorted_sample_offsets != list(range(self.expected_samples_per_condition)):
            raise ValueError(
                f"Condition {condition_identity} has unexpected sample offsets: "
                f"{sorted_sample_offsets}"
            )

        condition_arrays: dict[str, np.ndarray] = {}
        for field_name in TRACKED_MOTION_TRAJECTORY_FIELD_NAMES:
            # (S_condition, T_target, ...) float32 CPU
            concatenated_field = torch.cat(
                pending_condition["trajectory_fields"][field_name], dim=0
            )
            condition_arrays[field_name] = (
                concatenated_field.index_select(0, sorted_sample_positions).numpy()
            )
        # (S_condition,) bool CPU
        concatenated_is_success = torch.cat(pending_condition["is_success"], dim=0)
        condition_arrays["is_success"] = concatenated_is_success.index_select(
            0, sorted_sample_positions
        ).numpy()
        self._save_one_condition_tracking_motion_file(condition_identity, condition_arrays)
        self._exported_condition_identities.add(condition_identity)
        del self._pending_condition_segments[condition_identity]

    def _save_one_condition_tracking_motion_file(
        self,
        condition_identity: tuple[str, int, str],
        condition_arrays: dict[str, np.ndarray],
    ) -> None:
        output_path = self._get_condition_tracking_motion_output_path(condition_identity)
        model_output_directory = os.path.dirname(output_path)
        os.makedirs(model_output_directory, exist_ok=True)
        temporary_output_path = output_path + ".tmp.npz"
        np.savez_compressed(
            temporary_output_path,
            joint_pos=condition_arrays["joint_pos"],
            root_pos_w=condition_arrays["root_pos_w"],
            root_quat_w=condition_arrays["root_quat_w"],
            body_pos_w=condition_arrays["body_pos_w"],
            is_success=condition_arrays["is_success"],
        )
        with np.load(temporary_output_path, allow_pickle=False) as saved_motion:
            if tuple(saved_motion.files) != EXPORTED_TRACKED_MOTION_FIELD_NAMES:
                raise ValueError(
                    f"Temporary export {temporary_output_path} contains unexpected keys: "
                    f"{saved_motion.files}"
                )
        os.replace(temporary_output_path, output_path)
        print(
            f"Saved tracked 30 Hz condition motion: {output_path} "
            f"joint_pos={condition_arrays['joint_pos'].shape}, "
            f"success={condition_arrays['is_success'].sum()}/"
            f"{condition_arrays['is_success'].shape[0]}",
            flush=True,
        )

    def _get_condition_tracking_motion_output_path(
        self, condition_identity: tuple[str, int, str]
    ) -> str:
        model_name, condition_index, condition_name = condition_identity
        model_output_directory = os.path.join(self.tracked_motion_output_dir, model_name)
        output_file_name = (
            f"condition_{condition_index:03d}__{condition_name}__tracked_30fps.npz"
        )
        return os.path.join(model_output_directory, output_file_name)

    def _clear_current_tracking_motion_export_batch(self) -> None:
        self._current_export_batch_has_initial_state = False
        self._current_export_batch_valid_environment_count = 0
        self._current_export_batch_global_motion_indices = torch.empty(0, dtype=torch.long)
        self._current_export_batch_motion_num_steps = torch.empty(0, dtype=torch.long)
        self._current_export_batch_motion_fps = torch.empty(0, dtype=torch.float64)
        self._current_export_batch_terminated = torch.empty(0, dtype=torch.bool)
        self._current_export_batch_frames = {
            field_name: [] for field_name in TRACKED_MOTION_TRAJECTORY_FIELD_NAMES
        }

    def _validate_completed_tracking_motion_export(self) -> None:
        # (5,) int64 cuda, local rank export summary
        local_export_summary = torch.tensor(
            [
                len(self._exported_condition_identities),
                len(self._tracked_motion_export_failures),
                len(self._pending_condition_segments),
                self._clamped_condition_endpoint_count,
                self._sanitized_motion_count,
            ],
            dtype=torch.long,
            device=self.env.device,
        )
        # (world_size, 5) int64 cuda, every rank's export summary
        gathered_export_summaries = self.accelerator.gather(local_export_summary).reshape(-1, 5)
        global_export_summary = gathered_export_summaries.sum(dim=0).cpu()
        self.accelerator.wait_for_everyone()

        exported_condition_count = int(global_export_summary[0].item())
        export_failure_count = int(global_export_summary[1].item())
        incomplete_condition_count = int(global_export_summary[2].item())
        endpoint_clamp_count = int(global_export_summary[3].item())
        sanitized_motion_count = int(global_export_summary[4].item())
        if export_failure_count > 0 or incomplete_condition_count > 0:
            raise RuntimeError(
                f"Distributed export has {export_failure_count} failed and "
                f"{incomplete_condition_count} incomplete condition segments. See the per-rank "
                f"error logs in {self.tracked_motion_output_dir}"
            )
        if exported_condition_count != self.expected_condition_count:
            raise RuntimeError(
                f"Distributed ranks exported {exported_condition_count} conditions; "
                f"expected {self.expected_condition_count}"
            )
        output_validation_failed = False
        if self.accelerator.is_main_process:
            try:
                self._validate_all_expected_condition_output_files()
            except Exception:
                output_validation_failed = True
                with open(
                    self.tracked_motion_export_error_log_path,
                    "a",
                    encoding="utf-8",
                    buffering=1,
                ) as error_log:
                    error_log.write("FAILED FINAL OUTPUT VALIDATION\n")
                    error_log.write(traceback.format_exc())
                    error_log.write("\n")
                    error_log.flush()
        # (1,) int64 cuda, nonzero only on rank zero when final file validation failed
        local_output_validation_status = torch.tensor(
            [int(output_validation_failed)], dtype=torch.long, device=self.env.device
        )
        gathered_output_validation_status = self.accelerator.gather(
            local_output_validation_status
        )  # (world_size,) int64 cuda
        if bool(gathered_output_validation_status.any()):
            rank_zero_error_log_path = os.path.join(
                self.tracked_motion_output_dir,
                "tracking_motion_export_errors_rank_000.log",
            )
            raise RuntimeError(
                "Final tracked-motion output validation failed; see "
                f"{rank_zero_error_log_path}"
            )

        if self.accelerator.is_main_process:
            print(
                f"Completed distributed tracked-motion export: "
                f"conditions={self.expected_condition_count}, "
                f"target_fps={self.tracked_motion_target_fps:g}, "
                f"endpoint_clamps={endpoint_clamp_count}, "
                f"sanitized_motions={sanitized_motion_count}, "
                f"world_size={self.accelerator.num_processes}, "
                f"output_dir={self.tracked_motion_output_dir}",
                flush=True,
            )

    def _validate_all_expected_condition_output_files(self) -> None:
        for condition_identity in sorted(self.expected_condition_identities):
            output_path = self._get_condition_tracking_motion_output_path(condition_identity)
            if not os.path.isfile(output_path):
                raise FileNotFoundError(f"Missing tracked condition export: {output_path}")
            with np.load(output_path, allow_pickle=False) as saved_motion:
                if tuple(saved_motion.files) != EXPORTED_TRACKED_MOTION_FIELD_NAMES:
                    raise ValueError(
                        f"Export {output_path} contains unexpected keys: {saved_motion.files}"
                    )
                for field_name in TRACKED_MOTION_TRAJECTORY_FIELD_NAMES:
                    trajectory = saved_motion[field_name]
                    if trajectory.shape[0] != self.expected_samples_per_condition:
                        raise ValueError(
                            f"Export {output_path} has {field_name} sample count "
                            f"{trajectory.shape[0]}; expected "
                            f"{self.expected_samples_per_condition}"
                        )
                    if trajectory.dtype != np.float32:
                        raise TypeError(
                            f"Export {output_path} has {field_name} dtype "
                            f"{trajectory.dtype}; expected float32"
                        )
                    if not np.isfinite(trajectory).all():
                        raise ValueError(
                            f"Export {output_path} contains non-finite {field_name}"
                        )
                is_success = saved_motion["is_success"]  # (S_condition,) bool CPU
                if is_success.shape != (self.expected_samples_per_condition,):
                    raise ValueError(
                        f"Export {output_path} has is_success shape {is_success.shape}; expected "
                        f"({self.expected_samples_per_condition},)"
                    )
                if is_success.dtype != np.bool_:
                    raise TypeError(
                        f"Export {output_path} has is_success dtype {is_success.dtype}; expected bool"
                    )
