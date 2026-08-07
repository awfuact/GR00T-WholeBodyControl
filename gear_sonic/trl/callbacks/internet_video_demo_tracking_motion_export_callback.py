"""Internet-video evaluation callback with per-condition tracked-motion export."""

from __future__ import annotations

import json
import os
import traceback
from typing import Any

import numpy as np
import torch

from gear_sonic.data_process.resample_g1_tracked_motion_fields_at_explicit_timestamps import (
    resample_g1_tracked_motion_fields_at_explicit_timestamps,
)
from gear_sonic.trl.callbacks.im_eval_callback import ImEvalCallback


EXPORTED_TRACKED_MOTION_FIELD_NAMES = (
    "joint_pos",
    "root_pos_w",
    "root_quat_w",
    "body_pos_w",
)


class InternetVideoDemoTrackingMotionExportCallback(ImEvalCallback):
    """Run the standard imitation evaluation and export tracked G1 states at 30 Hz.

    The SONIC callback remains unchanged. This internet-video-specific subclass only hooks
    state collection around its rollout and delegates all metric computation to the parent.
    """

    def __init__(
        self,
        internet_video_manifest_path: str,
        tracked_motion_output_dir: str,
        tracked_motion_target_fps: float = 30.0,
        **im_eval_callback_arguments: Any,
    ) -> None:
        super().__init__(**im_eval_callback_arguments)
        self.internet_video_manifest_path = os.path.abspath(internet_video_manifest_path)
        self.tracked_motion_output_dir = os.path.abspath(tracked_motion_output_dir)
        self.tracked_motion_target_fps = float(tracked_motion_target_fps)
        if self.tracked_motion_target_fps <= 0.0:
            raise ValueError("tracked_motion_target_fps must be positive")

        with open(self.internet_video_manifest_path, encoding="utf-8") as manifest_file:
            self.internet_video_manifest = json.load(manifest_file)
        self.internet_video_motion_records: list[dict[str, Any]] = self.internet_video_manifest[
            "motions"
        ]
        manifest_motion_keys = self.internet_video_manifest["motion_keys"]
        record_motion_keys = [record["motion_key"] for record in self.internet_video_motion_records]
        if record_motion_keys != manifest_motion_keys:
            raise ValueError("Manifest motions and motion_keys are not in the same order")

        self.expected_condition_count = int(self.internet_video_manifest["model_count"]) * int(
            self.internet_video_manifest["condition_count"]
        )
        self.expected_samples_per_condition = int(
            self.internet_video_manifest["samples_per_condition"]
        )
        self.tracked_motion_export_error_log_path = os.path.join(
            self.tracked_motion_output_dir, "tracking_motion_export_errors.log"
        )

    def _pre_evaluate_policy(self, reset_env: bool = True) -> None:
        super()._pre_evaluate_policy(reset_env=reset_env)
        os.makedirs(self.tracked_motion_output_dir, exist_ok=True)
        with open(self.tracked_motion_export_error_log_path, "w", encoding="utf-8"):
            pass

        self._current_export_batch_has_initial_state = False
        self._current_export_batch_valid_environment_count = 0
        self._current_export_batch_global_motion_indices = torch.empty(0, dtype=torch.long)
        self._current_export_batch_motion_num_steps = torch.empty(0, dtype=torch.long)
        self._current_export_batch_motion_fps = torch.empty(0, dtype=torch.float64)
        self._current_export_batch_frames: dict[str, list[torch.Tensor]] = {
            field_name: [] for field_name in EXPORTED_TRACKED_MOTION_FIELD_NAMES
        }
        self._pending_condition_segments: dict[
            tuple[str, int, str], dict[str, Any]
        ] = {}
        self._exported_condition_identities: set[tuple[str, int, str]] = set()
        self._tracked_motion_export_failures: list[str] = []
        self._clamped_condition_endpoint_count = 0

    def _pre_eval_env_step(self, actor_state: dict) -> dict:
        if not self._current_export_batch_has_initial_state:
            self._begin_current_tracking_motion_export_batch()
            self._append_current_simulator_state_to_export_batch()
            self._current_export_batch_has_initial_state = True
        return super()._pre_eval_env_step(actor_state)

    def env_step(self, actor_state: dict) -> dict:
        actor_state = super().env_step(actor_state)
        self._append_current_simulator_state_to_export_batch()
        return actor_state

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
        remaining_motion_count = len(self.internet_video_motion_records) - batch_start_motion_index
        valid_environment_count = min(self.env.num_envs, max(remaining_motion_count, 0))
        if valid_environment_count <= 0:
            raise ValueError(
                f"No motions remain for export at batch start index {batch_start_motion_index}"
            )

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

        loaded_motion_keys = self.env._motion_lib._motion_data_keys[
            current_motion_ids.detach().cpu().numpy()
        ].tolist()
        expected_motion_keys = [
            self.internet_video_motion_records[global_motion_index]["motion_key"]
            for global_motion_index in global_motion_indices.tolist()
        ]
        if loaded_motion_keys != expected_motion_keys:
            raise ValueError(
                "Loaded MotionLib keys do not match manifest order: "
                f"loaded={loaded_motion_keys[:3]}, expected={expected_motion_keys[:3]}"
            )

        self._current_export_batch_valid_environment_count = valid_environment_count
        self._current_export_batch_global_motion_indices = global_motion_indices
        self._current_export_batch_motion_num_steps = motion_num_steps
        self._current_export_batch_motion_fps = motion_fps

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
            motion_record = self.internet_video_motion_records[global_motion_index]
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
            self.internet_video_motion_records[global_motion_index]
            for global_motion_index in segment_global_motion_indices.tolist()
        ]

        segment_sample_offsets = [int(record["sample_offset"]) for record in segment_motion_records]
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

        target_frame_counts = {int(record["num_frames"]) for record in segment_motion_records}
        target_fps_values = {float(record["fps"]) for record in segment_motion_records}
        if len(target_frame_counts) != 1 or len(target_fps_values) != 1:
            raise ValueError(f"Condition segment {condition_identity} has inconsistent source metadata")
        target_frame_count = target_frame_counts.pop()
        manifest_target_fps = target_fps_values.pop()
        if not np.isclose(manifest_target_fps, self.tracked_motion_target_fps):
            raise ValueError(
                f"Manifest FPS {manifest_target_fps} does not match requested export FPS "
                f"{self.tracked_motion_target_fps} for {condition_identity}"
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
        self._accumulate_resampled_condition_segment(
            condition_identity=condition_identity,
            segment_sample_offsets=segment_sample_offsets,
            resampled_segment_fields=resampled_segment_fields,
        )

    def _accumulate_resampled_condition_segment(
        self,
        condition_identity: tuple[str, int, str],
        segment_sample_offsets: list[int],
        resampled_segment_fields: dict[str, torch.Tensor],
    ) -> None:
        pending_condition = self._pending_condition_segments.setdefault(
            condition_identity,
            {
                "sample_offsets": [],
                "fields": {field_name: [] for field_name in EXPORTED_TRACKED_MOTION_FIELD_NAMES},
            },
        )
        pending_condition["sample_offsets"].extend(segment_sample_offsets)
        for field_name in EXPORTED_TRACKED_MOTION_FIELD_NAMES:
            pending_condition["fields"][field_name].append(resampled_segment_fields[field_name])

        accumulated_sample_count = len(pending_condition["sample_offsets"])
        if accumulated_sample_count > self.expected_samples_per_condition:
            raise ValueError(
                f"Condition {condition_identity} accumulated {accumulated_sample_count} samples; "
                f"expected {self.expected_samples_per_condition}"
            )
        if accumulated_sample_count < self.expected_samples_per_condition:
            return

        # (128,) int64 CPU, positions restoring the source NPZ sample-axis order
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
        for field_name in EXPORTED_TRACKED_MOTION_FIELD_NAMES:
            # (128, T_target, ...) float32 CPU
            concatenated_field = torch.cat(pending_condition["fields"][field_name], dim=0)
            condition_arrays[field_name] = (
                concatenated_field.index_select(0, sorted_sample_positions).numpy()
            )
        self._save_one_condition_tracking_motion_file(condition_identity, condition_arrays)
        self._exported_condition_identities.add(condition_identity)
        del self._pending_condition_segments[condition_identity]

    def _save_one_condition_tracking_motion_file(
        self,
        condition_identity: tuple[str, int, str],
        condition_arrays: dict[str, np.ndarray],
    ) -> None:
        model_name, condition_index, condition_name = condition_identity
        model_output_directory = os.path.join(self.tracked_motion_output_dir, model_name)
        os.makedirs(model_output_directory, exist_ok=True)
        output_file_name = (
            f"condition_{condition_index:03d}__{condition_name}__tracked_30fps.npz"
        )
        output_path = os.path.join(model_output_directory, output_file_name)
        temporary_output_path = output_path + ".tmp.npz"
        np.savez_compressed(
            temporary_output_path,
            joint_pos=condition_arrays["joint_pos"],
            root_pos_w=condition_arrays["root_pos_w"],
            root_quat_w=condition_arrays["root_quat_w"],
            body_pos_w=condition_arrays["body_pos_w"],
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
            f"joint_pos={condition_arrays['joint_pos'].shape}",
            flush=True,
        )

    def _clear_current_tracking_motion_export_batch(self) -> None:
        self._current_export_batch_has_initial_state = False
        self._current_export_batch_valid_environment_count = 0
        self._current_export_batch_global_motion_indices = torch.empty(0, dtype=torch.long)
        self._current_export_batch_motion_num_steps = torch.empty(0, dtype=torch.long)
        self._current_export_batch_motion_fps = torch.empty(0, dtype=torch.float64)
        self._current_export_batch_frames = {
            field_name: [] for field_name in EXPORTED_TRACKED_MOTION_FIELD_NAMES
        }

    def _validate_completed_tracking_motion_export(self) -> None:
        if self._pending_condition_segments:
            pending_summary = {
                "/".join([identity[0], f"condition_{identity[1]:03d}"]): len(
                    pending_condition["sample_offsets"]
                )
                for identity, pending_condition in self._pending_condition_segments.items()
            }
            raise RuntimeError(f"Incomplete condition exports remain: {pending_summary}")
        if self._tracked_motion_export_failures:
            raise RuntimeError(
                f"Failed to export {len(self._tracked_motion_export_failures)} condition segments; "
                f"see {self.tracked_motion_export_error_log_path}"
            )
        if len(self._exported_condition_identities) != self.expected_condition_count:
            raise RuntimeError(
                f"Exported {len(self._exported_condition_identities)} conditions; "
                f"expected {self.expected_condition_count}"
            )
        print(
            f"Completed tracked-motion export: conditions={self.expected_condition_count}, "
            f"target_fps={self.tracked_motion_target_fps:g}, "
            f"endpoint_clamps={self._clamped_condition_endpoint_count}, "
            f"output_dir={self.tracked_motion_output_dir}",
            flush=True,
        )
