"""Evaluation MotionLib that decodes BEDLAM normalized-x0 shards on demand."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch

from gear_sonic.data_process.bedlam_sharded_normalized_x0_candidate_reader import (
    BEDLAM_NORMALIZED_X0_DIMENSION,
    BEDLAM_NORMALIZED_X0_SHARD_FORMAT,
    decode_bedlam_normalized_x0_to_tracker_kinematics,
    torch_load_cpu_with_mmap,
)
from gear_sonic.data_process.physmodpo_direct_npz_motion_manifest import (
    is_bedlam_sharded_normalized_x0_motion_manifest,
    load_direct_npz_motion_manifest,
)
from gear_sonic.data_process.prepare_batched_g1_motion_lib import (
    _compute_initial_support_grounding_offsets,
)
from gear_sonic.utils.motion_lib.physmodpo_direct_npz_motion_lib_robot import (
    PhysMoDPODirectNpzMotionLibRobot,
    _convert_physmodpo_sample_to_minimal_sonic_fk_inputs,
)
from gear_sonic.utils.motion_lib.motion_lib_robot import MotionLibRobot


class BedlamShardedNormalizedX0MotionLibRobot(PhysMoDPODirectNpzMotionLibRobot):
    """Decode only the BEDLAM shard samples assigned to the current rank."""

    def load_data(self, motion_file: str) -> None:
        manifest = load_direct_npz_motion_manifest(motion_file)
        if not is_bedlam_sharded_normalized_x0_motion_manifest(manifest):
            raise ValueError(f"Expected a BEDLAM normalized-x0 manifest: {motion_file}")
        pred_stats_path = os.path.abspath(str(manifest["pred_stats_path"]))
        with np.load(pred_stats_path, allow_pickle=False) as pred_stats:
            self._bedlam_pred_mean = np.asarray(
                pred_stats["pred_mean"], dtype=np.float32
            ).copy()  # (189,) float32 CPU
            self._bedlam_pred_std = np.asarray(
                pred_stats["pred_std"], dtype=np.float32
            ).copy()  # (189,) float32 CPU
        if (
            self._bedlam_pred_mean.shape != (BEDLAM_NORMALIZED_X0_DIMENSION,)
            or self._bedlam_pred_std.shape != (BEDLAM_NORMALIZED_X0_DIMENSION,)
        ):
            raise ValueError(f"Unexpected BEDLAM decoder stats in {pred_stats_path}")
        if (
            not np.isfinite(self._bedlam_pred_mean).all()
            or not np.isfinite(self._bedlam_pred_std).all()
            or np.any(self._bedlam_pred_std <= 0.0)
        ):
            raise ValueError(f"Invalid BEDLAM decoder stats in {pred_stats_path}")
        super().load_data(motion_file)

    def load_motion_with_skeleton(
        self,
        ids: np.ndarray,
        motion_data_list: np.ndarray,
        smpl_data_list: Any,
        object_data_list: Any,
        soma_data_list: Any,
        fix_height: Any,
        target_heading: Any,
        max_len: int,
        is_evaluation: bool,
        queue: Any,
        pid: int,
    ) -> dict[int, Any]:
        """Resolve selected x0 records shard-by-shard, then use stock SONIC FK."""
        records_by_source_pt: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for motion_list_index, motion_record in enumerate(motion_data_list):
            source_pt = os.path.abspath(str(motion_record["source_pt"]))
            records_by_source_pt.setdefault(source_pt, []).append(
                (motion_list_index, motion_record)
            )

        decoder_device = torch.device(self._device)
        pred_mean = torch.from_numpy(self._bedlam_pred_mean).to(
            device=decoder_device
        )  # (189,) float32 device
        pred_std = torch.from_numpy(self._bedlam_pred_std).to(
            device=decoder_device
        )  # (189,) float32 device
        resolved_motion_data: list[dict[str, Any] | None] = [None] * len(
            motion_data_list
        )
        manifest_num_samples = int(
            self.m_cfg.get("direct_npz_samples_per_condition", 128)
        )

        for source_pt in sorted(records_by_source_pt):
            source_shard = torch_load_cpu_with_mmap(source_pt)
            if source_shard.get("format") != BEDLAM_NORMALIZED_X0_SHARD_FORMAT:
                raise ValueError(f"Unexpected BEDLAM candidate shard: {source_pt}")
            source_records = list(source_shard["records"])
            records_by_source_record_index: dict[
                int, list[tuple[int, dict[str, Any]]]
            ] = {}
            for motion_list_index, motion_record in records_by_source_pt[source_pt]:
                source_record_index = int(motion_record["source_record_index"])
                records_by_source_record_index.setdefault(
                    source_record_index, []
                ).append((motion_list_index, motion_record))

            for source_record_index in sorted(records_by_source_record_index):
                if not 0 <= source_record_index < len(source_records):
                    raise IndexError(
                        f"Invalid source record {source_record_index} for {source_pt}"
                    )
                source_record = source_records[source_record_index]
                indexed_motion_records = records_by_source_record_index[
                    source_record_index
                ]
                condition_indices = {
                    int(motion_record["condition_index"])
                    for _, motion_record in indexed_motion_records
                }
                if condition_indices != {int(source_record["condition_index"])}:
                    raise ValueError(
                        f"Condition metadata mismatch for record {source_record_index} in "
                        f"{source_pt}"
                    )
                sample_offsets = [
                    int(motion_record["sample_offset"])
                    for _, motion_record in indexed_motion_records
                ]
                sample_offset_tensor = torch.tensor(
                    sample_offsets, dtype=torch.long
                )  # (K,) int64 CPU
                if (
                    int(sample_offset_tensor.min()) < 0
                    or int(sample_offset_tensor.max()) >= manifest_num_samples
                ):
                    raise ValueError(
                        f"Invalid sample offsets for condition {condition_indices}: "
                        f"{sample_offsets}"
                    )

                num_frame_values = {
                    int(motion_record["num_frames"])
                    for _, motion_record in indexed_motion_records
                }
                fps_values = {
                    float(motion_record["fps"])
                    for _, motion_record in indexed_motion_records
                }
                padded_num_frame_values = {
                    int(motion_record["padded_num_frames"])
                    for _, motion_record in indexed_motion_records
                }
                if (
                    len(num_frame_values) != 1
                    or len(fps_values) != 1
                    or len(padded_num_frame_values) != 1
                ):
                    raise ValueError(f"Inconsistent BEDLAM metadata for {source_pt}")
                num_frames = num_frame_values.pop()
                fps = fps_values.pop()
                padded_num_frames = padded_num_frame_values.pop()

                candidates = source_record["candidates"]
                expected_candidate_shape = (
                    manifest_num_samples,
                    padded_num_frames,
                    BEDLAM_NORMALIZED_X0_DIMENSION,
                )
                if tuple(candidates.shape) != expected_candidate_shape:
                    raise ValueError(
                        f"Unexpected candidates shape in {source_pt}: "
                        f"{tuple(candidates.shape)}, expected {expected_candidate_shape}"
                    )
                condition = source_record["condition"]
                if int(condition["length"].item()) != num_frames:
                    raise ValueError(
                        f"BEDLAM length mismatch for condition {condition_indices}"
                    )
                # This is source-video visibility and can contain internal gaps;
                # the generated motion still spans every frame up to `length`.
                valid_mask = condition["valid_mask"]  # (T_pad,) bool CPU
                if (
                    valid_mask.shape != (padded_num_frames,)
                    or valid_mask.dtype != torch.bool
                    or not bool(valid_mask[:num_frames].any())
                    or bool(valid_mask[num_frames:].any())
                ):
                    raise ValueError(
                        f"Unexpected BEDLAM valid_mask for condition {condition_indices}"
                    )
                condition_fps = float(condition["gt"]["fps"].item())
                if abs(condition_fps - fps) > 1e-6:
                    raise ValueError(
                        f"BEDLAM fps mismatch for condition {condition_indices}: "
                        f"{condition_fps} versus {fps}"
                    )

                normalized_x0 = candidates.index_select(
                    0, sample_offset_tensor
                )[:, :num_frames].to(
                    device=decoder_device
                )  # (K, T, 189) float32 device
                camera_angular_velocity = condition["cam_angvel"][:num_frames].to(
                    device=decoder_device
                )  # (T, 6) float32 device
                initial_root_position_y_up = condition["gt"]["body_pos_w"][
                    0, 0
                ].to(device=decoder_device)  # (3,) float32 device
                if (
                    not bool(torch.isfinite(normalized_x0).all())
                    or not bool(torch.isfinite(camera_angular_velocity).all())
                    or not bool(torch.isfinite(initial_root_position_y_up).all())
                ):
                    raise ValueError(
                        f"Non-finite BEDLAM source values for condition {condition_indices}"
                    )

                joint_pos_device, root_pos_w_device, root_quat_w_device = (
                    decode_bedlam_normalized_x0_to_tracker_kinematics(
                        normalized_x0,
                        camera_angular_velocity,
                        initial_root_position_y_up,
                        pred_mean,
                        pred_std,
                    )
                )
                joint_pos = (
                    joint_pos_device.detach().cpu().numpy().astype(np.float32, copy=False)
                )  # (K, T, 29) float32 CPU
                root_pos_w = (
                    root_pos_w_device.detach().cpu().numpy().astype(np.float32, copy=False)
                )  # (K, T, 3) float32 CPU
                root_quat_w = (
                    root_quat_w_device.detach().cpu().numpy().astype(np.float32, copy=False)
                )  # (K, T, 4) float32 CPU, wxyz
                for array_name, array in (
                    ("joint_pos", joint_pos),
                    ("root_pos_w", root_pos_w),
                    ("root_quat_w", root_quat_w),
                ):
                    if not np.isfinite(array).all():
                        raise ValueError(
                            f"Decoded non-finite {array_name} for condition "
                            f"{condition_indices}"
                        )
                quaternion_norm_error = np.abs(
                    np.linalg.norm(root_quat_w, axis=-1) - 1.0
                )  # (K, T) float32 CPU
                if float(quaternion_norm_error.max()) > 1e-4:
                    raise ValueError(
                        f"Decoded root quaternion norm error "
                        f"{float(quaternion_norm_error.max())} for {condition_indices}"
                    )

                grounding_offsets = _compute_initial_support_grounding_offsets(
                    joint_pos,
                    root_pos_w,
                    root_quat_w,
                    self.mesh_parsers,
                )  # (K,) float32 CPU, meters
                root_pos_w = root_pos_w.copy()
                root_pos_w[:, :, 2] += grounding_offsets[:, None]
                for condition_sample_index, (motion_list_index, _) in enumerate(
                    indexed_motion_records
                ):
                    resolved_motion_data[motion_list_index] = (
                        _convert_physmodpo_sample_to_minimal_sonic_fk_inputs(
                            joint_pos[condition_sample_index],
                            root_pos_w[condition_sample_index],
                            root_quat_w[condition_sample_index],
                            fps,
                        )
                    )
                del (
                    normalized_x0,
                    camera_angular_velocity,
                    initial_root_position_y_up,
                    joint_pos_device,
                    root_pos_w_device,
                    root_quat_w_device,
                )
            del source_shard

        if any(motion_entry is None for motion_entry in resolved_motion_data):
            raise RuntimeError("Failed to resolve every selected BEDLAM x0 motion")
        resolved_motion_data_array = np.asarray(
            resolved_motion_data, dtype=object
        )  # (N,) object CPU
        return MotionLibRobot.load_motion_with_skeleton(
            self,
            ids,
            resolved_motion_data_array,
            smpl_data_list,
            object_data_list,
            soma_data_list,
            fix_height,
            target_heading,
            max_len,
            is_evaluation,
            queue,
            pid,
        )
