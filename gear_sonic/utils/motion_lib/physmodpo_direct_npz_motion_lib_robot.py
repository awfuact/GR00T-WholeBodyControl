"""Evaluation-only MotionLib adapter that reads PhysMoDPO condition NPZ files directly."""

from __future__ import annotations

import os
import re
from typing import Any

import numpy as np
from scipy.spatial import transform

from gear_sonic.data_process.convert_soma_csv_to_motion_lib import DOF_AXIS, MJ_TO_IL
from gear_sonic.data_process.physmodpo_direct_npz_motion_manifest import (
    expand_physmodpo_direct_npz_motion_records,
    load_direct_npz_motion_manifest,
)
from gear_sonic.data_process.physmodpo_sharded_tracker_candidate_reader import (
    PHYSMODPO_TRACKER_ARRAY_NAMES,
)
from gear_sonic.data_process.prepare_batched_g1_motion_lib import (
    _compute_initial_support_grounding_offsets,
)
from gear_sonic.utils.motion_lib.motion_lib_base import MotionlibMode
from gear_sonic.utils.motion_lib.motion_lib_robot import MotionLibRobot


def _convert_physmodpo_sample_to_minimal_sonic_fk_inputs(
    joint_pos_isaaclab: np.ndarray,
    root_pos_w: np.ndarray,
    root_quat_wxyz: np.ndarray,
    fps: float,
) -> dict[str, Any]:
    """Convert only the three fields consumed by SONIC's FK loader."""
    num_frames = joint_pos_isaaclab.shape[0]
    joint_pos_mujoco = joint_pos_isaaclab[:, MJ_TO_IL]  # (T, 29) float32 CPU, radians
    root_quat_xyzw = root_quat_wxyz[:, [1, 2, 3, 0]]  # (T, 4) float32 CPU, xyzw
    pose_aa = np.zeros((num_frames, 30, 3), dtype=np.float32)  # (T, 30, 3) float32 CPU
    pose_aa[:, 0] = transform.Rotation.from_quat(root_quat_xyzw).as_rotvec().astype(
        np.float32
    )
    pose_aa[:, 1:] = (
        DOF_AXIS[None] * joint_pos_mujoco[:, :, None]
    )  # (T, 29, 3) float32 CPU
    return {
        "root_trans_offset": root_pos_w.astype(np.float32),  # (T, 3) float32 CPU, meters
        "pose_aa": pose_aa,
        "fps": float(fps),
    }


class PhysMoDPODirectNpzMotionLibRobot(MotionLibRobot):
    """Preserve SONIC FK/interpolation while removing the intermediate PKL cache."""

    def load_data(self, motion_file: str) -> None:
        manifest = load_direct_npz_motion_manifest(motion_file)
        motion_keys, motion_records = expand_physmodpo_direct_npz_motion_records(manifest)
        data_by_motion_key = dict(zip(motion_keys, motion_records, strict=True))

        filter_motion_keys = self.m_cfg.get("filter_motion_keys", None)
        if filter_motion_keys is not None:
            patterns = (
                [filter_motion_keys]
                if isinstance(filter_motion_keys, str)
                else list(filter_motion_keys)
            )
            if all(pattern in data_by_motion_key for pattern in patterns):
                selected_motion_keys = patterns
            else:
                try:
                    compiled_patterns = [re.compile(pattern) for pattern in patterns]
                except re.error as error:
                    raise ValueError("Invalid filter_motion_keys regex") from error
                selected_motion_keys = sorted(
                    motion_key
                    for motion_key in motion_keys
                    if any(
                        pattern.fullmatch(motion_key) for pattern in compiled_patterns
                    )
                )
            data_by_motion_key = {
                motion_key: data_by_motion_key[motion_key]
                for motion_key in selected_motion_keys
            }

        remove_motion_key_prefixes = self.m_cfg.get("remove_motion_keys", None)
        if remove_motion_key_prefixes is not None:
            data_by_motion_key = {
                motion_key: motion_record
                for motion_key, motion_record in data_by_motion_key.items()
                if not any(
                    motion_key.startswith(prefix)
                    for prefix in remove_motion_key_prefixes
                )
            }

        if not data_by_motion_key:
            raise ValueError(f"Direct NPZ manifest selected no motions: {motion_file}")
        self.mode = MotionlibMode.file
        self._motion_data_load = data_by_motion_key
        self._motion_data_keys = np.asarray(
            list(data_by_motion_key), dtype=object
        )  # (N,) object CPU
        self._motion_data_list = np.asarray(
            list(data_by_motion_key.values()), dtype=object
        )  # (N,) object CPU
        self._num_unique_motions = len(self._motion_data_list)

    def load_motions_for_training(self, max_num_seqs: int | None = None) -> bool:
        """Load one condition only for TrackingCommand's pre-evaluation initialization."""
        del max_num_seqs
        if self.all_motions_loaded:
            return False
        initial_motion_count = min(
            int(self.m_cfg.get("direct_npz_initial_motion_count", 128)),
            self._num_unique_motions,
        )
        self.all_motions_loaded = initial_motion_count == self._num_unique_motions
        self.load_motions(
            random_sample=False,
            num_motions_to_load=initial_motion_count,
        )
        return True

    @staticmethod
    def _load_selected_condition_samples(
        npz_path: str,
        sample_offsets: list[int],
        expected_num_samples: int,
        expected_num_frames: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with np.load(npz_path, allow_pickle=False) as npz_data:
            if tuple(npz_data.files) != PHYSMODPO_TRACKER_ARRAY_NAMES:
                raise ValueError(
                    f"Unexpected arrays in {npz_path}: {tuple(npz_data.files)}"
                )
            sample_axis = int(np.asarray(npz_data["sample_axis"]).reshape(()))
            if sample_axis != 0:
                raise ValueError(
                    f"Expected sample_axis=0 in {npz_path}, found {sample_axis}"
                )
            joint_pos_all = npz_data["joint_pos"]  # (S, T, 29) float32 CPU
            root_pos_w_all = npz_data["root_pos_w"]  # (S, T, 3) float32 CPU
            root_quat_w_all = npz_data["root_quat_w"]  # (S, T, 4) float32 CPU, wxyz

        expected_shapes = {
            "joint_pos": (expected_num_samples, expected_num_frames, 29),
            "root_pos_w": (expected_num_samples, expected_num_frames, 3),
            "root_quat_w": (expected_num_samples, expected_num_frames, 4),
        }
        arrays = {
            "joint_pos": joint_pos_all,
            "root_pos_w": root_pos_w_all,
            "root_quat_w": root_quat_w_all,
        }
        for array_name, array in arrays.items():
            if array.shape != expected_shapes[array_name]:
                raise ValueError(
                    f"Unexpected {array_name} shape in {npz_path}: {array.shape}, "
                    f"expected {expected_shapes[array_name]}"
                )
            if array.dtype != np.float32:
                raise TypeError(
                    f"Unexpected {array_name} dtype in {npz_path}: {array.dtype}"
                )
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite {array_name} values in {npz_path}")

        selected_sample_offsets = np.asarray(sample_offsets, dtype=np.int64)  # (K,) int64 CPU
        if (
            selected_sample_offsets.min() < 0
            or selected_sample_offsets.max() >= expected_num_samples
        ):
            raise ValueError(f"Invalid sample offsets for {npz_path}: {sample_offsets}")
        # Stock MotionLib clamps out-of-range distributed slots to the final motion
        # when the last shard does not fill every rank. Preserve those duplicates;
        # metric gathering and tracked-motion export discard the padded slots.
        joint_pos = joint_pos_all[selected_sample_offsets]  # (K, T, 29) float32 CPU
        root_pos_w = root_pos_w_all[selected_sample_offsets]  # (K, T, 3) float32 CPU
        root_quat_w = root_quat_w_all[selected_sample_offsets]  # (K, T, 4) float32 CPU
        quaternion_norm_error = np.abs(
            np.linalg.norm(root_quat_w, axis=-1) - 1.0
        )  # (K, T) float32 CPU
        if float(quaternion_norm_error.max()) > 1e-4:
            raise ValueError(
                f"root_quat_w is not normalized in {npz_path}: "
                f"max norm error={float(quaternion_norm_error.max())}"
            )
        return joint_pos, root_pos_w, root_quat_w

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
        """Resolve selected condition records in memory, then call stock SONIC loading."""
        records_by_npz_path: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        for motion_list_index, motion_record in enumerate(motion_data_list):
            npz_path = os.path.abspath(str(motion_record["source_npz"]))
            records_by_npz_path.setdefault(npz_path, []).append(
                (motion_list_index, motion_record)
            )

        resolved_motion_data: list[dict[str, Any] | None] = [None] * len(
            motion_data_list
        )
        for npz_path, indexed_motion_records in records_by_npz_path.items():
            sample_offsets = [
                int(motion_record["sample_offset"])
                for _, motion_record in indexed_motion_records
            ]
            expected_num_samples = max(sample_offsets) + 1
            manifest_num_samples = int(
                self.m_cfg.get("direct_npz_samples_per_condition", 128)
            )
            if expected_num_samples > manifest_num_samples:
                raise ValueError(
                    f"Sample offset exceeds {manifest_num_samples} for {npz_path}"
                )
            expected_num_frames_values = {
                int(motion_record["num_frames"])
                for _, motion_record in indexed_motion_records
            }
            fps_values = {
                float(motion_record["fps"])
                for _, motion_record in indexed_motion_records
            }
            if len(expected_num_frames_values) != 1 or len(fps_values) != 1:
                raise ValueError(f"Inconsistent condition metadata for {npz_path}")
            expected_num_frames = expected_num_frames_values.pop()
            fps = fps_values.pop()

            joint_pos, root_pos_w, root_quat_w = self._load_selected_condition_samples(
                npz_path,
                sample_offsets,
                manifest_num_samples,
                expected_num_frames,
            )
            grounding_offsets = _compute_initial_support_grounding_offsets(
                joint_pos,
                root_pos_w,
                root_quat_w,
                self.mesh_parsers,
            )  # (K,) float32 CPU, meters
            root_pos_w = root_pos_w.copy()  # (K, T, 3) float32 CPU, meters
            root_pos_w[:, :, 2] += grounding_offsets[:, None]

            for condition_sample_index, (motion_list_index, _) in enumerate(
                indexed_motion_records
            ):
                minimal_sonic_fk_inputs = (
                    _convert_physmodpo_sample_to_minimal_sonic_fk_inputs(
                        joint_pos[condition_sample_index],
                        root_pos_w[condition_sample_index],
                        root_quat_w[condition_sample_index],
                        fps,
                    )
                )
                resolved_motion_data[motion_list_index] = minimal_sonic_fk_inputs

        if any(motion_entry is None for motion_entry in resolved_motion_data):
            raise RuntimeError("Failed to resolve every selected direct-NPZ motion")
        resolved_motion_data_array = np.asarray(
            resolved_motion_data, dtype=object
        )  # (N,) object CPU
        return super().load_motion_with_skeleton(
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
