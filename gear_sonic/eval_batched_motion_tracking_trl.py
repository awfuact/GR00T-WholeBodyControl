#!/usr/bin/env python3
# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import sys


def _isolate_cuda_visible_device_for_eval() -> None:
    """Expose one physical GPU before Isaac/Kit imports."""

    if os.environ.get("SONIC_ISOLATE_VISIBLE_DEVICE", "1") in {"0", "false", "False"}:
        return

    original_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    original_cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if original_cuda_visible_devices:
        visible_devices = [
            device.strip() for device in original_cuda_visible_devices.split(",") if device.strip()
        ]
        if original_local_rank >= len(visible_devices):
            raise RuntimeError(
                f"LOCAL_RANK={original_local_rank} is outside CUDA_VISIBLE_DEVICES={original_cuda_visible_devices}"
            )
        selected_device = visible_devices[original_local_rank]
    else:
        selected_device = str(original_local_rank)

    os.environ["SONIC_ORIGINAL_LOCAL_RANK"] = str(original_local_rank)
    os.environ["SONIC_ORIGINAL_CUDA_VISIBLE_DEVICES"] = original_cuda_visible_devices or "<unset>"
    os.environ["CUDA_VISIBLE_DEVICES"] = selected_device
    is_distributed_env = (
        "RANK" in os.environ
        or int(os.environ.get("WORLD_SIZE", "1")) > 1
        or "LOCAL_RANK" in os.environ
    )
    if is_distributed_env:
        os.environ["LOCAL_RANK"] = "0"
    os.environ["SONIC_VISIBLE_DEVICE_ISOLATED"] = "1"
    local_rank_message = os.environ.get("LOCAL_RANK", "<unset>")
    print(
        "[SONIC] Isolated CUDA_VISIBLE_DEVICES for eval: "
        f"original_LOCAL_RANK={original_local_rank}, "
        f"original_CUDA_VISIBLE_DEVICES={original_cuda_visible_devices or '<unset>'}, "
        f"CUDA_VISIBLE_DEVICES={selected_device}, LOCAL_RANK={local_rank_message}",
        flush=True,
    )


_isolate_cuda_visible_device_for_eval()

try:
    import isaaclab  # noqa: F401
except ImportError:
    print(
        "\n"
        "ERROR: Isaac Lab is required for evaluation but not installed.\n"
        "\n"
        "Isaac Lab is not a pip dependency — it must be installed separately.\n"
        "Follow the official guide:\n"
        "  https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html\n"
        "\n"
        "After installing, activate the Isaac Lab conda/venv environment\n"
        "before running this script.\n"
    )
    sys.exit(1)

import copy  # noqa: I001
import filelock
import gc
import json
import shutil
import subprocess
import traceback
from typing import Any

sys.path.append(os.getcwd())
import logging
from pathlib import Path

import easydict
import hydra
from hydra import utils
from hydra.core import hydra_config
from loguru import logger
import omegaconf
import yaml

from gear_sonic import train_agent_trl
from gear_sonic.data_process.physmodpo_direct_npz_motion_manifest import (
    get_motion_keys_and_records_from_manifest,
    is_bedlam_sharded_normalized_x0_motion_manifest,
    is_direct_npz_motion_manifest,
)
from gear_sonic.trl.utils import common as trl_utils_common
from gear_sonic.trl.utils import scheduler
from gear_sonic.utils import common as rl_utils_common
from gear_sonic.utils import config_utils, obs_utils

config_utils.register_rl_resolvers()


def _atomic_json_dump(value: Any, output_path: str) -> None:
    temporary_output_path = output_path + ".tmp"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(temporary_output_path, "w", encoding="utf-8") as output_file:
        json.dump(value, output_file, indent=2, ensure_ascii=False)
    os.replace(temporary_output_path, output_path)


def _load_motion_tracking_jobs(config: omegaconf.OmegaConf) -> list[dict[str, Any]]:
    """Load either one legacy manifest job or an ordered multi-job sequence."""
    job_list_path = config.get("motion_dataset_job_list", None)
    if job_list_path is None:
        manifest_path = config.get("motion_dataset_manifest", None)
        if manifest_path is None:
            raise ValueError(
                "eval_batched_motion_tracking_trl.py requires either "
                "++motion_dataset_manifest=<manifest.json> or "
                "++motion_dataset_job_list=<jobs.json>"
            )
        eval_output_directory = os.path.abspath(
            str(config.get("eval_output_dir", "eval_metrics"))
        )
        jobs = [
            {
                "motion_dataset_manifest": os.path.abspath(str(manifest_path)),
                "eval_output_dir": eval_output_directory,
                "tracked_motion_output_dir": os.path.abspath(
                    str(
                        config.get(
                            "tracked_motion_output_dir",
                            os.path.join(eval_output_directory, "tracked_motion_30fps"),
                        )
                    )
                ),
            }
        ]
    else:
        job_list_path = os.path.abspath(str(job_list_path))
        with open(job_list_path, encoding="utf-8") as job_list_file:
            job_list = json.load(job_list_file)
        if int(job_list.get("format_version", -1)) != 1:
            raise ValueError(f"Unsupported motion tracking job-list format: {job_list_path}")
        jobs = list(job_list["jobs"])

    normalized_jobs: list[dict[str, Any]] = []
    for job_index, job in enumerate(jobs):
        missing_keys = sorted(
            {
                "motion_dataset_manifest",
                "eval_output_dir",
                "tracked_motion_output_dir",
            }
            - set(job)
        )
        if missing_keys:
            raise KeyError(f"Motion tracking job {job_index} is missing keys: {missing_keys}")
        normalized_job = dict(job)
        for path_key in (
            "motion_dataset_manifest",
            "eval_output_dir",
            "tracked_motion_output_dir",
        ):
            normalized_job[path_key] = os.path.abspath(str(normalized_job[path_key]))
        normalized_jobs.append(normalized_job)
    return normalized_jobs


def _prepared_manifest_matches_job(job: dict[str, Any]) -> bool:
    manifest_path = job["motion_dataset_manifest"]
    if not os.path.isfile(manifest_path):
        return False
    with open(manifest_path, encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    preparation_arguments = job.get("preparation", None)
    if preparation_arguments is not None:
        expected_dataset_root = os.path.abspath(str(preparation_arguments["dataset_root"]))
        expected_output_root = os.path.abspath(str(preparation_arguments["output_root"]))
        if os.path.abspath(str(manifest["dataset_root"])) != expected_dataset_root:
            return False
        if os.path.abspath(os.path.dirname(manifest_path)) != expected_output_root:
            return False
        if manifest["dataset_layout"] != preparation_arguments["dataset_layout"]:
            return False
    motion_records = manifest.get("motions", [])
    if len(motion_records) != int(manifest.get("motion_count", -1)):
        return False
    return all(os.path.isfile(record["motion_pkl"]) for record in motion_records)


def _prepare_motion_tracking_job(job: dict[str, Any]) -> None:
    """Prepare one chunk once while all distributed ranks share a file lock."""
    preparation_arguments = job.get("preparation", None)
    if preparation_arguments is None:
        if not os.path.isfile(job["motion_dataset_manifest"]):
            raise FileNotFoundError(job["motion_dataset_manifest"])
        return

    manifest_directory = os.path.dirname(job["motion_dataset_manifest"])
    preparation_marker_path = os.path.join(
        manifest_directory, "motion_preparation_complete.json"
    )
    preparation_lock_path = os.path.join(manifest_directory, ".motion_preparation.lock")
    os.makedirs(manifest_directory, exist_ok=True)
    with filelock.FileLock(preparation_lock_path):
        marker_matches = False
        if os.path.isfile(preparation_marker_path):
            with open(preparation_marker_path, encoding="utf-8") as marker_file:
                marker = json.load(marker_file)
            marker_matches = marker.get("preparation") == preparation_arguments
        if marker_matches and os.path.isfile(job["motion_dataset_manifest"]):
            return
        if not _prepared_manifest_matches_job(job):
            from gear_sonic.data_process.prepare_batched_g1_motion_lib import (
                prepare_motion_lib,
            )

            generated_manifest_path = prepare_motion_lib(**preparation_arguments)
            if os.path.abspath(generated_manifest_path) != job["motion_dataset_manifest"]:
                raise ValueError(
                    f"Preparation generated {generated_manifest_path}, expected "
                    f"{job['motion_dataset_manifest']}"
                )
        _atomic_json_dump(
            {
                "format_version": 1,
                "preparation": preparation_arguments,
                "motion_dataset_manifest": job["motion_dataset_manifest"],
            },
            preparation_marker_path,
        )


def _load_and_validate_motion_manifest(
    manifest_path: str,
    *,
    validate_motion_files: bool,
) -> dict[str, Any]:
    manifest_path = os.path.abspath(manifest_path)
    with open(manifest_path, encoding="utf-8") as file:
        manifest = json.load(file)

    model_count = int(manifest["model_count"])
    condition_count = int(manifest["condition_count"])
    samples_per_condition = int(manifest["samples_per_condition"])
    if model_count <= 0 or condition_count <= 0 or samples_per_condition <= 0:
        raise ValueError(
            "Manifest grid dimensions must be positive: "
            f"models={model_count}, conditions={condition_count}, "
            f"samples_per_condition={samples_per_condition}"
        )
    if len(manifest["model_names"]) != model_count:
        raise ValueError("Manifest model_names length does not match model_count")
    if len(manifest["condition_names"]) != condition_count:
        raise ValueError("Manifest condition_names length does not match condition_count")
    expected_motion_count = model_count * condition_count * samples_per_condition

    motion_keys, motion_records = get_motion_keys_and_records_from_manifest(manifest)
    if motion_keys != sorted(motion_keys):
        raise ValueError("Manifest motion_keys must be sorted for deterministic evaluation")
    if len(motion_keys) != expected_motion_count or len(set(motion_keys)) != len(motion_keys):
        raise ValueError(
            f"Expected {expected_motion_count} unique motion keys, found {len(motion_keys)}"
        )

    coordinate_validation = manifest.get("coordinate_validation", None)
    maximum_fk_error_m = None
    if coordinate_validation is not None:
        validation_tolerance_m = float(coordinate_validation["validation_tolerance_m"])
        maximum_fk_error_m = float(
            coordinate_validation["max_initial_frame_fk_body_position_error_m"]
        )
        if maximum_fk_error_m > validation_tolerance_m:
            raise ValueError(
                f"Coordinate validation error {maximum_fk_error_m} m exceeds "
                f"tolerance {validation_tolerance_m} m"
            )

    is_direct_npz_manifest = is_direct_npz_motion_manifest(manifest)
    if is_direct_npz_manifest:
        conditions = list(manifest["conditions"])
        expected_condition_record_count = model_count * condition_count
        if len(conditions) != expected_condition_record_count:
            raise ValueError(
                f"Expected {expected_condition_record_count} direct-source conditions, "
                f"found {len(conditions)}"
            )
        if validate_motion_files:
            source_path_key = (
                "source_pt"
                if is_bedlam_sharded_normalized_x0_motion_manifest(manifest)
                else "npz_path"
            )
            missing_source_paths = sorted(
                {
                    condition[source_path_key]
                    for condition in conditions
                    if not os.path.isfile(condition[source_path_key])
                }
            )
            if missing_source_paths:
                raise FileNotFoundError(
                    "Direct-source manifest has missing files: "
                    f"{missing_source_paths[:10]}"
                )
            if is_bedlam_sharded_normalized_x0_motion_manifest(manifest):
                pred_stats_path = os.path.abspath(str(manifest["pred_stats_path"]))
                if not os.path.isfile(pred_stats_path):
                    raise FileNotFoundError(pred_stats_path)
    elif validate_motion_files:
        motion_lib_directory = os.path.abspath(str(manifest["motion_lib_dir"]))
        actual_motion_keys: list[str] = []
        for _, directory_names, file_names in os.walk(motion_lib_directory):
            directory_names.sort()
            file_names.sort()
            actual_motion_keys.extend(
                os.path.splitext(file_name)[0]
                for file_name in file_names
                if file_name.endswith(".pkl") and file_name != "metadata.pkl"
            )
        actual_motion_keys.sort()
        if actual_motion_keys != motion_keys:
            missing_keys = sorted(set(motion_keys) - set(actual_motion_keys))
            unexpected_keys = sorted(set(actual_motion_keys) - set(motion_keys))
            raise ValueError(
                "Prepared motion-lib files do not match the manifest: "
                f"missing={missing_keys[:10]}, unexpected={unexpected_keys[:10]}"
            )
    if len(motion_records) != expected_motion_count:
        raise ValueError(
            f"Expected {expected_motion_count} motion records, found {len(motion_records)}"
        )
    return manifest


def _motion_library_source_path(
    manifest: dict[str, Any],
    manifest_path: str,
) -> str:
    if is_direct_npz_motion_manifest(manifest):
        return os.path.abspath(manifest_path)
    return os.path.abspath(str(manifest["motion_lib_dir"]))


def _configure_batched_motion_tracking_eval(
    config: omegaconf.OmegaConf,
    job: dict[str, Any],
) -> dict[str, Any]:
    """Configure simulator creation from the first prepared dataset job."""
    manifest_path = job["motion_dataset_manifest"]
    manifest = _load_and_validate_motion_manifest(
        manifest_path,
        validate_motion_files=True,
    )
    motion_keys, _ = get_motion_keys_and_records_from_manifest(manifest)
    motion_library_source_path = _motion_library_source_path(manifest, manifest_path)
    eval_output_directory = job["eval_output_dir"]
    tracked_motion_output_directory = job["tracked_motion_output_dir"]
    coordinate_validation = manifest.get("coordinate_validation", None)
    maximum_fk_error_m = (
        None
        if coordinate_validation is None
        else float(coordinate_validation["max_initial_frame_fk_body_position_error_m"])
    )

    with omegaconf.open_dict(config):
        config.motion_dataset_manifest = manifest_path
        config.eval_output_dir = eval_output_directory
        config.tracked_motion_output_dir = tracked_motion_output_directory
        config.use_bedlam_sharded_normalized_x0_motion_lib = (
            is_bedlam_sharded_normalized_x0_motion_manifest(manifest)
        )
        config.use_direct_npz_motion_lib = (
            is_direct_npz_motion_manifest(manifest)
            and not config.use_bedlam_sharded_normalized_x0_motion_lib
        )
        motion_lib_config = config.manager_env.commands.motion.motion_lib_cfg
        motion_lib_config.motion_file = motion_library_source_path
        motion_lib_config.smpl_motion_file = "zeros"
        motion_lib_config.num_load_jobs = 1
        motion_lib_config.filter_motion_keys = motion_keys
        motion_lib_config.direct_npz_samples_per_condition = int(
            manifest["samples_per_condition"]
        )
        motion_lib_config.direct_npz_initial_motion_count = int(
            manifest["samples_per_condition"]
        )
        if motion_lib_config.get("adaptive_sampling", None) is not None:
            motion_lib_config.adaptive_sampling.enable = False

        batched_motion_eval_callback = config.callbacks.im_eval
        batched_motion_eval_callback._target_ = (
            "gear_sonic.trl.callbacks.batched_motion_tracking_export_callback."
            "BatchedMotionTrackingExportCallback"
        )
        batched_motion_eval_callback.motion_dataset_manifest_path = manifest_path
        batched_motion_eval_callback.tracked_motion_output_dir = tracked_motion_output_directory
        batched_motion_eval_callback.tracked_motion_target_fps = 30.0
        # Frequency one makes the unchanged base callback call os._exit(0).
        batched_motion_eval_callback.eval_frequency = 2

        full_rollout_tracking = bool(
            config.callbacks.im_eval.get("full_rollout_tracking", False)
        )
        if full_rollout_tracking:
            termination_config = config.manager_env.terminations
            for termination_name in list(termination_config.keys()):
                if termination_name not in {"_target_", "time_out"}:
                    termination_config.pop(termination_name)

    logger.info(
        "Configured batched motion evaluation: "
        f"motions={len(motion_keys)}, models={manifest['model_names']}, "
        f"conditions={len(manifest['condition_names'])}, "
        f"max_coordinate_validation_error={maximum_fk_error_m}, "
        f"full_rollout_tracking={full_rollout_tracking}, "
        "full_rollout_tracking_failure_condition="
        f"{batched_motion_eval_callback.full_rollout_tracking_failure_condition}, "
        f"tracked_motion_output_dir={tracked_motion_output_directory}"
    )
    return manifest


def _replace_environment_motion_library(
    env: Any,
    manifest: dict[str, Any],
    manifest_path: str,
) -> None:
    """Replace only MotionLib data while preserving the live Isaac scene and robots."""
    previous_motion_library = env._motion_lib
    motion_library_config = copy.deepcopy(previous_motion_library.m_cfg)
    motion_keys, _ = get_motion_keys_and_records_from_manifest(manifest)
    motion_library_config.motion_file = _motion_library_source_path(
        manifest, manifest_path
    )
    motion_library_config.smpl_motion_file = "zeros"
    motion_library_config.filter_motion_keys = motion_keys
    motion_library_config.num_load_jobs = 1
    motion_library_config.direct_npz_samples_per_condition = int(
        manifest["samples_per_condition"]
    )
    motion_library_config.direct_npz_initial_motion_count = int(
        manifest["samples_per_condition"]
    )
    if motion_library_config.get("adaptive_sampling", None) is not None:
        motion_library_config.adaptive_sampling.enable = False

    replacement_motion_library = type(previous_motion_library)(
        motion_library_config,
        env.num_envs,
        env.device,
    )
    env.motion_command.motion_lib = replacement_motion_library
    env.motion_command.use_adaptive_sampling = replacement_motion_library.use_adaptive_sampling
    env._motion_lib = replacement_motion_library
    del previous_motion_library
    gc.collect()
    if str(env.device).startswith("cuda"):
        import torch

        torch.cuda.empty_cache()


def _instantiate_batched_motion_callback_for_job(
    config: omegaconf.OmegaConf,
    job: dict[str, Any],
) -> Any:
    callback_config = copy.deepcopy(config.callbacks.im_eval)
    with omegaconf.open_dict(callback_config):
        callback_config.eval_only = True
        callback_config.eval_frequency = 2
        callback_config.output_dir = job["eval_output_dir"]
        callback_config.log_keys = config.get("log_keys", None)
        callback_config.motion_dataset_manifest_path = job["motion_dataset_manifest"]
        callback_config.tracked_motion_output_dir = job["tracked_motion_output_dir"]
    return utils.instantiate(callback_config)


def _write_motion_tracking_job_completion_marker(
    job: dict[str, Any],
    manifest: dict[str, Any],
    checkpoint_path: str,
    full_rollout_tracking_failure_condition: str,
) -> None:
    metrics_path = os.path.join(job["eval_output_dir"], "metrics_eval.json")
    if not os.path.isfile(metrics_path):
        raise FileNotFoundError(f"Completed evaluation did not write {metrics_path}")
    completion_marker_path = os.path.abspath(
        os.path.join(
            os.path.dirname(job["eval_output_dir"]),
            "motion_tracking_complete.json",
        )
    )
    _atomic_json_dump(
        {
            "format_version": 1,
            "checkpoint": os.path.abspath(checkpoint_path),
            "full_rollout_tracking_failure_condition": (
                full_rollout_tracking_failure_condition
            ),
            "motion_dataset_manifest": job["motion_dataset_manifest"],
            "motion_count": int(manifest["motion_count"]),
            "condition_count": int(manifest["model_count"])
            * int(manifest["condition_count"]),
            "metrics_path": metrics_path,
            "tracked_motion_output_dir": job["tracked_motion_output_dir"],
        },
        completion_marker_path,
    )


@hydra.main(config_path="config", config_name="base_eval")
def main(override_config: omegaconf.OmegaConf):

    hydra_log_path = os.path.join(hydra_config.HydraConfig.get().runtime.output_dir, "eval.log")
    logger.remove()
    logger.add(hydra_log_path, level="DEBUG")

    # Get log level from LOGURU_LEVEL environment variable or use INFO as default
    console_log_level = os.environ.get("LOGURU_LEVEL", "INFO").upper()
    logger.add(sys.stdout, level=console_log_level, colorize=True)

    from gear_sonic.utils import logging as utils_logging

    logging.basicConfig(level=logging.DEBUG)
    logging.getLogger().addHandler(utils_logging.HydraLoggerBridge())

    os.chdir(hydra.utils.get_original_cwd())

    if override_config.checkpoint is not None:
        has_config = True
        checkpoint = Path(override_config.checkpoint)
        config_path = checkpoint.parent / "config.yaml"
        if not config_path.exists():
            config_path = checkpoint.parent.parent / "config.yaml"
            if not config_path.exists():
                has_config = False
                logger.error(f"Could not find config path: {config_path}")

        if has_config:
            logger.info(f"Loading training config file from {config_path}")
            with open(config_path) as file:
                raw = file.read()
            # Backward compatibility: rewrite internal repo module paths to release repo paths
            raw = raw.replace("groot.rl.trl.", "gear_sonic.trl.")
            raw = raw.replace("groot.rl.envs.", "gear_sonic.envs.")
            raw = raw.replace("groot.rl.utils.", "gear_sonic.utils.")
            raw = raw.replace("groot.rl.agents.modules.modules.", "gear_sonic.trl.modules.base_module.")
            raw = raw.replace("groot.rl.agents.", "gear_sonic.trl.")
            raw = raw.replace("groot/rl/data/", "gear_sonic/data/")
            raw = raw.replace("assets/bm/unitree_description/", "assets/robot_description/")
            raw = raw.replace("1215_bones_seed_filtered", "bones_seed_smpl")
            import io
            train_config = omegaconf.OmegaConf.load(io.StringIO(raw))

            if train_config.eval_overrides is not None:
                train_config = omegaconf.OmegaConf.merge(train_config, train_config.eval_overrides)

            config = omegaconf.OmegaConf.merge(train_config, override_config)
        else:
            config = override_config

        config.experiment_dir = checkpoint.parent
    elif override_config.eval_overrides is not None:
        config = override_config.copy()
        eval_overrides = omegaconf.OmegaConf.to_container(config.eval_overrides, resolve=True)
        for arg in sys.argv[1:]:
            if not arg.startswith("+"):
                key = arg.split("=")[0]
                if key in eval_overrides:
                    del eval_overrides[key]
        config.eval_overrides = omegaconf.OmegaConf.create(eval_overrides)
        config = omegaconf.OmegaConf.merge(config, eval_overrides)
    else:
        config = override_config

    motion_tracking_jobs = _load_motion_tracking_jobs(config)
    if not motion_tracking_jobs:
        logger.info("All motion tracking jobs are already complete; simulator setup is skipped")
        return
    _prepare_motion_tracking_job(motion_tracking_jobs[0])
    first_motion_tracking_manifest = _configure_batched_motion_tracking_eval(
        config,
        motion_tracking_jobs[0],
    )

    meta_path = Path(config.experiment_dir) / "meta.yaml"
    if meta_path.exists():
        meta = yaml.safe_load(open(meta_path))  # noqa: SIM115
        if config.get("wandb", None) is not None and meta.get("wandb_run"):
            config.wandb.wandb_id = meta["wandb_run"]
            print(f"resume wandb from run: {config.wandb.wandb_id}")  # noqa: T201

    with omegaconf.open_dict(config):
        for event in config.manager_env.config.get("train_only_events", []):
            if event in config.manager_env.events:
                config.manager_env.events.pop(event)
            remove_schedule_keys = []
            for key in config.trainer.get("schedule_dict", {}):
                if event in key:
                    remove_schedule_keys.append(key)
            for key in remove_schedule_keys:
                config.trainer.schedule_dict.pop(key)

        for termination in config.manager_env.config.get("train_only_terminations", []):
            if termination in config.manager_env.terminations:
                config.manager_env.terminations.pop(termination)

    use_encoder = config.get("use_encoder", None)
    if use_encoder is not None:
        encoder_sample_probs = config.manager_env.commands.motion.encoder_sample_probs
        if encoder_sample_probs is not None:
            for encoder in encoder_sample_probs:
                if encoder != use_encoder:
                    encoder_sample_probs[encoder] = 0.0
            print(f"Using encoder: {use_encoder}")  # noqa: T201
            print(f"Encoder sample probs: {encoder_sample_probs}")  # noqa: T201

    simulator_type = "IsaacSim"
    env_config = config.manager_env

    import datetime as dt

    import accelerate
    import torch  # noqa: E402, RUF100

    kwargs = accelerate.InitProcessGroupKwargs(timeout=dt.timedelta(seconds=6000))
    accelerator = accelerate.Accelerator(kwargs_handlers=[kwargs])

    visible_device_isolated = os.environ.get("SONIC_VISIBLE_DEVICE_ISOLATED") == "1"
    device = str(accelerator.device)
    if visible_device_isolated and device.startswith("cuda"):
        device = "cuda:0"
    if device == "cuda":
        device = "cuda:0"
    if accelerator.device.type == "cuda":
        try:
            torch.cuda.set_device(0 if visible_device_isolated else accelerator.local_process_index)
        except Exception:  # noqa: S110, BLE001
            pass

    config.multi_gpu = accelerator.num_processes > 1
    if config.multi_gpu:
        config.global_rank = accelerator.process_index
        config.seed += accelerator.process_index
        config.algo.config.global_rank = accelerator.process_index
        config.algo.config.world_size = accelerator.num_processes
    rl_utils_common.seeding(config.seed)

    def _pick_display_gpu_index(default_idx: int = 0) -> int:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,display_active,name", "--format=csv,noheader"],
                text=True,
            )
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    idx, active = int(parts[0]), parts[1].lower()
                    if active.startswith("enabled") or active.startswith("on"):
                        return idx
        except Exception:  # noqa: S110, BLE001
            pass
        return default_idx

    render_gpu_idx = _pick_display_gpu_index(default_idx=0)

    if simulator_type == "IsaacSim":
        try:
            with open("./rl/simulator/isaacsim/.isaacsim_version", encoding="utf-8") as f:
                DEFAULT_ISAACSIM_VERSION = f.read().strip()
        except FileNotFoundError:
            DEFAULT_ISAACSIM_VERSION = "4.5"

        if DEFAULT_ISAACSIM_VERSION == "4.5":
            from isaaclab.app import AppLauncher
        elif DEFAULT_ISAACSIM_VERSION == "4.2":
            logger.warning("Using IsaacSim 4.2, replacing isaaclab with omni.isaac.lab")
            from omni.isaac.lab.app import AppLauncher  # 4.2
        import argparse

        parser = argparse.ArgumentParser(description="Evaluate an RL agent with TRL.")
        AppLauncher.add_app_launcher_args(parser)

        args_cli, hydra_args = parser.parse_known_args()
        sys.argv = [sys.argv[0]] + hydra_args  # noqa: RUF005
        args_cli.num_envs = config.num_envs
        args_cli.seed = config.seed
        args_cli.env_spacing = env_config.config.env_spacing
        args_cli.output_dir = config.output_dir
        args_cli.enable_cameras = env_config.config.get(
            "render_results", False
        ) or env_config.config.get("enable_cameras", False)

        args_cli.headless = config.headless
        args_cli.multi_gpu = config.multi_gpu and not visible_device_isolated
        args_cli.distributed = config.multi_gpu and not visible_device_isolated
        args_cli.device = device

        original_local_rank = os.environ.get(
            "SONIC_ORIGINAL_LOCAL_RANK", os.environ.get("LOCAL_RANK", "0")
        )
        original_global_rank = os.environ.get("RANK", "0")
        base_kit_args = (
            "--/log/level=error --/log/fileLogLevel=error --/log/outputStreamLevel=error "
            f"--portable-root /tmp/isaaclab_sonic_eval_rank_{original_global_rank}_{original_local_rank}"
        )
        if args_cli.headless:
            args_cli.kit_args = base_kit_args
        else:
            args_cli.kit_args = base_kit_args + f" --/renderer/activeGpu={render_gpu_idx}"

        _lock_path = "/tmp/isaaclab_app_launcher.lock"  # noqa: S108
        app_launcher_lock = filelock.FileLock(_lock_path)
        app_launcher_lock.acquire(timeout=600, poll_interval=1.0)
        try:
            app_launcher = AppLauncher(args_cli)
        except Exception:
            app_launcher_lock.release()
            raise
        simulation_app = app_launcher.app  # noqa: F841

    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False

    unresolved_conf = omegaconf.OmegaConf.to_container(config, resolve=False)  # noqa: F841
    os.chdir(hydra.utils.get_original_cwd())

    ckpt_num = config.checkpoint.split("/")[-1].split("_")[-1].split(".")[0]

    if env_config.config.get("save_rendering_dir", None) is None:
        env_config.config.save_rendering_dir = str(
            checkpoint.parent / "renderings" / f"ckpt_{ckpt_num}"
        )

    metrics_file = config.get("metrics_file", None)
    if metrics_file is not None:
        metrics_file = Path(metrics_file)
        assert metrics_file.exists(), f"Metrics file {metrics_file} does not exist"
        if metrics_file.exists():
            metrics = json.load(open(metrics_file))  # noqa: SIM115
            all_dict = metrics["eval/all_metrics_dict"]

            # Check if this is grab evaluation (has success_lift)
            has_obj_metrics = "obj_pos_error" in all_dict
            if "success_lift" in all_dict:
                # Grab evaluation: prioritize failed grasps (not lifted) and terminated trajectories
                motion_keys = all_dict["motion_keys"]
                terminated = all_dict["terminated"]
                success_lift = all_dict["success_lift"]
                progress = all_dict.get("progress", [1.0] * len(motion_keys))
                obj_pos_errors = all_dict.get("obj_pos_error", [0.0] * len(motion_keys))

                pairs = []
                for i in range(len(motion_keys)):
                    term = bool(terminated[i]) if i < len(terminated) else False
                    lifted = bool(success_lift[i]) if i < len(success_lift) else False
                    prog = progress[i] if i < len(progress) else 1.0
                    obj_err = obj_pos_errors[i] if i < len(obj_pos_errors) else 0.0
                    priority = 0 if not lifted else (1 if term else 2)
                    pairs.append((motion_keys[i], term, lifted, prog, obj_err, priority))

                pairs_sorted = sorted(pairs, key=lambda x: (x[5], x[3]))
                if len(pairs_sorted) > config.num_envs:
                    pairs_sorted = pairs_sorted[: config.num_envs]

                render_info = []
                for pair in pairs_sorted:
                    motion_key, term, lifted, prog, obj_err, _ = pair
                    status = "FAILED" if not lifted else ("TERMINATED" if term else "SUCCESS")
                    info = [
                        f"{motion_key}",
                        f"lifted: {lifted}",
                        f"progress: {prog:.3f}",
                        f"status: {status}",
                    ]
                    if has_obj_metrics:
                        info.append(f"obj_pos_err: {obj_err:.4f}m")
                    render_info.append(tuple(info))

                filter_keys = [pair[0] for pair in pairs_sorted]

                with omegaconf.open_dict(env_config.config):
                    env_config.config.render_info = render_info
                    env_config.config.max_render_envs = len(render_info)
                with omegaconf.open_dict(env_config.commands.motion):
                    env_config.commands.motion.filter_motion_keys = filter_keys
                    if "motion_lib_cfg" in env_config.commands.motion:
                        env_config.commands.motion.motion_lib_cfg.filter_motion_keys = filter_keys
            else:
                # Imitation evaluation: use MPJPE-based sorting
                obj_pos_errors = all_dict.get("obj_pos_error", None)
                success_pair = [
                    (
                        all_dict["motion_keys"][i],
                        all_dict["mpjpe_l"][i],
                        all_dict["mpjpe_g"][i],
                        True,
                        obj_pos_errors[i] if obj_pos_errors is not None else 0.0,
                    )
                    for i in range(len(all_dict["motion_keys"]))
                    if not all_dict["terminated"][i]
                ]
                render_sort_by = config.get("render_sort_by", "mpjpe_l")
                sort_idx = 4 if render_sort_by == "obj_pos_error" else 1
                success_pair_sorted = sorted(success_pair, key=lambda x: x[sort_idx], reverse=True)
                failed_pair = [
                    (
                        all_dict["motion_keys"][i],
                        all_dict["mpjpe_l"][i],
                        all_dict["mpjpe_g"][i],
                        False,
                        obj_pos_errors[i] if obj_pos_errors is not None else 0.0,
                    )
                    for i in range(len(all_dict["motion_keys"]))
                    if all_dict["terminated"][i]
                ]
                failed_pair_sorted = sorted(failed_pair, key=lambda x: x[sort_idx], reverse=True)
                all_pair = failed_pair_sorted + success_pair_sorted
                if len(all_pair) > config.num_envs:
                    all_pair = all_pair[: config.num_envs]
                render_info = []
                for pair in all_pair:
                    info = [
                        f"{pair[0]}",
                        f"mpjpe_l: {pair[1]:.2f}",
                        f"mpjpe_g: {pair[2]:.2f}",
                        f"success: {pair[3]}",
                    ]
                    if has_obj_metrics:
                        info.append(f"obj_pos_err: {pair[4]:.4f}m")
                    render_info.append(tuple(info))
                with omegaconf.open_dict(env_config.config):
                    env_config.config.render_info = render_info
                    env_config.config.max_render_envs = len(all_pair)
                filter_keys = [pair[0] for pair in all_pair]
                with omegaconf.open_dict(env_config.commands.motion):
                    env_config.commands.motion.filter_motion_keys = filter_keys
                    if "motion_lib_cfg" in env_config.commands.motion:
                        env_config.commands.motion.motion_lib_cfg.filter_motion_keys = filter_keys

    if config.get("use_bedlam_sharded_normalized_x0_motion_lib", False):
        from gear_sonic.envs.manager_env.mdp import commands as manager_env_commands
        from gear_sonic.utils.motion_lib.bedlam_sharded_normalized_x0_motion_lib_robot import (
            BedlamShardedNormalizedX0MotionLibRobot,
        )

        manager_env_commands.motion_lib_robot.MotionLibRobot = (
            BedlamShardedNormalizedX0MotionLibRobot
        )
    elif config.get("use_direct_npz_motion_lib", False):
        from gear_sonic.envs.manager_env.mdp import commands as manager_env_commands
        from gear_sonic.utils.motion_lib.physmodpo_direct_npz_motion_lib_robot import (
            PhysMoDPODirectNpzMotionLibRobot,
        )

        manager_env_commands.motion_lib_robot.MotionLibRobot = (
            PhysMoDPODirectNpzMotionLibRobot
        )

    try:
        env = train_agent_trl.create_manager_env(config, device, args_cli)
    finally:
        if simulator_type == "IsaacSim":
            app_launcher_lock.release()

    module_dim_dict = getattr(config.algo.config, "module_dim", {})
    policy_backbone_kwargs = {}
    critic_backbone_kwargs = {}
    env.config["obs"]["obs_dims"]["actor_obs"] = env.env.observation_space["policy"].shape[-1]
    env.config["obs"]["obs_dims"]["critic_obs"] = env.env.observation_space["critic"].shape[-1]
    env.config["robot"]["algo_obs_dim_dict"]["actor_obs"] = env.env.observation_space[
        "policy"
    ].shape[-1]
    env.config["robot"]["algo_obs_dim_dict"]["critic_obs"] = env.env.observation_space[
        "critic"
    ].shape[-1]
    example_obs = env.reset(flatten_dict_obs=False)
    for key in env.env.observation_space:
        if key not in ["policy", "critic"]:
            group_obs_dims, group_obs_names, group_obs_total_dim = (
                obs_utils.get_group_term_obs_shape(example_obs, key)
            )
            env.config["obs"]["group_obs_dims"][key] = group_obs_dims
            env.config["obs"]["group_obs_names"][key] = group_obs_names
            env.config["obs"]["obs_dims"][key] = group_obs_total_dim
            env.config["robot"]["algo_obs_dim_dict"][key] = group_obs_total_dim

    meta_action_dim = env.config.get("meta_action_dim", None)
    if meta_action_dim is not None and meta_action_dim > 0:
        env.config["robot"]["actions_dim"] = meta_action_dim
    else:
        env.config["robot"]["actions_dim"] = env.env.action_space.shape[-1]

    policy = trl_utils_common.custom_instantiate(
        config.algo.config.actor,
        env_config=env.config,
        algo_config=config.algo.config,
        module_dim_dict=module_dim_dict,
        backbone_kwargs=policy_backbone_kwargs,
        _resolve=False,
    ).to(device)

    if not getattr(config.algo.config, "distill_only", False):
        value_model = trl_utils_common.custom_instantiate(
            config.algo.config.critic,
            env_config=env.config,
            algo_config=config.algo.config,
            module_dim_dict=module_dim_dict,
            backbone_kwargs=critic_backbone_kwargs,
            _resolve=False,
        ).to(device)

    accelerator.wait_for_everyone()

    args = easydict.EasyDict()
    args.is_main_process = accelerator.is_main_process
    args.global_rank = accelerator.process_index
    args.world_size = accelerator.num_processes
    state = easydict.EasyDict()

    from gear_sonic.trl.trainer import ppo_trainer

    model = ppo_trainer.PolicyAndValueWrapper(policy, value_model)

    checkpoint_path = str(config.checkpoint)
    logger.info(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=accelerator.device, weights_only=False)

    # Load policy state dict with backward compatibility for std/log_std
    if "actor_model_state_dict" in checkpoint:
        state_dict = checkpoint["actor_model_state_dict"]
    elif "policy_state_dict" in checkpoint:
        state_dict = checkpoint["policy_state_dict"]
    else:
        state_dict = None

    if state_dict is not None:
        model_uses_std = "std" in model.policy.state_dict()
        checkpoint_has_std = "std" in state_dict
        checkpoint_has_log_std = "log_std" in state_dict

        logger.info(f"Model parameterization: {'std' if model_uses_std else 'log_std'}")
        logger.info(
            f"Checkpoint parameterization: {'std' if checkpoint_has_std else 'log_std' if checkpoint_has_log_std else 'unknown'}"  # noqa: E501
        )

        if model_uses_std and checkpoint_has_log_std and not checkpoint_has_std:
            logger.info("Transforming 'log_std' -> 'std' (applying exp) for backward compatibility")
            state_dict["std"] = torch.exp(state_dict.pop("log_std"))
        elif not model_uses_std and checkpoint_has_std and not checkpoint_has_log_std:
            logger.info("Transforming 'std' -> 'log_std' (applying log) for backward compatibility")
            state_dict["log_std"] = torch.log(state_dict.pop("std"))

        model.policy.load_state_dict(state_dict)
        logger.info("Successfully loaded policy state dict")

    state.global_step = checkpoint["state"].global_step

    schedule_wrapper = easydict.EasyDict(env=env, model=model)
    if "schedule_dict" in config.trainer:
        scheduled_params_dict = scheduler.update_scheduled_params(  # noqa: F841
            schedule_wrapper, config.trainer.schedule_dict, state.global_step
        )
    env.reinit_dr()

    global_step = checkpoint["state"].global_step
    exported_policy_path = os.path.join(config.experiment_dir, "exported")
    os.makedirs(exported_policy_path, exist_ok=True)
    exported_onnx_name = f"model_step_{global_step:06d}.onnx"
    new_cp_path = f"{os.path.dirname(config.checkpoint)}/model_step_{global_step:06d}.pt"
    if not os.path.exists(new_cp_path):
        shutil.copy(checkpoint_path, new_cp_path)

    if config.get("export_onnx_only", False):

        def get_example_obs():
            obs_dict = env.reset_all()
            for k in obs_dict:
                obs_dict[k] = obs_dict[k].cpu()
            return obs_dict

        assert config.num_envs == 1, "num_envs must be 1 for exporting onnx"
        from gear_sonic.utils import inference_helpers

        example_obs_dict = get_example_obs()

        # Check if actor has universal-token encoder structure
        has_actor_module = hasattr(model.policy, "actor_module")
        has_encoders = has_actor_module and hasattr(
            model.policy.actor_module, "encoders_to_iterate"
        )

        if "tokenizer" in example_obs_dict and has_encoders:

            inference_helpers.export_universal_token_module_as_onnx(
                model.policy.actor_module,
                encoder_name="smpl",
                decoder_name="g1_dyn",
                path=exported_policy_path,
                exported_model_name=exported_onnx_name.replace(".onnx", "_smpl.onnx"),
                batch_size=1,
            )
            inference_helpers.export_universal_token_module_as_onnx(
                model.policy.actor_module,
                encoder_name="g1",
                decoder_name="g1_dyn",
                path=exported_policy_path,
                exported_model_name=exported_onnx_name.replace(".onnx", "_g1.onnx"),
                batch_size=1,
            )
            inference_helpers.export_universal_token_module_as_onnx(
                model.policy.actor_module,
                encoder_name="teleop",
                decoder_name="g1_dyn",
                path=exported_policy_path,
                exported_model_name=exported_onnx_name.replace(".onnx", "_teleop.onnx"),
                batch_size=1,
            )

            inference_helpers.export_universal_token_encoders_as_onnx(
                model.policy.actor_module,
                path=exported_policy_path,
                exported_model_name=exported_onnx_name.replace(".onnx", "_encoder.onnx"),
                batch_size=1,
            )
            inference_helpers.export_universal_token_decoder_as_onnx(
                model.policy.actor_module,
                decoder_name="g1_dyn",
                path=exported_policy_path,
                exported_model_name=exported_onnx_name.replace(".onnx", "_decoder.onnx"),
                batch_size=1,
            )
            print(  # noqa: T201
                f'Exported encoders ONNX to {os.path.join(exported_policy_path, exported_onnx_name.replace(".onnx", "_encoder.onnx"))}'  # noqa: E501
            )
            print(  # noqa: T201
                f'Exported decoder ONNX to {os.path.join(exported_policy_path, exported_onnx_name.replace(".onnx", "_decoder.onnx"))}'  # noqa: E501
            )

        else:
            inference_helpers.export_policy_as_onnx(
                {"actor": model.policy}, exported_policy_path, exported_onnx_name, example_obs_dict
            )

        logger.info(f"Exported policy as onnx to: {os.path.join(exported_policy_path)}")

        # Export configs to YAML
        export_config = {
            "env_config": omegaconf.OmegaConf.to_container(env.config, resolve=True),
            "algo_config": omegaconf.OmegaConf.to_container(config.algo.config, resolve=True),
        }
        config_yaml_path = os.path.join(os.path.dirname(config.checkpoint), "model_config.yaml")
        with open(config_yaml_path, "w") as f:
            yaml.dump(export_config, f, default_flow_style=False)
        logger.info(f"Exported config to: {config_yaml_path}")
        exit()  # noqa: PLR1722

    eval_callbacks = config.get("eval_callbacks", [])
    if isinstance(eval_callbacks, str):
        eval_callbacks = [eval_callbacks]
    if eval_callbacks != ["im_eval"]:
        raise ValueError(
            "Batched motion job sequences require exactly ++eval_callbacks=im_eval; "
            f"received {eval_callbacks}"
        )

    callbacks: dict[str, Any] = {}
    for job_index, motion_tracking_job in enumerate(motion_tracking_jobs):
        if job_index == 0:
            motion_tracking_manifest = first_motion_tracking_manifest
        else:
            _prepare_motion_tracking_job(motion_tracking_job)
            accelerator.wait_for_everyone()
            motion_tracking_manifest = _load_and_validate_motion_manifest(
                motion_tracking_job["motion_dataset_manifest"],
                validate_motion_files=False,
            )
            _replace_environment_motion_library(
                env,
                motion_tracking_manifest,
                motion_tracking_job["motion_dataset_manifest"],
            )

        logger.info(
            f"Running motion tracking job {job_index + 1}/{len(motion_tracking_jobs)}: "
            f"manifest={motion_tracking_job['motion_dataset_manifest']}, "
            f"motions={motion_tracking_manifest['motion_count']}"
        )
        callback = _instantiate_batched_motion_callback_for_job(
            config,
            motion_tracking_job,
        )
        try:
            callback.run_batched_motion_tracking_evaluation(
                args=args,
                env=env,
                model=model,
                accelerator=accelerator,
            )
        except Exception:  # noqa: BLE001
            job_output_directory = os.path.dirname(
                os.path.abspath(motion_tracking_job["eval_output_dir"])
            )
            os.makedirs(job_output_directory, exist_ok=True)
            error_log_path = os.path.join(
                job_output_directory,
                f"motion_tracking_error_rank_{accelerator.process_index:02d}.log",
            )
            with open(error_log_path, "a", encoding="utf-8", buffering=1) as error_log:
                error_log.write(
                    f"job_index={job_index}\n"
                    f"motion_dataset_manifest="
                    f"{motion_tracking_job['motion_dataset_manifest']}\n"
                    f"{traceback.format_exc()}\n"
                )
            raise
        if accelerator.is_main_process:
            _write_motion_tracking_job_completion_marker(
                motion_tracking_job,
                motion_tracking_manifest,
                checkpoint_path,
                callback.full_rollout_tracking_failure_condition,
            )
        accelerator.wait_for_everyone()
        is_last_motion_tracking_job = job_index == len(motion_tracking_jobs) - 1
        if config.get("run_eval_loop", True) and is_last_motion_tracking_job:
            callbacks["im_eval"] = callback
        else:
            del callback
        gc.collect()
        torch.cuda.empty_cache()

    if config.get("run_eval_loop", True):
        env.set_is_evaluating(True)
        obs_dict = env.reset_all()
        model.eval()
        for obs_key in obs_dict:
            obs_dict[obs_key] = obs_dict[obs_key].to(device)

        eval_step_callbacks = {
            name: cb
            for name, cb in callbacks.items()
            if hasattr(cb, "eval_step") and callable(getattr(cb, "eval_step"))  # noqa: B009
        }
        if eval_step_callbacks:
            logger.info(f"Eval step callbacks enabled: {list(eval_step_callbacks.keys())}")

        step_count = 0
        max_render_steps = config.get("max_render_steps", 0)

        run_once = config.get("run_once", False)
        envs_completed = torch.zeros(config.num_envs, dtype=torch.bool, device=device)

        with torch.no_grad():
            while True:
                policy_model = model.policy
                value_model = model.value_model
                policy_model.init_rollout()

                actor_state = {}
                actions = policy_model.rollout(obs_dict=obs_dict)
                actor_state["actions"] = policy_model.action_mean.detach()
                actor_state["obs_dict"] = actions["obs_dict"]

                step_count += 1

                if max_render_steps > 0 and step_count >= max_render_steps:
                    logger.info(f"Reached max_render_steps={max_render_steps}. Exiting.")
                    if hasattr(env, "end_render_results"):
                        env.end_render_results()
                    break

                results = env.step(actor_state)
                obs_dict, rewards, dones, infos = (
                    results[0],
                    results[1],
                    results[2],
                    results[3],
                )  # noqa: F841

                if eval_step_callbacks:
                    all_want_exit = all(
                        cb.eval_step(env, results) for cb in eval_step_callbacks.values()
                    )
                    if all_want_exit:
                        logger.info("All eval step callbacks signaled exit. Exiting evaluation loop.")
                        break

                if run_once:
                    envs_completed = (
                        envs_completed | dones.squeeze(-1)
                        if dones.dim() > 1
                        else envs_completed | dones
                    )
                    if envs_completed.all():
                        logger.info("All environments completed one episode. Exiting (run_once=True).")
                        if hasattr(env, "end_render_results"):
                            env.end_render_results()
                        break

                for obs_key in obs_dict.keys():  # noqa: SIM118
                    obs_dict[obs_key] = obs_dict[obs_key].to(device)

    if simulator_type == "IsaacSim":
        os._exit(0)


if __name__ == "__main__":
    main()
