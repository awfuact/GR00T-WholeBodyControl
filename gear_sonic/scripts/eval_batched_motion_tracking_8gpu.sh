#!/bin/bash

set -euo pipefail

PROJECT_ROOT="/mnt/ddn/hongjie/humanoid/GR00T-WholeBodyControl"
DATASET_ROOT="${DATASET_ROOT:-}"
DATASET_LAYOUT="${DATASET_LAYOUT:-model_condition_grid}"
SOURCE_FPS="${SOURCE_FPS:-30.0}"
CONDITION_START="${CONDITION_START:-0}"
CONDITION_END="${CONDITION_END:-}"
MOTION_DATASET_JOB_LIST="${MOTION_DATASET_JOB_LIST:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-}"
if [[ -z "${MOTION_DATASET_JOB_LIST}" ]]; then
    : "${OUTPUT_ROOT:?Set OUTPUT_ROOT for motion cache, metrics, and tracked motion files}"
fi
MOTION_CACHE_ROOT="${MOTION_CACHE_ROOT:-${OUTPUT_ROOT}/motion_lib_cache}"
MANIFEST_JSON="${MANIFEST_JSON:-${MOTION_CACHE_ROOT}/manifest.json}"
EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-${OUTPUT_ROOT}/metrics}"
TRACKED_MOTION_OUTPUT_DIR="${TRACKED_MOTION_OUTPUT_DIR:-${OUTPUT_ROOT}/tracked_motion_30fps}"

CHECKPOINT="${CHECKPOINT:-/mnt/ddn/hongjie/humanoid/logs_sonic/logs_rl/humanoid_recon/manager/universal_token/all_modes/sonic_release_plan_c_actor_global_sonic_plan_c_from_plan_b_20k_full_data_8gpu-20260716_143240/model_step_200000.pt}"
CUDA_DEVICES="${CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
NUM_PROCESSES="${NUM_PROCESSES:-8}"
# Isaac Lab creates this many environments independently on every GPU.
NUM_ENVS_PER_GPU="${NUM_ENVS_PER_GPU:-4096}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29547}"
PYTHON_BIN="${PYTHON_BIN:-python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"

RUN_PREPARE="${RUN_PREPARE:-1}"
RUN_EVAL="${RUN_EVAL:-1}"
OVERWRITE_EXISTING_MOTIONS="${OVERWRITE_EXISTING_MOTIONS:-0}"
MAXIMUM_VALIDATION_SAMPLES_PER_FILE="${MAXIMUM_VALIDATION_SAMPLES_PER_FILE:-128}"
MAXIMUM_VALIDATION_FRAMES_PER_FILE="${MAXIMUM_VALIDATION_FRAMES_PER_FILE:-32}"
FULL_ROLLOUT_TRACKING_FAILURE_CONDITION="${FULL_ROLLOUT_TRACKING_FAILURE_CONDITION:-standardized_eval}"
COMPUTE_BODY_METRICS="${COMPUTE_BODY_METRICS:-0}"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}"
export SONIC_ISOLATE_VISIBLE_DEVICE=1
export SONIC_MOTION_LOAD_JOBS=1
export WANDB_MODE=disabled
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

cd "${PROJECT_ROOT}"

if [[ "${RUN_PREPARE}" == "1" ]]; then
    : "${DATASET_ROOT:?Set DATASET_ROOT when RUN_PREPARE=1}"
    PREPARE_ARGUMENTS=(
        --dataset-root "${DATASET_ROOT}"
        --dataset-layout "${DATASET_LAYOUT}"
        --source-fps "${SOURCE_FPS}"
        --condition-start "${CONDITION_START}"
        --output-root "${MOTION_CACHE_ROOT}"
        --maximum-validation-samples-per-file "${MAXIMUM_VALIDATION_SAMPLES_PER_FILE}"
        --maximum-validation-frames-per-file "${MAXIMUM_VALIDATION_FRAMES_PER_FILE}"
    )
    if [[ "${OVERWRITE_EXISTING_MOTIONS}" == "1" ]]; then
        PREPARE_ARGUMENTS+=(--overwrite-existing-motions)
    fi
    if [[ -n "${CONDITION_END}" ]]; then
        PREPARE_ARGUMENTS+=(--condition-end "${CONDITION_END}")
    fi
    "${PYTHON_BIN}" gear_sonic/data_process/prepare_batched_g1_motion_lib.py \
        "${PREPARE_ARGUMENTS[@]}"
fi

if [[ "${RUN_EVAL}" == "1" ]]; then
    MOTION_DATASET_ARGUMENT=(++motion_dataset_manifest="${MANIFEST_JSON}")
    if [[ -n "${MOTION_DATASET_JOB_LIST}" ]]; then
        MOTION_DATASET_ARGUMENT=(++motion_dataset_job_list="${MOTION_DATASET_JOB_LIST}")
    fi
    BODY_METRICS_ARGUMENT=()
    if [[ "${COMPUTE_BODY_METRICS}" == "1" ]]; then
        BODY_METRICS_ARGUMENT=(++callbacks.im_eval.compute_body_metrics=True)
    fi
    "${ACCELERATE_BIN}" launch \
        --num_processes="${NUM_PROCESSES}" \
        --main_process_port="${MAIN_PROCESS_PORT}" \
        gear_sonic/eval_batched_motion_tracking_trl.py \
        +checkpoint="${CHECKPOINT}" \
        +headless=True \
        ++eval_callbacks=im_eval \
        ++run_eval_loop=False \
        ++use_encoder=g1 \
        ++num_envs="${NUM_ENVS_PER_GPU}" \
        ++callbacks.im_eval.full_rollout_tracking=True \
        ++callbacks.im_eval.full_rollout_tracking_failure_condition="${FULL_ROLLOUT_TRACKING_FAILURE_CONDITION}" \
        "${BODY_METRICS_ARGUMENT[@]}" \
        "${MOTION_DATASET_ARGUMENT[@]}" \
        ++tracked_motion_output_dir="${TRACKED_MOTION_OUTPUT_DIR}" \
        "+manager_env/terminations=tracking/full_rollout" \
        ++eval_output_dir="${EVAL_OUTPUT_DIR}"
fi
