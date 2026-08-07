#!/bin/bash

set -euo pipefail

PROJECT_ROOT="/mnt/ddn/hongjie/humanoid/GR00T-WholeBodyControl"
DATASET_ROOT="${DATASET_ROOT:-/mnt/ddn/shared/datasets/humanoid/internet_video_demo}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/mnt/ddn/hongjie/humanoid/logs_sonic/internet_video_demo_plan_c_200k}"
MOTION_CACHE_ROOT="${MOTION_CACHE_ROOT:-${OUTPUT_ROOT}/motion_lib_cache}"
MANIFEST_JSON="${MANIFEST_JSON:-${MOTION_CACHE_ROOT}/manifest.json}"
EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-${OUTPUT_ROOT}/metrics}"
METRICS_JSON="${METRICS_JSON:-${EVAL_OUTPUT_DIR}/metrics_eval.json}"
FIGURE_OUTPUT_DIR="${FIGURE_OUTPUT_DIR:-${OUTPUT_ROOT}/figures}"
TRACKED_MOTION_OUTPUT_DIR="${TRACKED_MOTION_OUTPUT_DIR:-${OUTPUT_ROOT}/tracked_motion_30fps}"

CHECKPOINT="${CHECKPOINT:-/mnt/ddn/hongjie/humanoid/logs_sonic/logs_rl/humanoid_recon/manager/universal_token/all_modes/sonic_release_plan_c_actor_global_sonic_plan_c_from_plan_b_20k_full_data_8gpu-20260716_143240/model_step_200000.pt}"
CUDA_DEVICE="${CUDA_DEVICE:-7}"
NUM_ENVS="${NUM_ENVS:-4096}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29547}"
PYTHON_BIN="${PYTHON_BIN:-python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"

RUN_PREPARE="${RUN_PREPARE:-1}"
RUN_EVAL="${RUN_EVAL:-1}"
RUN_PLOT="${RUN_PLOT:-1}"

export CUDA_VISIBLE_DEVICES="${CUDA_DEVICE}"
export SONIC_ISOLATE_VISIBLE_DEVICE=1
export SONIC_MOTION_LOAD_JOBS=1
export WANDB_MODE=disabled
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

cd "${PROJECT_ROOT}"

if [[ "${RUN_PREPARE}" == "1" ]]; then
    "${PYTHON_BIN}" gear_sonic/data_process/prepare_internet_video_demo_motion_lib.py \
        --dataset-root "${DATASET_ROOT}" \
        --output-root "${MOTION_CACHE_ROOT}" \
        --overwrite-existing-motions
fi

if [[ "${RUN_EVAL}" == "1" ]]; then
    "${ACCELERATE_BIN}" launch \
        --num_processes=1 \
        --main_process_port="${MAIN_PROCESS_PORT}" \
        gear_sonic/eval_internet_video_demo_trl.py \
        +checkpoint="${CHECKPOINT}" \
        +headless=True \
        ++eval_callbacks=im_eval \
        ++run_eval_loop=False \
        ++use_encoder=g1 \
        ++num_envs="${NUM_ENVS}" \
        ++callbacks.im_eval.full_rollout_tracking=True \
        ++internet_video_manifest="${MANIFEST_JSON}" \
        ++tracked_motion_output_dir="${TRACKED_MOTION_OUTPUT_DIR}" \
        "+manager_env/terminations=tracking/full_rollout" \
        ++eval_output_dir="${EVAL_OUTPUT_DIR}"
fi

if [[ "${RUN_PLOT}" == "1" ]]; then
    "${PYTHON_BIN}" gear_sonic/plot_internet_video_demo_tracking.py \
        --metrics-json "${METRICS_JSON}" \
        --manifest-json "${MANIFEST_JSON}" \
        --output-dir "${FIGURE_OUTPUT_DIR}"
fi
