#!/usr/bin/env python3
"""Build resumable direct-NPZ PhysMoDPO jobs for one persistent SONIC simulator."""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any

from gear_sonic.data_process.physmodpo_direct_npz_motion_manifest import (
    build_physmodpo_direct_npz_motion_manifest,
    save_physmodpo_direct_npz_motion_manifest,
    slice_physmodpo_direct_npz_motion_manifest,
)


_PHYSMODPO_MOTION_KEY_PATTERN = re.compile(
    r"^(?P<model_name>.+)__condition_(?P<condition_index>\d{6})__sample_(?P<sample_offset>\d{3})$"
)


def _atomic_json_dump(value: Any, output_path: str) -> None:
    temporary_output_path = output_path + ".tmp"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(temporary_output_path, "w", encoding="utf-8") as output_file:
        json.dump(value, output_file, indent=2, ensure_ascii=False)
    os.replace(temporary_output_path, output_path)


def _list_tracked_motion_paths(tracked_motion_output_directory: str) -> set[str]:
    if not os.path.isdir(tracked_motion_output_directory):
        return set()
    tracked_motion_paths: set[str] = set()
    for directory_path, directory_names, file_names in os.walk(
        tracked_motion_output_directory
    ):
        directory_names.sort()
        file_names.sort()
        tracked_motion_paths.update(
            os.path.join(directory_path, file_name)
            for file_name in file_names
            if file_name.endswith(".npz") and not file_name.endswith(".tmp.npz")
        )
    return tracked_motion_paths


def _has_temporary_output(output_root: str) -> bool:
    if not os.path.isdir(output_root):
        return False
    for _, directory_names, file_names in os.walk(output_root):
        directory_names.sort()
        file_names.sort()
        if any(file_name.endswith((".tmp", ".tmp.npz")) for file_name in file_names):
            return True
    return False


def _rank_error_logs_are_complete(
    tracked_motion_output_directory: str,
    num_processes: int,
) -> bool:
    expected_error_log_names = {
        f"tracking_motion_export_errors_rank_{rank_index:03d}.log"
        for rank_index in range(num_processes)
    }
    if not os.path.isdir(tracked_motion_output_directory):
        return False
    actual_error_log_names = {
        entry_name
        for entry_name in sorted(os.listdir(tracked_motion_output_directory))
        if entry_name.startswith("tracking_motion_export_errors_rank_")
        and entry_name.endswith(".log")
    }
    if actual_error_log_names != expected_error_log_names:
        return False
    return all(
        os.path.getsize(os.path.join(tracked_motion_output_directory, error_log_name)) == 0
        for error_log_name in sorted(actual_error_log_names)
    )


def _completion_marker_matches(
    *,
    completion_marker_path: str,
    checkpoint_path: str,
    eval_output_directory: str,
    tracked_motion_output_directory: str,
    expected_motion_count: int,
    expected_condition_count: int,
) -> bool:
    """Accept old markers even when their no-longer-needed cache path was deleted."""
    if not os.path.isfile(completion_marker_path):
        return False
    with open(completion_marker_path, encoding="utf-8") as marker_file:
        marker = json.load(marker_file)
    expected_metrics_path = os.path.abspath(
        os.path.join(eval_output_directory, "metrics_eval.json")
    )
    return (
        int(marker.get("format_version", -1)) == 1
        and os.path.abspath(str(marker.get("checkpoint", ""))) == checkpoint_path
        and int(marker.get("motion_count", -1)) == expected_motion_count
        and int(marker.get("condition_count", -1)) == expected_condition_count
        and os.path.abspath(str(marker.get("metrics_path", "")))
        == expected_metrics_path
        and os.path.abspath(str(marker.get("tracked_motion_output_dir", "")))
        == tracked_motion_output_directory
        and os.path.isfile(expected_metrics_path)
        and os.path.isdir(tracked_motion_output_directory)
    )


def _completed_output_without_marker_is_valid(
    *,
    output_root: str,
    eval_output_directory: str,
    tracked_motion_output_directory: str,
    condition_start: int,
    condition_end: int,
    samples_per_condition: int,
    num_processes: int,
) -> tuple[bool, str | None]:
    """Validate old output using metrics and exports only, without its deleted cache."""
    metrics_path = os.path.join(eval_output_directory, "metrics_eval.json")
    if not os.path.isfile(metrics_path) or _has_temporary_output(output_root):
        return False, None
    if not _rank_error_logs_are_complete(tracked_motion_output_directory, num_processes):
        return False, None

    with open(metrics_path, encoding="utf-8") as metrics_file:
        all_metrics = json.load(metrics_file)["eval/all_metrics_dict"]
    motion_keys = list(all_metrics["motion_keys"])
    expected_motion_count = (condition_end - condition_start) * samples_per_condition
    if (
        len(motion_keys) != expected_motion_count
        or motion_keys != sorted(motion_keys)
        or len(set(motion_keys)) != expected_motion_count
    ):
        return False, None
    for metric_name in ("terminated", "mpjpe_g", "mpjpe_l", "mpjpe_pa"):
        if len(all_metrics[metric_name]) != expected_motion_count:
            return False, None

    parsed_motion_keys: list[tuple[str, int, int]] = []
    for motion_key in motion_keys:
        match = _PHYSMODPO_MOTION_KEY_PATTERN.fullmatch(motion_key)
        if match is None:
            return False, None
        parsed_motion_keys.append(
            (
                match.group("model_name"),
                int(match.group("condition_index")),
                int(match.group("sample_offset")),
            )
        )
    model_names = {model_name for model_name, _, _ in parsed_motion_keys}
    if len(model_names) != 1:
        return False, None
    model_name = model_names.pop()
    expected_condition_sample_pairs = {
        (condition_index, sample_offset)
        for condition_index in range(condition_start, condition_end)
        for sample_offset in range(samples_per_condition)
    }
    actual_condition_sample_pairs = {
        (condition_index, sample_offset)
        for _, condition_index, sample_offset in parsed_motion_keys
    }
    if actual_condition_sample_pairs != expected_condition_sample_pairs:
        return False, None

    expected_tracked_motion_paths = {
        os.path.join(
            tracked_motion_output_directory,
            model_name,
            f"condition_{condition_index:03d}__condition_{condition_index:06d}__tracked_30fps.npz",
        )
        for condition_index in range(condition_start, condition_end)
    }
    if (
        _list_tracked_motion_paths(tracked_motion_output_directory)
        != expected_tracked_motion_paths
    ):
        return False, None
    return True, model_name


def _write_completion_marker_for_valid_legacy_output(
    *,
    completion_marker_path: str,
    checkpoint_path: str,
    direct_manifest_path: str,
    eval_output_directory: str,
    tracked_motion_output_directory: str,
    motion_count: int,
    condition_count: int,
) -> None:
    _atomic_json_dump(
        {
            "format_version": 1,
            "checkpoint": checkpoint_path,
            "motion_dataset_manifest": direct_manifest_path,
            "motion_count": motion_count,
            "condition_count": condition_count,
            "metrics_path": os.path.join(eval_output_directory, "metrics_eval.json"),
            "tracked_motion_output_dir": tracked_motion_output_directory,
            "recovered_from_complete_output_without_marker": True,
        },
        completion_marker_path,
    )


def build_physmodpo_motion_tracking_jobs(
    *,
    shards_root: str,
    output_root_base: str,
    checkpoint_path: str,
    total_conditions: int,
    conditions_per_chunk: int,
    first_chunk_index: int,
    last_chunk_index_exclusive: int,
    source_fps: float,
    num_processes: int,
    maximum_validation_samples_per_file: int,
    maximum_validation_frames_per_file: int,
    prepare_motions: bool,
    overwrite_existing_motions: bool,
    trust_legacy_complete_output: bool,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Return direct-NPZ jobs and chunk indices that are already complete."""
    del (
        maximum_validation_samples_per_file,
        maximum_validation_frames_per_file,
        prepare_motions,
        overwrite_existing_motions,
    )
    shards_root = os.path.abspath(shards_root)
    output_root_base = os.path.abspath(output_root_base)
    checkpoint_path = os.path.abspath(checkpoint_path)
    chunk_count = (total_conditions + conditions_per_chunk - 1) // conditions_per_chunk
    if not 0 <= first_chunk_index <= last_chunk_index_exclusive <= chunk_count:
        raise ValueError(
            f"Chunk range [{first_chunk_index}, {last_chunk_index_exclusive}) is outside "
            f"[0, {chunk_count})"
        )
    if first_chunk_index == last_chunk_index_exclusive:
        return [], []

    selected_condition_start = first_chunk_index * conditions_per_chunk
    selected_condition_end = min(
        last_chunk_index_exclusive * conditions_per_chunk,
        total_conditions,
    )
    selected_range_manifest = build_physmodpo_direct_npz_motion_manifest(
        shards_root=shards_root,
        source_fps=source_fps,
        condition_start=selected_condition_start,
        condition_end=selected_condition_end,
    )

    jobs: list[dict[str, Any]] = []
    completed_chunk_indices: list[int] = []
    source_manifest_path = os.path.join(os.path.dirname(shards_root), "manifest.json")
    with open(source_manifest_path, encoding="utf-8") as source_manifest_file:
        source_manifest = json.load(source_manifest_file)
    samples_per_condition_value = source_manifest.get(
        "samples_per_condition", source_manifest.get("candidates_per_condition")
    )
    if samples_per_condition_value is None:
        raise KeyError(f"Missing samples_per_condition in {source_manifest_path}")
    samples_per_condition = int(samples_per_condition_value)
    for chunk_index in range(first_chunk_index, last_chunk_index_exclusive):
        condition_start = chunk_index * conditions_per_chunk
        condition_end = min(condition_start + conditions_per_chunk, total_conditions)
        chunk_label = f"{condition_start:06d}_{condition_end:06d}"
        output_root = os.path.join(output_root_base, f"chunk_{chunk_label}")
        direct_manifest_path = os.path.join(
            output_root, "direct_npz_motion_manifest.json"
        )
        eval_output_directory = os.path.join(output_root, "metrics")
        tracked_motion_output_directory = os.path.join(
            output_root, "tracked_motion_30fps"
        )
        completion_marker_path = os.path.join(
            output_root, "motion_tracking_complete.json"
        )
        condition_count = condition_end - condition_start
        motion_count = condition_count * samples_per_condition

        output_is_complete = _completion_marker_matches(
            completion_marker_path=completion_marker_path,
            checkpoint_path=checkpoint_path,
            eval_output_directory=eval_output_directory,
            tracked_motion_output_directory=tracked_motion_output_directory,
            expected_motion_count=motion_count,
            expected_condition_count=condition_count,
        )
        if not output_is_complete and trust_legacy_complete_output:
            output_is_complete, _ = _completed_output_without_marker_is_valid(
                output_root=output_root,
                eval_output_directory=eval_output_directory,
                tracked_motion_output_directory=tracked_motion_output_directory,
                condition_start=condition_start,
                condition_end=condition_end,
                samples_per_condition=samples_per_condition,
                num_processes=num_processes,
            )
            if output_is_complete:
                direct_manifest = slice_physmodpo_direct_npz_motion_manifest(
                    selected_range_manifest,
                    condition_start=condition_start,
                    condition_end=condition_end,
                )
                save_physmodpo_direct_npz_motion_manifest(
                    direct_manifest, direct_manifest_path
                )
                _write_completion_marker_for_valid_legacy_output(
                    completion_marker_path=completion_marker_path,
                    checkpoint_path=checkpoint_path,
                    direct_manifest_path=direct_manifest_path,
                    eval_output_directory=eval_output_directory,
                    tracked_motion_output_directory=tracked_motion_output_directory,
                    motion_count=motion_count,
                    condition_count=condition_count,
                )
        if output_is_complete:
            completed_chunk_indices.append(chunk_index)
            continue

        direct_manifest = slice_physmodpo_direct_npz_motion_manifest(
            selected_range_manifest,
            condition_start=condition_start,
            condition_end=condition_end,
        )
        save_physmodpo_direct_npz_motion_manifest(
            direct_manifest, direct_manifest_path
        )
        jobs.append(
            {
                "chunk_index": chunk_index,
                "condition_start": condition_start,
                "condition_end": condition_end,
                "motion_dataset_manifest": direct_manifest_path,
                "eval_output_dir": eval_output_directory,
                "tracked_motion_output_dir": tracked_motion_output_directory,
            }
        )
    return jobs, completed_chunk_indices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-root", required=True)
    parser.add_argument("--output-root-base", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--job-list-output", required=True)
    parser.add_argument("--total-conditions", type=int, default=40000)
    parser.add_argument("--conditions-per-chunk", type=int, default=256)
    parser.add_argument("--first-chunk-index", type=int, default=0)
    parser.add_argument("--last-chunk-index-exclusive", type=int, default=None)
    parser.add_argument("--source-fps", type=float, default=30.0)
    parser.add_argument("--num-processes", type=int, default=8)
    parser.add_argument("--maximum-validation-samples-per-file", type=int, default=4)
    parser.add_argument("--maximum-validation-frames-per-file", type=int, default=8)
    parser.add_argument("--do-not-prepare", action="store_true")
    parser.add_argument("--overwrite-existing-motions", action="store_true")
    parser.add_argument("--trust-legacy-complete-output", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    chunk_count = (
        args.total_conditions + args.conditions_per_chunk - 1
    ) // args.conditions_per_chunk
    last_chunk_index_exclusive = (
        chunk_count
        if args.last_chunk_index_exclusive is None
        else args.last_chunk_index_exclusive
    )
    jobs, completed_chunk_indices = build_physmodpo_motion_tracking_jobs(
        shards_root=args.shards_root,
        output_root_base=args.output_root_base,
        checkpoint_path=args.checkpoint,
        total_conditions=args.total_conditions,
        conditions_per_chunk=args.conditions_per_chunk,
        first_chunk_index=args.first_chunk_index,
        last_chunk_index_exclusive=last_chunk_index_exclusive,
        source_fps=args.source_fps,
        num_processes=args.num_processes,
        maximum_validation_samples_per_file=args.maximum_validation_samples_per_file,
        maximum_validation_frames_per_file=args.maximum_validation_frames_per_file,
        prepare_motions=not args.do_not_prepare,
        overwrite_existing_motions=args.overwrite_existing_motions,
        trust_legacy_complete_output=args.trust_legacy_complete_output,
    )
    output_value = {
        "format_version": 1,
        "checkpoint": os.path.abspath(args.checkpoint),
        "completed_chunk_indices": completed_chunk_indices,
        "jobs": jobs,
    }
    _atomic_json_dump(output_value, os.path.abspath(args.job_list_output))
    print(
        f"Saved {len(jobs)} incomplete direct-NPZ jobs to "
        f"{os.path.abspath(args.job_list_output)}; skipped "
        f"{len(completed_chunk_indices)} complete chunks",
        flush=True,
    )


if __name__ == "__main__":
    main()
