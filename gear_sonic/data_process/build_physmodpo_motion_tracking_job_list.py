#!/usr/bin/env python3
"""Build a resumable PhysMoDPO job list for one persistent SONIC simulator."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

from gear_sonic.data_process.physmodpo_sharded_tracker_candidate_reader import (
    PHYSMODPO_SOURCE_FORMAT,
)


def _atomic_json_dump(value: Any, output_path: str) -> None:
    temporary_output_path = output_path + ".tmp"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(temporary_output_path, "w", encoding="utf-8") as output_file:
        json.dump(value, output_file, indent=2, ensure_ascii=False)
    os.replace(temporary_output_path, output_path)


def _expected_tracked_motion_paths(
    manifest: dict[str, Any],
    tracked_motion_output_directory: str,
) -> set[str]:
    condition_identities = {
        (
            record["model_name"],
            int(record["condition_index"]),
            record["condition_name"],
        )
        for record in manifest["motions"]
    }
    return {
        os.path.join(
            tracked_motion_output_directory,
            model_name,
            f"condition_{condition_index:03d}__{condition_name}__tracked_30fps.npz",
        )
        for model_name, condition_index, condition_name in condition_identities
    }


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


def _legacy_chunk_output_is_complete(
    *,
    output_root: str,
    manifest_path: str,
    eval_output_directory: str,
    tracked_motion_output_directory: str,
    num_processes: int,
) -> bool:
    """Validate outputs made before atomic completion markers were introduced."""
    metrics_path = os.path.join(eval_output_directory, "metrics_eval.json")
    if not os.path.isfile(manifest_path) or not os.path.isfile(metrics_path):
        return False
    if _has_temporary_output(output_root):
        return False
    conversion_error_log_path = os.path.join(
        os.path.dirname(manifest_path), "conversion_errors.log"
    )
    if os.path.isfile(conversion_error_log_path) and os.path.getsize(conversion_error_log_path) > 0:
        return False
    if not _rank_error_logs_are_complete(tracked_motion_output_directory, num_processes):
        return False

    with open(manifest_path, encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    with open(metrics_path, encoding="utf-8") as metrics_file:
        metrics = json.load(metrics_file)
    motion_keys = list(manifest["motion_keys"])
    all_metrics = metrics["eval/all_metrics_dict"]
    if list(all_metrics["motion_keys"]) != motion_keys:
        return False
    required_per_motion_metric_names = (
        "terminated",
        "mpjpe_g",
        "mpjpe_l",
        "mpjpe_pa",
    )
    if any(
        len(all_metrics[metric_name]) != len(motion_keys)
        for metric_name in required_per_motion_metric_names
    ):
        return False

    expected_tracked_motion_paths = _expected_tracked_motion_paths(
        manifest,
        tracked_motion_output_directory,
    )
    actual_tracked_motion_paths = _list_tracked_motion_paths(
        tracked_motion_output_directory
    )
    return actual_tracked_motion_paths == expected_tracked_motion_paths


def _completion_marker_matches(
    *,
    completion_marker_path: str,
    checkpoint_path: str,
    manifest_path: str,
) -> bool:
    if not os.path.isfile(completion_marker_path):
        return False
    with open(completion_marker_path, encoding="utf-8") as marker_file:
        marker = json.load(marker_file)
    if int(marker.get("format_version", -1)) != 1:
        return False
    return (
        os.path.abspath(str(marker.get("checkpoint", ""))) == checkpoint_path
        and os.path.abspath(str(marker.get("motion_dataset_manifest", ""))) == manifest_path
        and os.path.isfile(str(marker.get("metrics_path", "")))
        and os.path.isdir(str(marker.get("tracked_motion_output_dir", "")))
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
    """Return incomplete jobs and chunk indices that can be safely resumed past."""
    shards_root = os.path.abspath(shards_root)
    output_root_base = os.path.abspath(output_root_base)
    checkpoint_path = os.path.abspath(checkpoint_path)
    chunk_count = (total_conditions + conditions_per_chunk - 1) // conditions_per_chunk
    if not 0 <= first_chunk_index <= last_chunk_index_exclusive <= chunk_count:
        raise ValueError(
            f"Chunk range [{first_chunk_index}, {last_chunk_index_exclusive}) is outside "
            f"[0, {chunk_count})"
        )

    jobs: list[dict[str, Any]] = []
    completed_chunk_indices: list[int] = []
    for chunk_index in range(first_chunk_index, last_chunk_index_exclusive):
        condition_start = chunk_index * conditions_per_chunk
        condition_end = min(condition_start + conditions_per_chunk, total_conditions)
        chunk_label = f"{condition_start:06d}_{condition_end:06d}"
        output_root = os.path.join(output_root_base, f"chunk_{chunk_label}")
        motion_cache_root = os.path.join(output_root, "motion_lib_cache")
        manifest_path = os.path.join(motion_cache_root, "manifest.json")
        eval_output_directory = os.path.join(output_root, "metrics")
        tracked_motion_output_directory = os.path.join(
            output_root, "tracked_motion_30fps"
        )
        completion_marker_path = os.path.join(
            output_root, "motion_tracking_complete.json"
        )

        output_is_complete = _completion_marker_matches(
            completion_marker_path=completion_marker_path,
            checkpoint_path=checkpoint_path,
            manifest_path=manifest_path,
        )
        if not output_is_complete and trust_legacy_complete_output:
            output_is_complete = _legacy_chunk_output_is_complete(
                output_root=output_root,
                manifest_path=manifest_path,
                eval_output_directory=eval_output_directory,
                tracked_motion_output_directory=tracked_motion_output_directory,
                num_processes=num_processes,
            )
        if output_is_complete:
            completed_chunk_indices.append(chunk_index)
            continue

        job: dict[str, Any] = {
            "chunk_index": chunk_index,
            "condition_start": condition_start,
            "condition_end": condition_end,
            "motion_dataset_manifest": manifest_path,
            "eval_output_dir": eval_output_directory,
            "tracked_motion_output_dir": tracked_motion_output_directory,
        }
        if prepare_motions:
            job["preparation"] = {
                "dataset_root": shards_root,
                "output_root": motion_cache_root,
                "dataset_layout": PHYSMODPO_SOURCE_FORMAT,
                "source_fps": source_fps,
                "condition_start": condition_start,
                "condition_end": condition_end,
                "validate_coordinates": True,
                "maximum_validation_samples_per_file": (
                    maximum_validation_samples_per_file
                ),
                "maximum_validation_frames_per_file": (
                    maximum_validation_frames_per_file
                ),
                "validation_tolerance_m": 1e-4,
                "ground_initial_support": True,
                "overwrite_existing_motions": overwrite_existing_motions,
            }
        jobs.append(job)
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
        f"Saved {len(jobs)} incomplete jobs to {os.path.abspath(args.job_list_output)}; "
        f"skipped {len(completed_chunk_indices)} complete chunks",
        flush=True,
    )


if __name__ == "__main__":
    main()
