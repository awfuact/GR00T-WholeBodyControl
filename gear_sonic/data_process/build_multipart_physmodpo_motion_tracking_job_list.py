#!/usr/bin/env python3
"""Build one resumable SONIC tracking job list for multiple PhysMoDPO parts."""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any

from gear_sonic.data_process.build_physmodpo_motion_tracking_job_list import (
    build_physmodpo_motion_tracking_jobs,
)


_PART_DIRECTORY_PATTERN = re.compile(r"part_(\d+)")


def _atomic_json_dump(value: Any, output_path: str) -> None:
    temporary_output_path = output_path + ".tmp"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(temporary_output_path, "w", encoding="utf-8") as output_file:
        json.dump(value, output_file, indent=2, ensure_ascii=False)
    os.replace(temporary_output_path, output_path)


def _list_part_directories(iteration_root: str) -> list[tuple[int, str, str]]:
    part_directories: list[tuple[int, str, str]] = []
    for entry_name in sorted(os.listdir(iteration_root)):
        match = _PART_DIRECTORY_PATTERN.fullmatch(entry_name)
        if match is None:
            continue
        part_directory = os.path.join(iteration_root, entry_name)
        if not os.path.isdir(part_directory):
            raise NotADirectoryError(part_directory)
        part_directories.append((int(match.group(1)), entry_name, part_directory))
    part_directories.sort(key=lambda item: item[0])
    if not part_directories:
        raise ValueError(f"No part_<index> directories found in {iteration_root}")

    part_indices = [part_index for part_index, _, _ in part_directories]
    expected_part_indices = list(range(part_indices[0], part_indices[-1] + 1))
    if part_indices != expected_part_indices:
        raise ValueError(
            f"Part indices are not contiguous: expected {expected_part_indices}, "
            f"found {part_indices}"
        )
    return part_directories


def _read_part_shape(part_directory: str) -> tuple[int, int]:
    manifest_path = os.path.join(part_directory, "manifest.json")
    with open(manifest_path, encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    condition_count_value = manifest.get(
        "source_num_conditions", manifest.get("condition_count")
    )
    if condition_count_value is None:
        raise KeyError(f"Missing condition count in {manifest_path}")
    samples_per_condition = int(
        manifest.get(
            "samples_per_condition", manifest["candidates_per_condition"]
        )
    )
    return int(condition_count_value), samples_per_condition


def build_multipart_motion_tracking_job_list(
    *,
    iteration_root: str,
    output_root_base: str,
    checkpoint_path: str,
    part_start_index: int,
    part_end_index_exclusive: int | None,
    conditions_per_chunk: int,
    source_fps: float,
    num_processes: int,
    trust_legacy_complete_output: bool,
) -> dict[str, Any]:
    """Build ordered part/chunk jobs while preserving each part's local indices."""
    iteration_root = os.path.abspath(iteration_root)
    output_root_base = os.path.abspath(output_root_base)
    checkpoint_path = os.path.abspath(checkpoint_path)
    if conditions_per_chunk <= 0:
        raise ValueError("conditions_per_chunk must be positive")

    all_part_directories = _list_part_directories(iteration_root)
    available_part_end_index = all_part_directories[-1][0] + 1
    selected_part_end_index = (
        available_part_end_index
        if part_end_index_exclusive is None
        else part_end_index_exclusive
    )
    if not (
        all_part_directories[0][0]
        <= part_start_index
        < selected_part_end_index
        <= available_part_end_index
    ):
        raise ValueError(
            f"Part range [{part_start_index}, {selected_part_end_index}) is outside "
            f"[{all_part_directories[0][0]}, {available_part_end_index})"
        )

    selected_part_directories = [
        part_record
        for part_record in all_part_directories
        if part_start_index <= part_record[0] < selected_part_end_index
    ]
    expected_selected_part_indices = list(
        range(part_start_index, selected_part_end_index)
    )
    selected_part_indices = [
        part_index for part_index, _, _ in selected_part_directories
    ]
    if selected_part_indices != expected_selected_part_indices:
        raise ValueError(
            f"Selected part range is incomplete: expected {expected_selected_part_indices}, "
            f"found {selected_part_indices}"
        )

    jobs: list[dict[str, Any]] = []
    part_summaries: list[dict[str, Any]] = []
    total_condition_count = 0
    total_motion_count = 0
    total_chunk_count = 0
    completed_chunk_count = 0
    for part_index, part_name, part_directory in selected_part_directories:
        condition_count, samples_per_condition = _read_part_shape(part_directory)
        chunk_count = (
            condition_count + conditions_per_chunk - 1
        ) // conditions_per_chunk
        part_output_root = os.path.join(output_root_base, part_name)
        part_jobs, completed_chunk_indices = build_physmodpo_motion_tracking_jobs(
            shards_root=os.path.join(part_directory, "shards"),
            output_root_base=part_output_root,
            checkpoint_path=checkpoint_path,
            total_conditions=condition_count,
            conditions_per_chunk=conditions_per_chunk,
            first_chunk_index=0,
            last_chunk_index_exclusive=chunk_count,
            source_fps=source_fps,
            num_processes=num_processes,
            maximum_validation_samples_per_file=1,
            maximum_validation_frames_per_file=1,
            prepare_motions=False,
            overwrite_existing_motions=False,
            trust_legacy_complete_output=trust_legacy_complete_output,
        )
        for job in part_jobs:
            job["part_index"] = part_index
            job["part_name"] = part_name
        jobs.extend(part_jobs)

        part_motion_count = condition_count * samples_per_condition
        total_condition_count += condition_count
        total_motion_count += part_motion_count
        total_chunk_count += chunk_count
        completed_chunk_count += len(completed_chunk_indices)
        part_summaries.append(
            {
                "part_index": part_index,
                "part_name": part_name,
                "condition_count": condition_count,
                "samples_per_condition": samples_per_condition,
                "motion_count": part_motion_count,
                "chunk_count": chunk_count,
                "completed_chunk_indices": completed_chunk_indices,
                "pending_chunk_count": len(part_jobs),
            }
        )

    return {
        "format_version": 1,
        "checkpoint": checkpoint_path,
        "iteration_root": iteration_root,
        "output_root_base": output_root_base,
        "part_start_index": part_start_index,
        "part_end_index_exclusive": selected_part_end_index,
        "condition_count": total_condition_count,
        "motion_count": total_motion_count,
        "chunk_count": total_chunk_count,
        "completed_chunk_count": completed_chunk_count,
        "parts": part_summaries,
        "jobs": jobs,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iteration-root", required=True)
    parser.add_argument("--output-root-base", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--job-list-output", required=True)
    parser.add_argument("--part-start-index", type=int, default=0)
    parser.add_argument("--part-end-index-exclusive", type=int, default=None)
    parser.add_argument("--conditions-per-chunk", type=int, default=256)
    parser.add_argument("--source-fps", type=float, default=30.0)
    parser.add_argument("--num-processes", type=int, default=8)
    parser.add_argument("--trust-legacy-complete-output", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    job_list = build_multipart_motion_tracking_job_list(
        iteration_root=args.iteration_root,
        output_root_base=args.output_root_base,
        checkpoint_path=args.checkpoint,
        part_start_index=args.part_start_index,
        part_end_index_exclusive=args.part_end_index_exclusive,
        conditions_per_chunk=args.conditions_per_chunk,
        source_fps=args.source_fps,
        num_processes=args.num_processes,
        trust_legacy_complete_output=args.trust_legacy_complete_output,
    )
    job_list_output = os.path.abspath(args.job_list_output)
    _atomic_json_dump(job_list, job_list_output)
    print(
        f"Saved {len(job_list['jobs'])} pending jobs for "
        f"{job_list['condition_count']} conditions / {job_list['motion_count']} motions "
        f"to {job_list_output}; skipped "
        f"{job_list['completed_chunk_count']} complete chunks",
        flush=True,
    )


if __name__ == "__main__":
    main()
