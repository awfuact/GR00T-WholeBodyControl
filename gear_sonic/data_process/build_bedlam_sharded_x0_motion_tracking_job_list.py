#!/usr/bin/env python3
"""Build resumable SONIC jobs for multipart BEDLAM normalized-x0 candidates."""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any

from gear_sonic.data_process.bedlam_sharded_normalized_x0_candidate_reader import (
    build_bedlam_sharded_normalized_x0_motion_manifest,
    load_bedlam_sharded_candidate_source_manifest,
)


_PART_DIRECTORY_PATTERN = re.compile(r"part_(\d+)")


def _atomic_json_dump(value: Any, output_path: str) -> None:
    temporary_output_path = output_path + ".tmp"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(temporary_output_path, "w", encoding="utf-8") as output_file:
        json.dump(value, output_file, indent=2, ensure_ascii=False)
    os.replace(temporary_output_path, output_path)


def _list_bedlam_part_directories(
    bedlam_root: str,
) -> list[tuple[int, str, str]]:
    part_directories: list[tuple[int, str, str]] = []
    for entry_name in sorted(os.listdir(bedlam_root)):
        match = _PART_DIRECTORY_PATTERN.fullmatch(entry_name)
        if match is None:
            raise ValueError(f"Unexpected entry in BEDLAM root: {entry_name}")
        part_directory = os.path.join(bedlam_root, entry_name)
        if not os.path.isdir(part_directory):
            raise NotADirectoryError(part_directory)
        part_directories.append((int(match.group(1)), entry_name, part_directory))
    part_directories.sort(key=lambda item: item[0])
    if not part_directories:
        raise ValueError(f"No part_<index> directories found in {bedlam_root}")
    part_indices = [part_index for part_index, _, _ in part_directories]
    if part_indices != list(range(part_indices[0], part_indices[-1] + 1)):
        raise ValueError(f"BEDLAM part indices are not contiguous: {part_indices}")
    return part_directories


def _completion_marker_matches(
    *,
    completion_marker_path: str,
    checkpoint_path: str,
    eval_output_directory: str,
    tracked_motion_output_directory: str,
    expected_motion_count: int,
    expected_condition_count: int,
) -> bool:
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


def build_bedlam_sharded_x0_motion_tracking_job_list(
    *,
    bedlam_root: str,
    output_root_base: str,
    checkpoint_path: str,
    pred_stats_path: str,
    part_start_index: int,
    part_end_index_exclusive: int,
    condition_start_index: int,
    condition_end_index_exclusive: int | None,
    conditions_per_chunk: int,
    source_fps: float,
) -> dict[str, Any]:
    """Build pending jobs without materializing decoded intermediate motions."""
    bedlam_root = os.path.abspath(bedlam_root)
    output_root_base = os.path.abspath(output_root_base)
    checkpoint_path = os.path.abspath(checkpoint_path)
    pred_stats_path = os.path.abspath(pred_stats_path)
    if conditions_per_chunk <= 0:
        raise ValueError("conditions_per_chunk must be positive")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)
    if not os.path.isfile(pred_stats_path):
        raise FileNotFoundError(pred_stats_path)

    all_part_directories = _list_bedlam_part_directories(bedlam_root)
    available_part_start = all_part_directories[0][0]
    available_part_end = all_part_directories[-1][0] + 1
    if not (
        available_part_start
        <= part_start_index
        < part_end_index_exclusive
        <= available_part_end
    ):
        raise ValueError(
            f"Part range [{part_start_index}, {part_end_index_exclusive}) is outside "
            f"[{available_part_start}, {available_part_end})"
        )
    selected_parts = [
        part_record
        for part_record in all_part_directories
        if part_start_index <= part_record[0] < part_end_index_exclusive
    ]

    jobs: list[dict[str, Any]] = []
    part_summaries: list[dict[str, Any]] = []
    total_condition_count = 0
    total_motion_count = 0
    total_chunk_count = 0
    completed_chunk_count = 0
    manifest_directory = os.path.join(output_root_base, "motion_manifests")
    for part_index, part_name, part_directory in selected_parts:
        candidates_manifest_path = os.path.join(part_directory, "candidates.pt")
        source_manifest = load_bedlam_sharded_candidate_source_manifest(
            candidates_manifest_path
        )
        source_condition_count = int(source_manifest["num_conditions"])
        samples_per_condition = int(source_manifest["candidates_per_condition"])
        selected_condition_end = (
            source_condition_count
            if condition_end_index_exclusive is None
            else condition_end_index_exclusive
        )
        if not 0 <= condition_start_index < selected_condition_end <= source_condition_count:
            raise ValueError(
                f"Condition range [{condition_start_index}, {selected_condition_end}) "
                f"is outside {part_name}'s [0, {source_condition_count})"
            )
        condition_count = selected_condition_end - condition_start_index
        chunk_count = (condition_count + conditions_per_chunk - 1) // conditions_per_chunk
        completed_chunk_indices: list[int] = []
        for chunk_index in range(chunk_count):
            condition_start = condition_start_index + chunk_index * conditions_per_chunk
            condition_end = min(
                condition_start + conditions_per_chunk,
                selected_condition_end,
            )
            chunk_label = f"{condition_start:06d}_{condition_end:06d}"
            chunk_output_root = os.path.join(
                output_root_base,
                part_name,
                f"chunk_{chunk_label}",
            )
            eval_output_directory = os.path.join(chunk_output_root, "metrics")
            tracked_motion_output_directory = os.path.join(
                chunk_output_root, "tracked_motion_30fps"
            )
            completion_marker_path = os.path.join(
                chunk_output_root, "motion_tracking_complete.json"
            )
            selected_condition_count = condition_end - condition_start
            selected_motion_count = selected_condition_count * samples_per_condition
            if _completion_marker_matches(
                completion_marker_path=completion_marker_path,
                checkpoint_path=checkpoint_path,
                eval_output_directory=eval_output_directory,
                tracked_motion_output_directory=tracked_motion_output_directory,
                expected_motion_count=selected_motion_count,
                expected_condition_count=selected_condition_count,
            ):
                completed_chunk_indices.append(chunk_index)
                continue

            motion_manifest_path = os.path.join(
                manifest_directory,
                f"{part_name}__chunk_{chunk_label}.json",
            )
            motion_manifest = build_bedlam_sharded_normalized_x0_motion_manifest(
                candidates_manifest_path=candidates_manifest_path,
                pred_stats_path=pred_stats_path,
                source_fps=source_fps,
                condition_start=condition_start,
                condition_end=condition_end,
            )
            _atomic_json_dump(motion_manifest, motion_manifest_path)
            jobs.append(
                {
                    "motion_dataset_manifest": motion_manifest_path,
                    "eval_output_dir": eval_output_directory,
                    "tracked_motion_output_dir": tracked_motion_output_directory,
                    "part_index": part_index,
                    "part_name": part_name,
                    "chunk_index": chunk_index,
                    "condition_start": condition_start,
                    "condition_end": condition_end,
                }
            )

        part_motion_count = condition_count * samples_per_condition
        total_condition_count += condition_count
        total_motion_count += part_motion_count
        total_chunk_count += chunk_count
        completed_chunk_count += len(completed_chunk_indices)
        part_summaries.append(
            {
                "part_index": part_index,
                "part_name": part_name,
                "source_condition_count": source_condition_count,
                "condition_start": condition_start_index,
                "condition_end": selected_condition_end,
                "condition_count": condition_count,
                "samples_per_condition": samples_per_condition,
                "motion_count": part_motion_count,
                "chunk_count": chunk_count,
                "completed_chunk_indices": completed_chunk_indices,
                "pending_chunk_count": chunk_count - len(completed_chunk_indices),
            }
        )

    return {
        "format_version": 1,
        "checkpoint": checkpoint_path,
        "bedlam_root": bedlam_root,
        "output_root_base": output_root_base,
        "pred_stats_path": pred_stats_path,
        "part_start_index": part_start_index,
        "part_end_index_exclusive": part_end_index_exclusive,
        "condition_start_index": condition_start_index,
        "condition_end_index_exclusive": condition_end_index_exclusive,
        "condition_count": total_condition_count,
        "motion_count": total_motion_count,
        "chunk_count": total_chunk_count,
        "completed_chunk_count": completed_chunk_count,
        "parts": part_summaries,
        "jobs": jobs,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bedlam-root", required=True)
    parser.add_argument("--output-root-base", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pred-stats", required=True)
    parser.add_argument("--job-list-output", required=True)
    parser.add_argument("--part-start-index", type=int, default=0)
    parser.add_argument("--part-end-index-exclusive", type=int, default=4)
    parser.add_argument("--condition-start-index", type=int, default=0)
    parser.add_argument("--condition-end-index-exclusive", type=int)
    parser.add_argument("--conditions-per-chunk", type=int, default=256)
    parser.add_argument("--source-fps", type=float, default=30.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    job_list = build_bedlam_sharded_x0_motion_tracking_job_list(
        bedlam_root=args.bedlam_root,
        output_root_base=args.output_root_base,
        checkpoint_path=args.checkpoint,
        pred_stats_path=args.pred_stats,
        part_start_index=args.part_start_index,
        part_end_index_exclusive=args.part_end_index_exclusive,
        condition_start_index=args.condition_start_index,
        condition_end_index_exclusive=args.condition_end_index_exclusive,
        conditions_per_chunk=args.conditions_per_chunk,
        source_fps=args.source_fps,
    )
    _atomic_json_dump(job_list, os.path.abspath(args.job_list_output))
    print(
        f"Built {len(job_list['jobs'])} pending BEDLAM jobs out of "
        f"{job_list['chunk_count']} chunks; conditions={job_list['condition_count']}, "
        f"motions={job_list['motion_count']}, output={args.job_list_output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
