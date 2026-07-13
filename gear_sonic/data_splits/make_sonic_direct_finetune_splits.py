"""Create fixed data splits for SONIC direct fine-tuning on bones-seed."""

import glob
import hashlib
import json
import os
from typing import Any


PROJECT_ROOT = "/mnt/nfs_project_a/hongjie/humanoid/GR00T-WholeBodyControl"
ROBOT_MOTION_DIR = os.path.join(PROJECT_ROOT, "data/motion_lib_bones_seed/robot_filtered")
SMPL_MOTION_DIR = os.path.join(PROJECT_ROOT, "data/smpl_filtered")
OUTPUT_SPLIT_DIR = os.path.join(PROJECT_ROOT, "gear_sonic/data_splits")
OUTPUT_DATA_ROOT = os.path.join(PROJECT_ROOT, "data/sonic_direct_finetune_splits")

SPLIT_SEED = "sonic_direct_finetune_bones_seed_v1_20260708"
SPLIT_FRACTION = 0.10
TRAIN_SPLIT_NAME = "train_debug_10pct"
TEST_SPLIT_NAME = "test_10pct"


def list_motion_files(motion_dir: str) -> dict[str, str]:
    pkl_files = glob.glob(os.path.join(motion_dir, "**", "*.pkl"), recursive=True)
    pkl_files = sorted(pkl_files)
    motion_key_to_path: dict[str, str] = {}
    duplicate_keys: list[str] = []
    for pkl_file in pkl_files:
        if os.path.basename(pkl_file) == "metadata.pkl":
            continue
        motion_key = os.path.splitext(os.path.basename(pkl_file))[0]
        if motion_key in motion_key_to_path:
            duplicate_keys.append(motion_key)
        motion_key_to_path[motion_key] = pkl_file
    if duplicate_keys:
        duplicate_keys = sorted(set(duplicate_keys))
        raise ValueError(f"Duplicate motion keys under {motion_dir}: {duplicate_keys[:10]}")
    return motion_key_to_path


def stable_hash_key(motion_key: str) -> tuple[str, str]:
    digest = hashlib.sha256(f"{SPLIT_SEED}:{motion_key}".encode("utf-8")).hexdigest()
    return digest, motion_key


def make_disjoint_splits(motion_keys: list[str]) -> tuple[list[str], list[str], list[str]]:
    sorted_keys = sorted(motion_keys)
    split_count = round(len(sorted_keys) * SPLIT_FRACTION)
    shuffled_keys = sorted(sorted_keys, key=stable_hash_key)
    train_keys = sorted(shuffled_keys[:split_count])
    test_keys = sorted(shuffled_keys[split_count : 2 * split_count])
    reserve_keys = sorted(shuffled_keys[2 * split_count :])
    return train_keys, test_keys, reserve_keys


def write_key_file(path: str, motion_keys: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for motion_key in motion_keys:
            f.write(motion_key + "\n")


def write_json(path: str, data: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def create_relative_symlink(src_path: str, dst_path: str) -> None:
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    relative_src_path = os.path.relpath(src_path, os.path.dirname(dst_path))
    if os.path.lexists(dst_path):
        if os.path.islink(dst_path) and os.readlink(dst_path) == relative_src_path:
            return
        raise FileExistsError(f"Refusing to overwrite existing path: {dst_path}")
    os.symlink(relative_src_path, dst_path)


def create_symlink_subset(
    split_name: str,
    motion_keys: list[str],
    robot_motion_files: dict[str, str],
    smpl_motion_files: dict[str, str],
) -> dict[str, str]:
    split_root = os.path.join(OUTPUT_DATA_ROOT, split_name)
    robot_output_dir = os.path.join(split_root, "robot_filtered")
    smpl_output_dir = os.path.join(split_root, "smpl_filtered")

    for motion_key in motion_keys:
        robot_src_path = robot_motion_files[motion_key]
        robot_session = os.path.basename(os.path.dirname(robot_src_path))
        robot_dst_path = os.path.join(
            robot_output_dir, robot_session, os.path.basename(robot_src_path)
        )
        smpl_src_path = smpl_motion_files[motion_key]
        smpl_dst_path = os.path.join(smpl_output_dir, os.path.basename(smpl_src_path))
        create_relative_symlink(robot_src_path, robot_dst_path)
        create_relative_symlink(smpl_src_path, smpl_dst_path)

    return {
        "motion_file": os.path.relpath(robot_output_dir, PROJECT_ROOT),
        "smpl_motion_file": os.path.relpath(smpl_output_dir, PROJECT_ROOT),
    }


def main() -> None:
    robot_motion_files = list_motion_files(ROBOT_MOTION_DIR)
    smpl_motion_files = list_motion_files(SMPL_MOTION_DIR)

    robot_keys = set(robot_motion_files)
    smpl_keys = set(smpl_motion_files)
    split_universe_keys = sorted(robot_keys & smpl_keys)
    train_keys, test_keys, reserve_keys = make_disjoint_splits(split_universe_keys)

    if set(train_keys) & set(test_keys):
        raise RuntimeError("Train and test splits are not disjoint.")

    train_paths = create_symlink_subset(
        TRAIN_SPLIT_NAME, train_keys, robot_motion_files, smpl_motion_files
    )
    test_paths = create_symlink_subset(
        TEST_SPLIT_NAME, test_keys, robot_motion_files, smpl_motion_files
    )

    train_key_file = os.path.join(
        OUTPUT_SPLIT_DIR, "sonic_direct_finetune_bones_seed_train_debug_10pct_keys.txt"
    )
    test_key_file = os.path.join(
        OUTPUT_SPLIT_DIR, "sonic_direct_finetune_bones_seed_test_10pct_keys.txt"
    )
    summary_file = os.path.join(
        OUTPUT_SPLIT_DIR, "sonic_direct_finetune_bones_seed_split_summary.json"
    )

    write_key_file(train_key_file, train_keys)
    write_key_file(test_key_file, test_keys)
    write_json(
        summary_file,
        {
            "project_root": PROJECT_ROOT,
            "robot_motion_dir": os.path.relpath(ROBOT_MOTION_DIR, PROJECT_ROOT),
            "smpl_motion_dir": os.path.relpath(SMPL_MOTION_DIR, PROJECT_ROOT),
            "output_data_root": os.path.relpath(OUTPUT_DATA_ROOT, PROJECT_ROOT),
            "split_seed": SPLIT_SEED,
            "split_fraction": SPLIT_FRACTION,
            "split_algorithm": "sort by sha256('<split_seed>:<motion_key>'); train is first 10%, test is next 10%",
            "robot_motion_count": len(robot_keys),
            "smpl_motion_count": len(smpl_keys),
            "split_universe_count": len(split_universe_keys),
            "robot_without_smpl_count": len(robot_keys - smpl_keys),
            "smpl_without_robot_count": len(smpl_keys - robot_keys),
            "train_debug_10pct_count": len(train_keys),
            "test_10pct_count": len(test_keys),
            "reserve_count": len(reserve_keys),
            "train_debug_10pct": {
                "key_file": os.path.relpath(train_key_file, PROJECT_ROOT),
                **train_paths,
            },
            "test_10pct": {
                "key_file": os.path.relpath(test_key_file, PROJECT_ROOT),
                **test_paths,
            },
        },
    )

    print(f"Robot motions: {len(robot_keys)}")
    print(f"SMPL motions: {len(smpl_keys)}")
    print(f"Split universe: {len(split_universe_keys)}")
    print(f"{TRAIN_SPLIT_NAME}: {len(train_keys)}")
    print(f"{TEST_SPLIT_NAME}: {len(test_keys)}")
    print(f"Summary: {os.path.relpath(summary_file, PROJECT_ROOT)}")
    print(f"Train motion_file: {train_paths['motion_file']}")
    print(f"Train smpl_motion_file: {train_paths['smpl_motion_file']}")
    print(f"Test motion_file: {test_paths['motion_file']}")
    print(f"Test smpl_motion_file: {test_paths['smpl_motion_file']}")


if __name__ == "__main__":
    main()
