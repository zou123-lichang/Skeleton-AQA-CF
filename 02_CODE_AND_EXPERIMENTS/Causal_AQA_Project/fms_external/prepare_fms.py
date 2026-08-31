from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .constants import (
    AZURE32_TO_KINECT25,
    EXPECTED_EPISODES,
    EXPECTED_MOVEMENTS,
    EXPECTED_RAW,
    EXPECTED_SUBJECTS,
    KINECT25_EDGES,
    MAX_MISSING_RATE,
    TARGET_FRAMES,
)


FILE_RE = re.compile(
    r"^front_(s\d+)_(m\d+)_(\d{14})_(e\d+)\.json$", re.IGNORECASE
)


def md5sum(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resize_sequence(sequence: np.ndarray, target_frames: int) -> np.ndarray:
    """Linear temporal interpolation for an array shaped (T, V, 3)."""
    if sequence.shape[0] == target_frames:
        return sequence.astype(np.float32, copy=False)
    old_t = np.linspace(0.0, 1.0, sequence.shape[0])
    new_t = np.linspace(0.0, 1.0, target_frames)
    flat = sequence.reshape(sequence.shape[0], -1)
    out = np.empty((target_frames, flat.shape[1]), dtype=np.float32)
    for column in range(flat.shape[1]):
        out[:, column] = np.interp(new_t, old_t, flat[:, column])
    return out.reshape(target_frames, sequence.shape[1], sequence.shape[2])


def interpolate_missing_frames(sequence: np.ndarray) -> tuple[np.ndarray, int]:
    """Interpolate explicitly missing/no-body frames and return their count."""
    missing = ~np.isfinite(sequence).all(axis=(1, 2))
    n_missing = int(missing.sum())
    if n_missing == 0:
        return sequence, 0
    valid = ~missing
    if int(valid.sum()) == 0:
        raise ValueError("episode contains no valid skeleton frame")
    times = np.arange(sequence.shape[0], dtype=np.float64)
    flat = sequence.reshape(sequence.shape[0], -1)
    valid_times = times[valid]
    for column in range(flat.shape[1]):
        flat[missing, column] = np.interp(
            times[missing], valid_times, flat[valid, column]
        )
    return flat.reshape(sequence.shape), n_missing


def normalize_kinect25(sequence: np.ndarray) -> tuple[np.ndarray, float]:
    """Match the existing KIMORE contract: resize, pelvis-center, bone-scale."""
    sequence = resize_sequence(sequence, TARGET_FRAMES)
    sequence = sequence - sequence[:, 20:21, :]
    lengths = []
    for first, second in KINECT25_EDGES:
        lengths.append(
            np.linalg.norm(sequence[:, first] - sequence[:, second], axis=-1)
        )
    scale = float(np.mean(np.stack(lengths, axis=0)))
    if not np.isfinite(scale) or scale <= 1e-6:
        raise ValueError(f"invalid mean bone length: {scale}")
    return (sequence / scale).astype(np.float32), scale


def load_episode(path: Path) -> tuple[np.ndarray, dict[str, float | int]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    frames = payload.get("frames", [])
    declared_total = int(payload.get("total_frames", len(frames)))
    if declared_total != len(frames) or not frames:
        raise ValueError(
            f"frame-count mismatch declared={declared_total}, parsed={len(frames)}"
        )
    xyz32 = np.full((len(frames), 32, 3), np.nan, dtype=np.float32)
    for frame_index, frame in enumerate(frames):
        bodies = frame.get("bodies") or []
        if not bodies:
            continue
        joints = np.asarray(bodies[0].get("joint_positions"), dtype=np.float32)
        if joints.shape != (32, 3):
            continue
        xyz32[frame_index] = joints
    missing_frames = int((~np.isfinite(xyz32).all(axis=(1, 2))).sum())
    missing_rate = missing_frames / len(frames)
    if missing_rate > MAX_MISSING_RATE:
        raise ValueError(
            f"missing_rate_gt_{MAX_MISSING_RATE:.2f}: {missing_frames}/{len(frames)}"
        )
    xyz32, missing_frames = interpolate_missing_frames(xyz32)
    xyz25 = xyz32[:, AZURE32_TO_KINECT25, :]
    xyz25, scale_mm = normalize_kinect25(xyz25)
    if xyz25.shape != (TARGET_FRAMES, 25, 3) or not np.isfinite(xyz25).all():
        raise ValueError("normalized sequence is not finite (100,25,3)")
    return xyz25, {
        "n_frames": len(frames),
        "missing_frames": missing_frames,
        "missing_rate": missing_rate,
        "scale_mm": scale_mm,
    }


def score_rows(score_path: Path) -> tuple[dict[tuple[str, str, str], list[int]], list[str]]:
    with score_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    scores: dict[tuple[str, str, str], list[int]] = {}
    for subject, movements in payload.items():
        for movement, episodes in movements.items():
            for episode, values in episodes.items():
                values = [int(value) for value in values]
                if len(values) != 3 or any(value < 0 or value > 3 for value in values):
                    raise ValueError(f"invalid expert scores for {(subject, movement, episode)}")
                scores[(subject, movement, episode)] = values
    return scores, sorted(payload)


def make_subject_folds(subjects: list[str], seed: int = 2026, n_splits: int = 5) -> list[dict]:
    rng = np.random.default_rng(seed)
    shuffled = np.asarray(sorted(subjects), dtype="U8")
    rng.shuffle(shuffled)
    test_chunks = np.array_split(shuffled, n_splits)
    folds = []
    for fold_index, test_subjects in enumerate(test_chunks):
        remaining = np.asarray(
            [subject for subject in shuffled if subject not in set(test_subjects)],
            dtype="U8",
        )
        validation_size = max(1, int(round(0.2 * len(remaining))))
        validation_subjects = remaining[:validation_size]
        train_subjects = remaining[validation_size:]
        folds.append(
            {
                "fold": fold_index,
                "train_subjects": train_subjects.tolist(),
                "validation_subjects": validation_subjects.tolist(),
                "test_subjects": test_subjects.tolist(),
            }
        )
    return folds


def prepare(raw_dir: Path, skeleton_dir: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    hash_audit = {}
    for filename, expected in EXPECTED_RAW.items():
        path = raw_dir / filename
        actual_size = path.stat().st_size
        actual_md5 = md5sum(path)
        hash_audit[filename] = {
            "bytes": actual_size,
            "md5": actual_md5,
            "bytes_ok": actual_size == expected["bytes"],
            "md5_ok": actual_md5 == expected["md5"],
        }
        if not hash_audit[filename]["bytes_ok"] or not hash_audit[filename]["md5_ok"]:
            raise ValueError(f"raw-file integrity check failed: {filename}")

    scores, subjects = score_rows(raw_dir / "Experts_score.json")
    skeleton_files = sorted(skeleton_dir.glob("front_*.json"))
    sequences = []
    labels = []
    movement_indices = []
    subject_values = []
    movement_values = []
    episode_values = []
    accepted_keys = set()
    ledger_rows = []
    rejected_rows = []

    for index, path in enumerate(skeleton_files):
        match = FILE_RE.match(path.name)
        if not match:
            rejected_rows.append({"filename": path.name, "reason": "filename_contract"})
            continue
        subject, movement, _, episode = match.groups()
        key = (subject, movement, episode)
        if key not in scores:
            rejected_rows.append({"filename": path.name, "reason": "missing_score"})
            continue
        try:
            sequence, episode_audit = load_episode(path)
        except Exception as error:
            rejected_rows.append({"filename": path.name, "reason": str(error)})
            continue
        expert_scores = scores[key]
        score_mean = float(np.mean(expert_scores))
        sequences.append(np.transpose(sequence, (2, 0, 1)))
        labels.append(score_mean)
        movement_indices.append(int(movement[1:]) - 1)
        subject_values.append(subject)
        movement_values.append(movement)
        episode_values.append(episode)
        accepted_keys.add(key)
        ledger_rows.append(
            {
                "sample_index": len(sequences) - 1,
                "filename": path.name,
                "subject": subject,
                "movement": movement,
                "episode": episode,
                "expert_1": expert_scores[0],
                "expert_2": expert_scores[1],
                "expert_3": expert_scores[2],
                "score_mean": score_mean,
                **episode_audit,
            }
        )
        if (index + 1) % 200 == 0:
            print(f"[prepare] parsed {index + 1}/{len(skeleton_files)} files", flush=True)

    unmatched_scores = sorted(set(scores) - accepted_keys)
    audit = {
        "raw_files": hash_audit,
        "skeleton_files": len(skeleton_files),
        "score_records": len(scores),
        "accepted_episodes": len(sequences),
        "rejected_episodes": len(rejected_rows),
        "unmatched_score_records": len(unmatched_scores),
        "subjects": len(set(subject_values)),
        "movements": len(set(movement_values)),
        "episodes_with_interpolated_frames": sum(
            int(row["missing_frames"] > 0) for row in ledger_rows
        ),
        "interpolated_frames": sum(int(row["missing_frames"]) for row in ledger_rows),
        "max_missing_rate": max(float(row["missing_rate"]) for row in ledger_rows),
        "shape": [len(sequences), 3, TARGET_FRAMES, 25],
    }
    raw_contract_ok = (
        audit["skeleton_files"] == EXPECTED_EPISODES
        and audit["score_records"] == EXPECTED_EPISODES
        and audit["subjects"] == EXPECTED_SUBJECTS
        and audit["movements"] == EXPECTED_MOVEMENTS
    )
    prepared_contract_ok = (
        raw_contract_ok
        and audit["accepted_episodes"] + audit["rejected_episodes"] == EXPECTED_EPISODES
        and audit["unmatched_score_records"] == audit["rejected_episodes"]
    )
    audit["raw_contract_ok"] = raw_contract_ok
    audit["prepared_contract_ok"] = prepared_contract_ok
    audit["max_allowed_missing_rate"] = MAX_MISSING_RATE
    with (output_dir / "reject_ledger.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "reason"])
        writer.writeheader()
        writer.writerows(rejected_rows)
    with (output_dir / "audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)
    if not prepared_contract_ok:
        raise ValueError(f"FMS data contract failed: {audit}")

    np.savez_compressed(
        output_dir / "fms_front_25j.npz",
        sequences=np.stack(sequences).astype(np.float32),
        labels=np.asarray(labels, dtype=np.float32),
        movement_indices=np.asarray(movement_indices, dtype=np.int64),
        subjects=np.asarray(subject_values, dtype="U8"),
        movements=np.asarray(movement_values, dtype="U8"),
        episodes=np.asarray(episode_values, dtype="U8"),
    )
    with (output_dir / "trial_index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ledger_rows[0]))
        writer.writeheader()
        writer.writerows(ledger_rows)
    with (output_dir / "subject_folds.json").open("w", encoding="utf-8") as handle:
        json.dump(make_subject_folds(subjects), handle, indent=2)
    return audit


def main() -> None:
    repository_root = Path(__file__).resolve().parents[3]
    default_data = repository_root / "data" / "FMS_AzureKinect"
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=default_data / "raw")
    parser.add_argument(
        "--skeleton-dir",
        type=Path,
        default=default_data / "extracted" / "Skeleton data" / "Front",
    )
    parser.add_argument("--output-dir", type=Path, default=default_data / "prepared")
    args = parser.parse_args()
    audit = prepare(args.raw_dir, args.skeleton_dir, args.output_dir)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
