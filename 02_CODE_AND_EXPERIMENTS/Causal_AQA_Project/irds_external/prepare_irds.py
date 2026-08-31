from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter
from sklearn.model_selection import StratifiedGroupKFold

from fms_external.constants import KINECT25_EDGES, TARGET_FRAMES
from fms_external.prepare_fms import resize_sequence


FILE_RE = re.compile(
    r"^(\d+)_(\d+)_(\d+)_(\d+)_([123])_(.+)\.txt$", re.IGNORECASE
)
EXPECTED_ZIP_BYTES = 198_985_485
EXPECTED_ZIP_MD5 = "c243bcdbd1492e4928032e158accdd29"
EXPECTED_FILES = 2589


def md5sum(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_sequence(path: Path) -> tuple[np.ndarray, dict]:
    matrix = np.loadtxt(path, delimiter=",", dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix[None, :]
    if matrix.ndim != 2 or matrix.shape[1] != 75:
        raise ValueError(f"expected T x 75, received {matrix.shape}")
    finite_rows = np.isfinite(matrix).all(axis=1)
    nonzero_rows = np.any(np.abs(matrix) > 1e-12, axis=1)
    keep = finite_rows & nonzero_rows
    removed_frames = int((~keep).sum())
    matrix = matrix[keep]
    if len(matrix) < 16:
        raise ValueError(f"fewer_than_16_valid_frames: {len(matrix)}")
    matrix = savgol_filter(matrix, window_length=5, polyorder=2, axis=0).astype(
        np.float32
    )
    sequence = matrix.reshape(len(matrix), 25, 3)
    sequence = resize_sequence(sequence, TARGET_FRAMES)
    sequence = sequence - sequence[:, 20:21, :]
    lengths = [
        np.linalg.norm(sequence[:, first] - sequence[:, second], axis=-1)
        for first, second in KINECT25_EDGES
    ]
    scale = float(np.mean(np.stack(lengths, axis=0)))
    if not np.isfinite(scale) or scale <= 1e-6:
        raise ValueError(f"invalid_bone_scale: {scale}")
    sequence = (sequence / scale).astype(np.float32)
    if sequence.shape != (TARGET_FRAMES, 25, 3) or not np.isfinite(sequence).all():
        raise ValueError("invalid_normalized_sequence")
    return sequence, {
        "original_frames": int(len(keep)),
        "valid_frames": int(len(matrix)),
        "removed_frames": removed_frames,
        "scale": scale,
    }


def subject_folds(
    subjects: np.ndarray, labels: np.ndarray, seed: int = 2026
) -> list[dict]:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = []
    dummy = np.zeros(len(labels), dtype=np.float32)
    for fold_index, (development, test) in enumerate(
        splitter.split(dummy, labels, groups=subjects)
    ):
        inner = StratifiedGroupKFold(
            n_splits=4, shuffle=True, random_state=seed + fold_index
        )
        inner_train_relative, validation_relative = next(
            inner.split(dummy[development], labels[development], groups=subjects[development])
        )
        train = development[inner_train_relative]
        validation = development[validation_relative]
        folds.append(
            {
                "fold": fold_index,
                "train_subjects": sorted(set(subjects[train].tolist())),
                "validation_subjects": sorted(set(subjects[validation].tolist())),
                "test_subjects": sorted(set(subjects[test].tolist())),
                "train_samples": int(len(train)),
                "validation_samples": int(len(validation)),
                "test_samples": int(len(test)),
                "train_incorrect": int(labels[train].sum()),
                "validation_incorrect": int(labels[validation].sum()),
                "test_incorrect": int(labels[test].sum()),
            }
        )
    return folds


def folds_from_existing(
    folds_path: Path,
    subjects: np.ndarray,
    labels: np.ndarray,
    excluded_subjects: set[str],
) -> list[dict]:
    """Prune excluded subjects from an existing split without re-randomizing it."""
    source_folds = json.loads(folds_path.read_text(encoding="utf-8"))
    retained_subjects = set(subjects.tolist())
    rebuilt = []
    all_test_subjects = []
    for source in source_folds:
        fold = {"fold": int(source["fold"])}
        partitions = {}
        for partition in ("train", "validation", "test"):
            selected = [
                str(subject)
                for subject in source[f"{partition}_subjects"]
                if str(subject) not in excluded_subjects
            ]
            partitions[partition] = set(selected)
            indices = np.flatnonzero(np.isin(subjects, np.asarray(selected)))
            fold[f"{partition}_subjects"] = sorted(selected)
            fold[f"{partition}_samples"] = int(len(indices))
            fold[f"{partition}_incorrect"] = int(labels[indices].sum())
            fold[f"{partition}_correct"] = int((labels[indices] == 0).sum())
            if len(indices) == 0 or len(np.unique(labels[indices])) != 2:
                raise ValueError(
                    f"fold {source['fold']} {partition} lacks a required class"
                )
        if partitions["train"] & partitions["validation"]:
            raise ValueError(f"fold {source['fold']} train/validation subject leakage")
        if partitions["train"] & partitions["test"]:
            raise ValueError(f"fold {source['fold']} train/test subject leakage")
        if partitions["validation"] & partitions["test"]:
            raise ValueError(f"fold {source['fold']} validation/test subject leakage")
        if set().union(*partitions.values()) != retained_subjects:
            raise ValueError(f"fold {source['fold']} does not cover retained subjects")
        all_test_subjects.extend(fold["test_subjects"])
        rebuilt.append(fold)
    if sorted(all_test_subjects) != sorted(retained_subjects):
        raise ValueError("retained subjects must occur in exactly one outer test fold")
    return rebuilt


def prepare(
    raw_dir: Path,
    simplified_dir: Path,
    output_dir: Path,
    exclude_subjects: list[str] | None = None,
    folds_from: Path | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / "SkeletonData.zip"
    archive_md5 = md5sum(archive)
    if archive.stat().st_size != EXPECTED_ZIP_BYTES or archive_md5 != EXPECTED_ZIP_MD5:
        raise ValueError("SkeletonData.zip integrity check failed")

    sequences = []
    labels = []
    subjects = []
    gestures = []
    positions = []
    ledger = []
    rejected = []
    files = sorted(simplified_dir.glob("*.txt"))
    raw_subjects = set()
    for index, path in enumerate(files):
        match = FILE_RE.match(path.name)
        if not match:
            rejected.append({"filename": path.name, "reason": "filename_contract"})
            continue
        subject, session, gesture, repetition, raw_label, position = match.groups()
        raw_subjects.add(subject)
        raw_label = int(raw_label)
        if raw_label == 3:
            rejected.append({"filename": path.name, "reason": "uncertain_label_3"})
            continue
        try:
            sequence, sequence_audit = load_sequence(path)
        except Exception as error:
            rejected.append({"filename": path.name, "reason": str(error)})
            continue
        sequences.append(np.transpose(sequence, (2, 0, 1)))
        labels.append(1 if raw_label == 2 else 0)  # positive class = incorrect
        subjects.append(subject)
        gestures.append(int(gesture))
        positions.append(position.lower())
        ledger.append(
            {
                "sample_index": len(sequences) - 1,
                "filename": path.name,
                "subject": subject,
                "session": session,
                "gesture": int(gesture),
                "repetition": int(repetition),
                "raw_label": raw_label,
                "incorrect_label": labels[-1],
                "position": position,
                **sequence_audit,
            }
        )
        if (index + 1) % 500 == 0:
            print(f"[prepare-irds] parsed {index + 1}/{len(files)}", flush=True)

    sequence_array = np.stack(sequences).astype(np.float32)
    label_array = np.asarray(labels, dtype=np.int64)
    subject_array = np.asarray(subjects, dtype="U16")
    gesture_array = np.asarray(gestures, dtype=np.int64)
    position_array = np.asarray(positions, dtype="U32")
    pre_exclusion_count = int(len(sequence_array))
    excluded_subjects = {str(subject) for subject in (exclude_subjects or [])}
    exclusion_mask = np.isin(subject_array, np.asarray(sorted(excluded_subjects)))
    exclusion_ledger = []
    retained_ledger = []
    for row, excluded in zip(ledger, exclusion_mask.tolist()):
        if excluded:
            exclusion_ledger.append(
                {
                    "original_sample_index": row["sample_index"],
                    "filename": row["filename"],
                    "subject": row["subject"],
                    "reason": "excluded_subject_sensitivity",
                }
            )
        else:
            retained_ledger.append({**row, "sample_index": len(retained_ledger)})
    keep = ~exclusion_mask
    sequence_array = sequence_array[keep]
    label_array = label_array[keep]
    subject_array = subject_array[keep]
    gesture_array = gesture_array[keep]
    position_array = position_array[keep]
    ledger = retained_ledger
    if folds_from is None:
        folds = subject_folds(subject_array, label_array)
    else:
        folds = folds_from_existing(
            folds_from, subject_array, label_array, excluded_subjects
        )
    audit = {
        "archive_bytes": archive.stat().st_size,
        "archive_md5": archive_md5,
        "archive_integrity_ok": True,
        "raw_simplified_files": len(files),
        "raw_subject_ids": len(raw_subjects),
        "pre_exclusion_accepted_sequences": pre_exclusion_count,
        "excluded_subjects": sorted(excluded_subjects),
        "excluded_accepted_sequences": int(exclusion_mask.sum()),
        "accepted_sequences": len(sequence_array),
        "rejected_sequences": len(rejected),
        "uncertain_label_rejections": sum(
            row["reason"] == "uncertain_label_3" for row in rejected
        ),
        "short_or_invalid_rejections": sum(
            row["reason"] != "uncertain_label_3" for row in rejected
        ),
        "accepted_subject_ids": len(np.unique(subject_array)),
        "gestures": len(np.unique(gesture_array)),
        "correct_sequences": int((label_array == 0).sum()),
        "incorrect_sequences": int((label_array == 1).sum()),
        "shape": list(sequence_array.shape),
        "raw_contract_ok": len(files) == EXPECTED_FILES,
        "folds_from": str(folds_from.resolve()) if folds_from else None,
        "fold_assignments_preserved": folds_from is not None,
    }
    np.savez_compressed(
        output_dir / "irds_25j.npz",
        sequences=sequence_array,
        labels=label_array,
        subjects=subject_array,
        gestures=gesture_array,
        positions=position_array,
    )
    with (output_dir / "trial_index.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(ledger[0]))
        writer.writeheader()
        writer.writerows(ledger)
    with (output_dir / "reject_ledger.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "reason"])
        writer.writeheader()
        writer.writerows(rejected)
    with (output_dir / "exclusion_ledger.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["original_sample_index", "filename", "subject", "reason"],
        )
        writer.writeheader()
        writer.writerows(exclusion_ledger)
    with (output_dir / "subject_folds.json").open("w", encoding="utf-8") as handle:
        json.dump(folds, handle, indent=2)
    with (output_dir / "audit.json").open("w", encoding="utf-8") as handle:
        json.dump(audit, handle, indent=2)
    return audit


def main() -> None:
    repository_root = Path(__file__).resolve().parents[3]
    data_root = repository_root / "data" / "IntelliRehabDS"
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=data_root / "raw")
    parser.add_argument(
        "--simplified-dir",
        type=Path,
        default=data_root / "extracted" / "SkeletonData" / "Simplified",
    )
    parser.add_argument("--output-dir", type=Path, default=data_root / "prepared")
    parser.add_argument(
        "--exclude-subject",
        action="append",
        default=[],
        help="Subject identifier to exclude; repeat for multiple subjects.",
    )
    parser.add_argument(
        "--folds-from",
        type=Path,
        default=None,
        help="Existing subject_folds.json whose assignments are pruned, not regenerated.",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(
                args.raw_dir,
                args.simplified_dir,
                args.output_dir,
                exclude_subjects=args.exclude_subject,
                folds_from=args.folds_from,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
