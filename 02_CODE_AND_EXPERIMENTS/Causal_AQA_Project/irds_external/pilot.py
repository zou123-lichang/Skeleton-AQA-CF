from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

from models.st_gcn import Model
from models.tcn_scorer import ResidualTCNBlock


def sha256sum(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MultiHeadResidualTCNClassifier(nn.Module):
    def __init__(self, channels: int = 64, dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(75, channels, kernel_size=1),
            nn.GroupNorm(8, channels),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            ResidualTCNBlock(channels, dilation, dropout)
            for dilation in (1, 2, 4, 8, 16)
        )
        self.classifier = nn.Sequential(
            nn.Linear(2 * channels, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 9),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        sequence = inputs.permute(0, 1, 3, 2).contiguous().flatten(1, 2)
        features = self.stem(sequence)
        for block in self.blocks:
            features = block(features)
        pooled = torch.cat(
            (
                features.mean(dim=2),
                torch.sqrt(features.var(dim=2, unbiased=False).clamp_min(1e-8)),
            ),
            dim=1,
        )
        return self.classifier(pooled)


def create_model(family: str) -> nn.Module:
    if family == "stgcn":
        return Model(
            in_channels=3,
            num_class=9,
            graph_args={"layout": "kinect25", "strategy": "spatial"},
            use_temporal_attention=False,
        )
    if family == "tcn":
        return MultiHeadResidualTCNClassifier()
    raise ValueError(f"unknown model family: {family}")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class IRDSEpisodeDataset(Dataset):
    def __init__(self, arrays: dict[str, np.ndarray], indices: np.ndarray):
        self.arrays = arrays
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        index = int(self.indices[item])
        return (
            torch.from_numpy(self.arrays["sequences"][index]),
            torch.tensor(float(self.arrays["labels"][index]), dtype=torch.float32),
            torch.tensor(int(self.arrays["gestures"][index]), dtype=torch.long),
            torch.tensor(index, dtype=torch.long),
        )


def selected_logit(model: nn.Module, x: torch.Tensor, gesture: torch.Tensor) -> torch.Tensor:
    return model(x).gather(1, gesture[:, None]).squeeze(1)


def indices_for_subjects(subjects: np.ndarray, selected: list[str]) -> np.ndarray:
    return np.flatnonzero(np.isin(subjects, np.asarray(selected)))


@torch.no_grad()
def prediction_rows(
    model: nn.Module,
    loader: DataLoader,
    arrays: dict[str, np.ndarray],
    device: torch.device,
) -> list[dict]:
    model.eval()
    rows = []
    for x, y, gesture, sample_index in loader:
        logits = selected_logit(model, x.to(device), gesture.to(device))
        probabilities = torch.sigmoid(logits).cpu().numpy()
        for probability, target, gesture_index, index in zip(
            probabilities, y.numpy(), gesture.numpy(), sample_index.numpy()
        ):
            index = int(index)
            rows.append(
                {
                    "sample_index": index,
                    "subject": str(arrays["subjects"][index]),
                    "gesture": int(gesture_index),
                    "position": str(arrays["positions"][index]),
                    "target_incorrect": int(target),
                    "probability_incorrect": float(probability),
                }
            )
    return rows


def prevalence_rows(
    arrays: dict[str, np.ndarray], train_indices: np.ndarray, target_indices: np.ndarray
) -> list[dict]:
    train_labels = arrays["labels"][train_indices]
    train_gestures = arrays["gestures"][train_indices]
    prevalences = {
        gesture: float(np.mean(train_labels[train_gestures == gesture]))
        for gesture in range(9)
    }
    return [
        {
            "sample_index": int(index),
            "subject": str(arrays["subjects"][index]),
            "gesture": int(arrays["gestures"][index]),
            "position": str(arrays["positions"][index]),
            "target_incorrect": int(arrays["labels"][index]),
            "probability_incorrect": prevalences[int(arrays["gestures"][index])],
        }
        for index in target_indices
    ]


def choose_threshold(rows: list[dict]) -> float:
    targets = np.asarray([row["target_incorrect"] for row in rows], dtype=np.int64)
    probabilities = np.asarray(
        [row["probability_incorrect"] for row in rows], dtype=np.float64
    )
    candidates = np.unique(np.r_[0.05, np.linspace(0.1, 0.9, 81), probabilities])
    scores = [balanced_accuracy_score(targets, probabilities >= value) for value in candidates]
    best = np.flatnonzero(np.isclose(scores, np.max(scores)))
    return float(candidates[best[len(best) // 2]])


def attach_decisions(rows: list[dict], threshold: float) -> list[dict]:
    return [
        {
            **row,
            "threshold": threshold,
            "predicted_incorrect": int(row["probability_incorrect"] >= threshold),
        }
        for row in rows
    ]


def classification_metrics(rows: list[dict]) -> dict[str, float | int]:
    targets = np.asarray([row["target_incorrect"] for row in rows], dtype=np.int64)
    probabilities = np.asarray(
        [row["probability_incorrect"] for row in rows], dtype=np.float64
    )
    predictions = np.asarray([row["predicted_incorrect"] for row in rows], dtype=np.int64)
    tn, fp, fn, tp = confusion_matrix(targets, predictions, labels=[0, 1]).ravel()
    return {
        "n": int(len(rows)),
        "subjects": len({row["subject"] for row in rows}),
        "incorrect": int(targets.sum()),
        "auroc": float(roc_auc_score(targets, probabilities)),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro")),
        "incorrect_recall": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "brier": float(brier_score_loss(targets, probabilities)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def subject_bootstrap(rows: list[dict], repetitions: int, seed: int) -> dict:
    by_subject: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_subject[row["subject"]].append(row)
    subjects = sorted(by_subject)
    rng = np.random.default_rng(seed)
    values = defaultdict(list)
    for _ in range(repetitions):
        sampled = rng.choice(subjects, size=len(subjects), replace=True)
        bootstrap_rows = []
        for subject in sampled:
            bootstrap_rows.extend(by_subject[str(subject)])
        try:
            metrics = classification_metrics(bootstrap_rows)
        except ValueError:
            continue
        for key in (
            "auroc",
            "balanced_accuracy",
            "macro_f1",
            "incorrect_recall",
            "specificity",
            "brier",
        ):
            values[key].append(float(metrics[key]))
    return {
        key: {
            "lower": float(np.quantile(metric_values, 0.025)),
            "upper": float(np.quantile(metric_values, 0.975)),
        }
        for key, metric_values in values.items()
    }


def train_fold(
    arrays: dict[str, np.ndarray],
    fold: dict,
    output_dir: Path,
    family: str,
    device: torch.device,
    seed: int,
    epochs: int,
    patience: int,
    batch_size: int,
) -> tuple[dict, list[dict], list[dict]]:
    fold_index = int(fold["fold"])
    set_seed(seed + fold_index)
    train_indices = indices_for_subjects(arrays["subjects"], fold["train_subjects"])
    validation_indices = indices_for_subjects(
        arrays["subjects"], fold["validation_subjects"]
    )
    test_indices = indices_for_subjects(arrays["subjects"], fold["test_subjects"])
    train_loader = DataLoader(
        IRDSEpisodeDataset(arrays, train_indices), batch_size=batch_size, shuffle=True
    )
    validation_loader = DataLoader(
        IRDSEpisodeDataset(arrays, validation_indices), batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        IRDSEpisodeDataset(arrays, test_indices), batch_size=batch_size, shuffle=False
    )
    model = create_model(family).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_labels = arrays["labels"][train_indices]
    positive_weight = float((train_labels == 0).sum() / max((train_labels == 1).sum(), 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, device=device))
    fold_dir = output_dir / f"fold_{fold_index}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = fold_dir / "best.pt"
    best_auroc = -math.inf
    best_epoch = 0
    stale = 0
    epochs_rows = []

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y, gesture, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = selected_logit(model, x.to(device), gesture.to(device))
            loss = criterion(logits, y.to(device))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        validation_raw = prediction_rows(model, validation_loader, arrays, device)
        validation_threshold = choose_threshold(validation_raw)
        validation_rows = attach_decisions(validation_raw, validation_threshold)
        validation_metrics = classification_metrics(validation_rows)
        epochs_rows.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "validation_auroc": validation_metrics["auroc"],
                "validation_balanced_accuracy": validation_metrics["balanced_accuracy"],
                "validation_threshold": validation_threshold,
            }
        )
        if float(validation_metrics["auroc"]) > best_auroc + 1e-5:
            best_auroc = float(validation_metrics["auroc"])
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "family": family,
                    "fold": fold,
                    "seed": seed,
                    "epoch": epoch,
                    "threshold": validation_threshold,
                    "validation_metrics": validation_metrics,
                    "positive_weight": positive_weight,
                },
                checkpoint_path,
            )
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"[{family} fold {fold_index}] epoch={epoch:03d} "
                f"loss={np.mean(losses):.4f} val_auc={validation_metrics['auroc']:.4f} "
                f"val_bacc={validation_metrics['balanced_accuracy']:.4f}",
                flush=True,
            )
        if stale >= patience:
            break

    write_rows(fold_dir / "epochs.csv", epochs_rows)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test_rows = attach_decisions(
        prediction_rows(model, test_loader, arrays, device), checkpoint["threshold"]
    )
    baseline_validation_raw = prevalence_rows(arrays, train_indices, validation_indices)
    baseline_threshold = choose_threshold(baseline_validation_raw)
    baseline_rows = attach_decisions(
        prevalence_rows(arrays, train_indices, test_indices), baseline_threshold
    )
    test_metrics = classification_metrics(test_rows)
    baseline_metrics = classification_metrics(baseline_rows)
    write_rows(fold_dir / "test_predictions.csv", test_rows)
    write_rows(fold_dir / "baseline_predictions.csv", baseline_rows)
    summary = {
        "fold": fold_index,
        "family": family,
        "best_epoch": best_epoch,
        "best_validation_auroc": best_auroc,
        "threshold": checkpoint["threshold"],
        "positive_weight": positive_weight,
        "test": test_metrics,
        "gesture_prevalence_baseline": baseline_metrics,
        "checkpoint_sha256": sha256sum(checkpoint_path),
    }
    with (fold_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(f"[{family} fold {fold_index}] test={json.dumps(test_metrics)}", flush=True)
    return summary, test_rows, baseline_rows


def main() -> None:
    repository_root = Path(__file__).resolve().parents[3]
    data_root = repository_root / "data" / "IntelliRehabDS" / "prepared"
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=data_root / "irds_25j.npz")
    parser.add_argument("--folds-file", type=Path, default=data_root / "subject_folds.json")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repository_root
        / "02_CODE_AND_EXPERIMENTS"
        / "formal_experiments"
        / "irds_external_pilot",
    )
    parser.add_argument("--model", choices=("stgcn", "tcn"), default="stgcn")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--folds", type=str, default="0,1,2,3,4")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    loaded = np.load(args.data)
    arrays = {key: loaded[key] for key in loaded.files}
    folds = json.loads(args.folds_file.read_text(encoding="utf-8"))
    selected_folds = {int(value) for value in args.folds.split(",") if value.strip()}
    folds = [fold for fold in folds if int(fold["fold"]) in selected_folds]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    contract = {
        "data": str(args.data),
        "data_sha256": sha256sum(args.data),
        "folds_file": str(args.folds_file),
        "folds_sha256": sha256sum(args.folds_file),
        "shape": list(arrays["sequences"].shape),
        "subjects": int(len(np.unique(arrays["subjects"]))),
        "gestures": int(len(np.unique(arrays["gestures"]))),
        "incorrect": int(arrays["labels"].sum()),
        "model": args.model,
        "folds": sorted(selected_folds),
        "seed": args.seed,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "bootstrap_repetitions": args.bootstrap,
        "device": str(device),
        "torch": torch.__version__,
    }
    (args.output_dir / "run_contract.json").write_text(
        json.dumps(contract, indent=2), encoding="utf-8"
    )
    summaries = []
    all_rows = []
    all_baseline_rows = []
    for fold in folds:
        summary, rows, baseline_rows = train_fold(
            arrays,
            fold,
            args.output_dir,
            args.model,
            device,
            args.seed,
            args.epochs,
            args.patience,
            args.batch_size,
        )
        summaries.append(summary)
        all_rows.extend(rows)
        all_baseline_rows.extend(baseline_rows)
    combined = {
        "run_contract": contract,
        "model": classification_metrics(all_rows),
        "gesture_prevalence_baseline": classification_metrics(all_baseline_rows),
        "subject_bootstrap_95ci": subject_bootstrap(all_rows, args.bootstrap, args.seed),
        "fold_summaries": summaries,
    }
    write_rows(args.output_dir / "all_test_predictions.csv", all_rows)
    write_rows(args.output_dir / "all_baseline_predictions.csv", all_baseline_rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(combined, indent=2), encoding="utf-8"
    )
    print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
