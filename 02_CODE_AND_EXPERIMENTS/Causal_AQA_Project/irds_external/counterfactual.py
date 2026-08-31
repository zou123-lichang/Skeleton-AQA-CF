from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

from fms_external.constants import KINECT25_EDGES
from irds_external.pilot import create_model, selected_logit, sha256sum


METHODS = {
    "ScoreOnly": {"l1": 0.0, "smooth": 0.0, "bone": 0.0},
    "L1+Smooth": {"l1": 0.01, "smooth": 0.5, "bone": 0.0},
    "Full+Bone": {"l1": 0.01, "smooth": 0.5, "bone": 0.5},
}


def temporal_smooth_per_sample(x: torch.Tensor) -> torch.Tensor:
    return (x[:, :, 1:] - x[:, :, :-1]).square().mean(dim=(1, 2, 3))


def bone_deviation_per_sample(cf: torch.Tensor, original: torch.Tensor) -> torch.Tensor:
    cf_tv = cf.permute(0, 2, 3, 1)
    original_tv = original.permute(0, 2, 3, 1)
    differences = []
    for first, second in KINECT25_EDGES:
        cf_length = torch.linalg.vector_norm(
            cf_tv[:, :, first] - cf_tv[:, :, second], dim=-1
        )
        original_length = torch.linalg.vector_norm(
            original_tv[:, :, first] - original_tv[:, :, second], dim=-1
        )
        differences.append((cf_length - original_length).abs().mean(dim=1))
    return torch.stack(differences, dim=1).mean(dim=1)


def derivative_deviation_per_sample(
    cf: torch.Tensor, original: torch.Tensor, order: int
) -> torch.Tensor:
    cf_derivative = cf
    original_derivative = original
    for _ in range(order):
        cf_derivative = torch.diff(cf_derivative, dim=2)
        original_derivative = torch.diff(original_derivative, dim=2)
    return (cf_derivative - original_derivative).abs().mean(dim=(1, 2, 3))


def optimize_batch(
    model: torch.nn.Module,
    original: torch.Tensor,
    gesture: torch.Tensor,
    method: str,
    steps: int,
    learning_rate: float,
    target_probability: float,
) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
    weights = METHODS[method]
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    original = original.detach()
    cf = original.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([cf], lr=learning_rate)
    target_logit = math.log(target_probability / (1.0 - target_probability))
    with torch.no_grad():
        original_probability = torch.sigmoid(selected_logit(model, original, gesture))
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = selected_logit(model, cf, gesture)
        score_loss = torch.relu(logits - target_logit).square().mean()
        loss = score_loss
        if weights["l1"]:
            loss = loss + weights["l1"] * (cf - original).abs().mean()
        if weights["smooth"]:
            loss = loss + weights["smooth"] * temporal_smooth_per_sample(cf).mean()
        if weights["bone"]:
            loss = loss + weights["bone"] * bone_deviation_per_sample(
                cf, original
            ).mean()
        loss.backward()
        if cf.grad is None or not torch.isfinite(cf.grad).all():
            raise RuntimeError("non-finite counterfactual gradient")
        optimizer.step()
    with torch.no_grad():
        probability = torch.sigmoid(selected_logit(model, cf, gesture))
        metrics = {
            "original_probability": original_probability.cpu().numpy(),
            "cf_probability": probability.cpu().numpy(),
            "success": (probability <= target_probability).cpu().numpy(),
            "l1": (cf - original).abs().mean(dim=(1, 2, 3)).cpu().numpy(),
            "smooth": temporal_smooth_per_sample(cf).cpu().numpy(),
            "bone_deviation": bone_deviation_per_sample(cf, original).cpu().numpy(),
            "velocity_deviation": derivative_deviation_per_sample(
                cf, original, 1
            ).cpu().numpy(),
            "acceleration_deviation": derivative_deviation_per_sample(
                cf, original, 2
            ).cpu().numpy(),
            "jerk_deviation": derivative_deviation_per_sample(
                cf, original, 3
            ).cpu().numpy(),
            "finite": torch.isfinite(cf).all(dim=(1, 2, 3)).cpu().numpy(),
        }
    return cf.detach(), metrics


def read_eligible(path: Path, minimum_probability: float) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [
        row
        for row in rows
        if int(row["target_incorrect"]) == 1
        and int(row["predicted_incorrect"]) == 1
        and float(row["probability_incorrect"]) >= minimum_probability
    ]


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict], target_probability: float) -> dict:
    by_method = {}
    for method in METHODS:
        method_rows = [row for row in rows if row["method"] == method]
        by_subject: dict[str, list[float]] = defaultdict(list)
        for row in method_rows:
            by_subject[row["subject"]].append(float(row["success"]))
        subject_rates = {
            subject: float(np.mean(values)) for subject, values in by_subject.items()
        }
        summary = {
            "n": len(method_rows),
            "subjects": len(by_subject),
            "success_rate": float(np.mean([row["success"] for row in method_rows])),
            "successful_subject_rate": float(
                np.mean([rate >= 0.8 for rate in subject_rates.values()])
            ),
            "median_subject_success_rate": float(np.median(list(subject_rates.values()))),
            "original_probability_mean": float(
                np.mean([row["original_probability"] for row in method_rows])
            ),
            "cf_probability_mean": float(
                np.mean([row["cf_probability"] for row in method_rows])
            ),
        }
        for metric in (
            "l1",
            "smooth",
            "bone_deviation",
            "velocity_deviation",
            "acceleration_deviation",
            "jerk_deviation",
        ):
            values = np.asarray([row[metric] for row in method_rows], dtype=np.float64)
            summary[metric + "_mean"] = float(values.mean())
            summary[metric + "_median"] = float(np.median(values))
        by_method[method] = summary
    score_only = by_method["ScoreOnly"]
    full = by_method["Full+Bone"]
    reductions = {}
    for metric in (
        "bone_deviation",
        "velocity_deviation",
        "acceleration_deviation",
        "jerk_deviation",
    ):
        reference = score_only[metric + "_mean"]
        reductions[metric + "_reduction_vs_scoreonly"] = float(
            (reference - full[metric + "_mean"]) / max(reference, 1e-12)
        )
    return {
        "target_probability": target_probability,
        "methods": by_method,
        "full_vs_scoreonly": reductions,
    }


def main() -> None:
    repository_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=Path,
        default=repository_root / "data" / "IntelliRehabDS" / "prepared" / "irds_25j.npz",
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=repository_root
        / "02_CODE_AND_EXPERIMENTS"
        / "formal_experiments"
        / "irds_external_tcn",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repository_root
        / "02_CODE_AND_EXPERIMENTS"
        / "formal_experiments"
        / "irds_external_tcn_counterfactual",
    )
    parser.add_argument("--minimum-probability", type=float, default=0.70)
    parser.add_argument("--target-probability", type=float, default=0.30)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-per-fold", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    loaded = np.load(args.data)
    arrays = {key: loaded[key] for key in loaded.files}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_contract = {
        "data": str(args.data),
        "data_sha256": sha256sum(args.data),
        "experiment_dir": str(args.experiment_dir),
        "checkpoint_sha256": {
            str(fold_index): sha256sum(args.experiment_dir / f"fold_{fold_index}" / "best.pt")
            for fold_index in range(5)
        },
        "minimum_probability": args.minimum_probability,
        "target_probability": args.target_probability,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "max_per_fold": args.max_per_fold,
        "device": str(device),
        "torch": torch.__version__,
    }
    (args.output_dir / "run_contract.json").write_text(
        json.dumps(run_contract, indent=2), encoding="utf-8"
    )
    detail_rows = []
    eligibility = []
    for fold_index in range(5):
        fold_dir = args.experiment_dir / f"fold_{fold_index}"
        eligible = read_eligible(
            fold_dir / "test_predictions.csv", args.minimum_probability
        )
        if args.max_per_fold > 0:
            eligible = eligible[: args.max_per_fold]
        eligibility.extend(eligible)
        if not eligible:
            continue
        checkpoint = torch.load(
            fold_dir / "best.pt", map_location=device, weights_only=False
        )
        model = create_model(str(checkpoint["family"])).to(device)
        model.load_state_dict(checkpoint["model_state"])
        sample_indices = np.asarray(
            [int(row["sample_index"]) for row in eligible], dtype=np.int64
        )
        for start in range(0, len(sample_indices), args.batch_size):
            batch_indices = sample_indices[start : start + args.batch_size]
            original = torch.from_numpy(arrays["sequences"][batch_indices]).to(device)
            gestures = torch.from_numpy(arrays["gestures"][batch_indices]).long().to(device)
            for method in METHODS:
                _, metrics = optimize_batch(
                    model,
                    original,
                    gestures,
                    method,
                    args.steps,
                    args.learning_rate,
                    args.target_probability,
                )
                for local_index, sample_index in enumerate(batch_indices):
                    detail_rows.append(
                        {
                            "fold": fold_index,
                            "sample_index": int(sample_index),
                            "subject": str(arrays["subjects"][sample_index]),
                            "gesture": int(arrays["gestures"][sample_index]),
                            "method": method,
                            **{
                                key: float(value[local_index])
                                for key, value in metrics.items()
                            },
                        }
                    )
            print(
                f"[cf fold {fold_index}] {min(start + args.batch_size, len(sample_indices))}/"
                f"{len(sample_indices)}",
                flush=True,
            )

    if not detail_rows:
        raise RuntimeError("no eligible counterfactual samples")
    if not all(bool(row["finite"]) for row in detail_rows):
        raise RuntimeError("non-finite counterfactual output")
    write_rows(args.output_dir / "counterfactual_detail.csv", detail_rows)
    coverage = {
        "eligible_sequences": len(eligibility),
        "eligible_subjects": len({row["subject"] for row in eligibility}),
        "minimum_probability": args.minimum_probability,
        "selection": "outer-test true incorrect AND predicted incorrect AND probability threshold",
    }
    result = {
        "run_contract": run_contract,
        "coverage": coverage,
        "optimization": {
            "steps": args.steps,
            "learning_rate": args.learning_rate,
            "target_probability": args.target_probability,
            "methods": METHODS,
        },
        "results": summarize(detail_rows, args.target_probability),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
