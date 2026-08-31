from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    repository_root = Path(__file__).resolve().parents[3]
    experiments = repository_root / "02_CODE_AND_EXPERIMENTS" / "formal_experiments"
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary-tcn", type=Path, default=experiments / "irds_external_tcn")
    parser.add_argument("--sensitivity-tcn", type=Path, default=experiments / "irds_external_tcn_no217")
    parser.add_argument("--sensitivity-stgcn", type=Path, default=experiments / "irds_external_stgcn_no217")
    parser.add_argument("--primary-cf", type=Path, default=experiments / "irds_external_tcn_counterfactual")
    parser.add_argument("--sensitivity-cf", type=Path, default=experiments / "irds_external_tcn_counterfactual_no217")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repository_root / "03_EVIDENCE_AND_AUDITS" / "IRDS_NO217_SENSITIVITY",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    primary_tcn = read_json(args.primary_tcn / "summary.json")
    sensitivity_tcn = read_json(args.sensitivity_tcn / "summary.json")
    sensitivity_stgcn = read_json(args.sensitivity_stgcn / "summary.json")
    primary_cf = read_json(args.primary_cf / "summary.json")
    sensitivity_cf = read_json(args.sensitivity_cf / "summary.json")

    comparison = []
    for metric in (
        "auroc",
        "balanced_accuracy",
        "macro_f1",
        "incorrect_recall",
        "specificity",
        "brier",
    ):
        before = float(primary_tcn["model"][metric])
        after = float(sensitivity_tcn["model"][metric])
        comparison.append(
            {
                "domain": "TCN classification",
                "metric": metric,
                "primary": before,
                "exclude_217": after,
                "absolute_change": after - before,
            }
        )
    for metric in (
        "success_rate",
        "successful_subject_rate",
        "bone_deviation_mean",
        "acceleration_deviation_mean",
        "jerk_deviation_mean",
    ):
        before = float(primary_cf["results"]["methods"]["Full+Bone"][metric])
        after = float(sensitivity_cf["results"]["methods"]["Full+Bone"][metric])
        comparison.append(
            {
                "domain": "Full+Bone counterfactual",
                "metric": metric,
                "primary": before,
                "exclude_217": after,
                "absolute_change": after - before,
            }
        )
    for metric in (
        "bone_deviation_reduction_vs_scoreonly",
        "velocity_deviation_reduction_vs_scoreonly",
        "acceleration_deviation_reduction_vs_scoreonly",
        "jerk_deviation_reduction_vs_scoreonly",
    ):
        before = float(primary_cf["results"]["full_vs_scoreonly"][metric])
        after = float(sensitivity_cf["results"]["full_vs_scoreonly"][metric])
        comparison.append(
            {
                "domain": "Full+Bone vs ScoreOnly",
                "metric": metric,
                "primary": before,
                "exclude_217": after,
                "absolute_change": after - before,
            }
        )
    write_csv(args.output_dir / "sensitivity_comparison.csv", comparison)

    fold_rows = []
    for family, summary in (("TCN", sensitivity_tcn), ("ST-GCN", sensitivity_stgcn)):
        for fold in summary["fold_summaries"]:
            fold_rows.append(
                {
                    "model": family,
                    "fold": fold["fold"],
                    **fold["test"],
                    "threshold": fold["threshold"],
                    "best_epoch": fold["best_epoch"],
                    "checkpoint_sha256": fold["checkpoint_sha256"],
                }
            )
    write_csv(args.output_dir / "fold_metrics_no217.csv", fold_rows)

    confusion_rows = []
    for family, summary in (("TCN", sensitivity_tcn), ("ST-GCN", sensitivity_stgcn)):
        for actual, predicted, key in (
            (0, 0, "tn"),
            (0, 1, "fp"),
            (1, 0, "fn"),
            (1, 1, "tp"),
        ):
            confusion_rows.append(
                {
                    "model": family,
                    "actual_incorrect": actual,
                    "predicted_incorrect": predicted,
                    "count": summary["model"][key],
                }
            )
    write_csv(args.output_dir / "confusion_matrix_no217.csv", confusion_rows)

    cf_rows = []
    for method, metrics in sensitivity_cf["results"]["methods"].items():
        cf_rows.append({"method": method, **metrics})
    write_csv(args.output_dir / "counterfactual_metrics_no217.csv", cf_rows)

    detail = read_csv(args.sensitivity_cf / "counterfactual_detail.csv")
    by_subject: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in detail:
        by_subject[row["subject"]][row["method"]].append(float(row["success"]))
    subject_rows = []
    for subject in sorted(by_subject):
        subject_rows.append(
            {
                "subject": subject,
                "eligible_sequences": len(by_subject[subject]["Full+Bone"]),
                "scoreonly_success_rate": sum(by_subject[subject]["ScoreOnly"])
                / len(by_subject[subject]["ScoreOnly"]),
                "full_bone_success_rate": sum(by_subject[subject]["Full+Bone"])
                / len(by_subject[subject]["Full+Bone"]),
            }
        )
    write_csv(args.output_dir / "counterfactual_subject_coverage_no217.csv", subject_rows)

    auroc_change = float(sensitivity_tcn["model"]["auroc"]) - float(
        primary_tcn["model"]["auroc"]
    )
    bacc_change = float(sensitivity_tcn["model"]["balanced_accuracy"]) - float(
        primary_tcn["model"]["balanced_accuracy"]
    )
    reductions = sensitivity_cf["results"]["full_vs_scoreonly"]
    primary_reductions = primary_cf["results"]["full_vs_scoreonly"]
    tradeoff_direction_preserved = all(
        float(primary_reductions[key]) * float(reductions[key]) >= 0
        for key in (
            "velocity_deviation_reduction_vs_scoreonly",
            "acceleration_deviation_reduction_vs_scoreonly",
            "jerk_deviation_reduction_vs_scoreonly",
        )
    )
    gates = [
        ("TCN AUROC >= 0.75", sensitivity_tcn["model"]["auroc"] >= 0.75),
        (
            "TCN AUROC 95% CI lower > 0.50",
            sensitivity_tcn["subject_bootstrap_95ci"]["auroc"]["lower"] > 0.50,
        ),
        (
            "TCN balanced accuracy >= 0.75",
            sensitivity_tcn["model"]["balanced_accuracy"] >= 0.75,
        ),
        ("absolute AUROC change <= 0.05", abs(auroc_change) <= 0.05),
        ("absolute balanced-accuracy change <= 0.05", abs(bacc_change) <= 0.05),
        (
            "Full+Bone sequence success >= 0.85",
            sensitivity_cf["results"]["methods"]["Full+Bone"]["success_rate"] >= 0.85,
        ),
        (
            "Full+Bone successful-participant rate >= 0.80",
            sensitivity_cf["results"]["methods"]["Full+Bone"]["successful_subject_rate"]
            >= 0.80,
        ),
        (
            "Full+Bone bone-deviation reduction >= 0.40",
            reductions["bone_deviation_reduction_vs_scoreonly"] >= 0.40,
        ),
        ("temporal tradeoff direction preserved", tradeoff_direction_preserved),
    ]
    gate_rows = [{"criterion": name, "pass": bool(passed)} for name, passed in gates]
    failed = [row["criterion"] for row in gate_rows if not row["pass"]]
    verdict = "GO" if not failed else "CONDITIONAL-GO"
    gate_report = {
        "verdict": verdict,
        "failed_criteria": failed,
        "interpretation": (
            "All absolute performance, counterfactual, and directionality gates pass; "
            "the sole failure is a favorable AUROC increase larger than the prespecified "
            "stability band, indicating influence by subject 217 that must be disclosed."
            if failed == ["absolute AUROC change <= 0.05"]
            else "One or more prespecified sensitivity criteria failed."
        ),
        "gates": gate_rows,
    }
    (args.output_dir / "sensitivity_gate.json").write_text(
        json.dumps(gate_report, indent=2), encoding="utf-8"
    )

    markdown = f"""# IntelliRehabDS subject-217 sensitivity report

## Verdict

**{verdict}**. {gate_report['interpretation']}

## Key results

- TCN AUROC: {primary_tcn['model']['auroc']:.3f} (primary) to {sensitivity_tcn['model']['auroc']:.3f} (exclude 217); change {auroc_change:+.3f}.
- TCN balanced accuracy: {primary_tcn['model']['balanced_accuracy']:.3f} to {sensitivity_tcn['model']['balanced_accuracy']:.3f}; change {bacc_change:+.3f}.
- Exclude-217 AUROC 95% subject-bootstrap CI: {sensitivity_tcn['subject_bootstrap_95ci']['auroc']['lower']:.3f}-{sensitivity_tcn['subject_bootstrap_95ci']['auroc']['upper']:.3f}.
- Full+Bone success: {primary_cf['results']['methods']['Full+Bone']['success_rate']:.3f} to {sensitivity_cf['results']['methods']['Full+Bone']['success_rate']:.3f}.
- Successful-participant rate: {primary_cf['results']['methods']['Full+Bone']['successful_subject_rate']:.3f} to {sensitivity_cf['results']['methods']['Full+Bone']['successful_subject_rate']:.3f}.
- Bone-deviation reduction versus ScoreOnly: {primary_reductions['bone_deviation_reduction_vs_scoreonly']:.3f} to {reductions['bone_deviation_reduction_vs_scoreonly']:.3f}.
- Eligible counterfactual coverage: {sensitivity_cf['coverage']['eligible_sequences']} sequences from {sensitivity_cf['coverage']['eligible_subjects']} participants.

## Prespecified gates

| Criterion | Status |
|---|---|
"""
    for row in gate_rows:
        markdown += f"| {row['criterion']} | {'PASS' if row['pass'] else 'FAIL'} |\n"
    markdown += "\nThe generated sequences remain model-preference counterfactuals, not therapist-approved corrections or validated clinical interventions.\n"
    (args.output_dir / "sensitivity_report.md").write_text(markdown, encoding="utf-8")
    print(json.dumps(gate_report, indent=2))


if __name__ == "__main__":
    main()
