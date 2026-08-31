# IntelliRehabDS subject-217 sensitivity report

## Verdict

**CONDITIONAL-GO**. All absolute performance, counterfactual, and directionality gates pass; the sole failure is a favorable AUROC increase larger than the prespecified stability band, indicating influence by subject 217 that must be disclosed.

## Key results

- TCN AUROC: 0.807 (primary) to 0.896 (exclude 217); change +0.089.
- TCN balanced accuracy: 0.803 to 0.836; change +0.034.
- Exclude-217 AUROC 95% subject-bootstrap CI: 0.823-0.940.
- Full+Bone success: 0.910 to 0.993.
- Successful-participant rate: 0.875 to 1.000.
- Bone-deviation reduction versus ScoreOnly: 0.541 to 0.553.
- Eligible counterfactual coverage: 272 sequences from 14 participants.

## Prespecified gates

| Criterion | Status |
|---|---|
| TCN AUROC >= 0.75 | PASS |
| TCN AUROC 95% CI lower > 0.50 | PASS |
| TCN balanced accuracy >= 0.75 | PASS |
| absolute AUROC change <= 0.05 | FAIL |
| absolute balanced-accuracy change <= 0.05 | PASS |
| Full+Bone sequence success >= 0.85 | PASS |
| Full+Bone successful-participant rate >= 0.80 | PASS |
| Full+Bone bone-deviation reduction >= 0.40 | PASS |
| temporal tradeoff direction preserved | PASS |

The generated sequences remain model-preference counterfactuals, not therapist-approved corrections or validated clinical interventions.
