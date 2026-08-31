# JSR submission reproducibility snapshot (2026-08-31)

This snapshot accompanies the Original Research manuscript **Constrained
Counterfactual Motion Proposals for Skeleton-Based Rehabilitation Exercise
Assessment**. It extends the repository's KIMORE score-to-motion experiments
with a participant-disjoint, cross-dataset and cross-task analysis on
IntelliRehabDS and a prespecified sensitivity analysis excluding partial
participant 217.

## Interpretation boundary

The released code identifies and modifies model-preferred movement patterns.
Generated sequences are not therapist-approved corrections, clinical
interventions, injury-risk predictions, or evidence of improved outcomes.

## Public-data boundary

Raw or processed skeleton arrays, model checkpoints, and manuscript files are
not redistributed here. Obtain IntelliRehabDS from its public Zenodo record:
https://doi.org/10.5281/zenodo.4610859. The preprocessing code verifies the
released `SkeletonData.zip` against MD5
`c243bcdbd1492e4928032e158accdd29` and size `198985485` bytes.

The repository contains only code; fold definitions; rejection/exclusion and
trial ledgers; per-fold/per-sequence predictions; aggregate counterfactual
metrics; run contracts; checkpoint hashes; environment records; and the
prespecified sensitivity decision.

## Frozen analysis layout

```text
02_CODE_AND_EXPERIMENTS/Causal_AQA_Project/
  irds_external/       preprocessing, classifiers, counterfactuals, gate report
  fms_external/        shared Kinect25 constants and interpolation
  models/              exact ST-GCN and TCN definitions
  tests/               IntelliRehabDS leakage and counterfactual tests
02_CODE_AND_EXPERIMENTS/formal_experiments/
  irds_external_*      retained predictions, summaries, and run contracts
03_EVIDENCE_AND_AUDITS/
  IRDS_NO217_SENSITIVITY/  manuscript-facing sensitivity tables
data/IntelliRehabDS/
  prepared*/           manifests and fixed folds only; no skeleton arrays
```

## Reproduction

From `02_CODE_AND_EXPERIMENTS/Causal_AQA_Project`, after extracting the public
dataset into `data/IntelliRehabDS/extracted/SkeletonData/Simplified`:

```bash
python -m irds_external.prepare_irds \
  --raw-dir ../../data/IntelliRehabDS/raw \
  --simplified-dir ../../data/IntelliRehabDS/extracted/SkeletonData/Simplified \
  --output-dir ../../data/IntelliRehabDS/prepared

python -m irds_external.prepare_irds \
  --raw-dir ../../data/IntelliRehabDS/raw \
  --simplified-dir ../../data/IntelliRehabDS/extracted/SkeletonData/Simplified \
  --output-dir ../../data/IntelliRehabDS/prepared_no217 \
  --exclude-subject 217 \
  --folds-from ../../data/IntelliRehabDS/prepared/subject_folds.json

python -m irds_external.pilot \
  --data ../../data/IntelliRehabDS/prepared_no217/irds_25j.npz \
  --folds-file ../../data/IntelliRehabDS/prepared_no217/subject_folds.json \
  --output-dir ../formal_experiments/irds_external_tcn_no217 \
  --model tcn --seed 2026 --epochs 60 --patience 12 --batch-size 32 --bootstrap 2000

python -m irds_external.pilot \
  --data ../../data/IntelliRehabDS/prepared_no217/irds_25j.npz \
  --folds-file ../../data/IntelliRehabDS/prepared_no217/subject_folds.json \
  --output-dir ../formal_experiments/irds_external_stgcn_no217 \
  --model stgcn --seed 2026 --epochs 60 --patience 12 --batch-size 32 --bootstrap 2000

python -m irds_external.counterfactual \
  --data ../../data/IntelliRehabDS/prepared_no217/irds_25j.npz \
  --experiment-dir ../formal_experiments/irds_external_tcn_no217 \
  --output-dir ../formal_experiments/irds_external_tcn_counterfactual_no217 \
  --minimum-probability 0.70 --target-probability 0.30 \
  --steps 200 --learning-rate 0.01 --batch-size 32

python -m irds_external.sensitivity_report
pytest -q tests/test_irds_external.py tests/test_irds_counterfactual.py
```

The absolute paths stored in retained run contracts document the original
Windows execution and are provenance fields, not required paths.

## Prespecified sensitivity decision

Eight of nine gates passed. TCN AUROC increased from 0.807 to 0.896 after
excluding participant 217; the favorable change of 0.089 exceeded the
prespecified absolute stability band of 0.05. Balanced accuracy increased from
0.803 to 0.836. Full+Bone counterfactual success increased from 91.0% to 99.3%,
and bone-deviation reduction versus ScoreOnly increased from 54.1% to 55.3%.
The manuscript therefore reports a **CONDITIONAL-GO** sensitivity result.

See `PUBLIC_RELEASE_AUDIT.json` and `RELEASE_MANIFEST_SHA256.csv` for the
data-exclusion and file-integrity checks.
