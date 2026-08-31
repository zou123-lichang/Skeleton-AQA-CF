import json
from pathlib import Path

import numpy as np
import torch

from irds_external.pilot import create_model, selected_logit


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PREPARED = REPOSITORY_ROOT / "data" / "IntelliRehabDS" / "prepared"
PREPARED_NO217 = REPOSITORY_ROOT / "data" / "IntelliRehabDS" / "prepared_no217"


def test_irds_prepared_contract():
    arrays = np.load(PREPARED / "irds_25j.npz")
    assert arrays["sequences"].shape == (2575, 3, 100, 25)
    assert np.isfinite(arrays["sequences"]).all()
    assert set(np.unique(arrays["labels"])) == {0, 1}
    assert set(np.unique(arrays["gestures"])) == set(range(9))
    assert len(np.unique(arrays["subjects"])) == 30


def test_irds_folds_are_subject_disjoint():
    folds = json.loads((PREPARED / "subject_folds.json").read_text(encoding="utf-8"))
    test_subjects = []
    for fold in folds:
        train = set(fold["train_subjects"])
        validation = set(fold["validation_subjects"])
        test = set(fold["test_subjects"])
        assert not train & validation
        assert not train & test
        assert not validation & test
        assert len(train | validation | test) == 30
        assert fold["test_incorrect"] > 0
        test_subjects.extend(test)
    assert len(test_subjects) == len(set(test_subjects)) == 30


def test_irds_no217_prepared_contract():
    arrays = np.load(PREPARED_NO217 / "irds_25j.npz")
    audit = json.loads((PREPARED_NO217 / "audit.json").read_text(encoding="utf-8"))
    assert arrays["sequences"].shape == (2514, 3, 100, 25)
    assert len(np.unique(arrays["subjects"])) == 29
    assert "217" not in set(arrays["subjects"].tolist())
    assert audit["pre_exclusion_accepted_sequences"] == 2575
    assert audit["excluded_accepted_sequences"] == 61
    assert audit["accepted_sequences"] == 2514
    assert audit["fold_assignments_preserved"] is True


def test_irds_no217_folds_preserve_original_assignments():
    original = json.loads((PREPARED / "subject_folds.json").read_text(encoding="utf-8"))
    sensitivity = json.loads(
        (PREPARED_NO217 / "subject_folds.json").read_text(encoding="utf-8")
    )
    arrays = np.load(PREPARED_NO217 / "irds_25j.npz")
    retained = set(arrays["subjects"].tolist())
    test_subjects = []
    for before, after in zip(original, sensitivity):
        assert before["fold"] == after["fold"]
        for partition in ("train", "validation", "test"):
            expected = set(before[f"{partition}_subjects"]) - {"217"}
            actual = set(after[f"{partition}_subjects"])
            assert actual == expected
            indices = np.flatnonzero(np.isin(arrays["subjects"], list(actual)))
            assert after[f"{partition}_samples"] == len(indices)
            assert after[f"{partition}_incorrect"] == int(arrays["labels"][indices].sum())
            assert set(np.unique(arrays["labels"][indices])) == {0, 1}
        train = set(after["train_subjects"])
        validation = set(after["validation_subjects"])
        test = set(after["test_subjects"])
        assert not train & validation
        assert not train & test
        assert not validation & test
        assert train | validation | test == retained
        test_subjects.extend(test)
    assert len(test_subjects) == len(set(test_subjects)) == 29


def test_irds_selected_logit_has_motion_gradient():
    for family in ("stgcn", "tcn"):
        model = create_model(family)
        motion = torch.randn(2, 3, 100, 25, requires_grad=True)
        gesture = torch.tensor([0, 8], dtype=torch.long)
        selected_logit(model, motion, gesture).sum().backward()
        assert motion.grad is not None
        assert torch.isfinite(motion.grad).all()
