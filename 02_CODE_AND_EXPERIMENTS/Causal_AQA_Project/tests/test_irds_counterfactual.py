import torch

from irds_external.counterfactual import (
    bone_deviation_per_sample,
    derivative_deviation_per_sample,
    optimize_batch,
)
from irds_external.pilot import create_model


def test_counterfactual_metrics_are_zero_for_identity():
    motion = torch.randn(2, 3, 100, 25)
    assert torch.allclose(bone_deviation_per_sample(motion, motion), torch.zeros(2))
    for order in (1, 2, 3):
        assert torch.allclose(
            derivative_deviation_per_sample(motion, motion, order), torch.zeros(2)
        )


def test_counterfactual_smoke_is_finite_and_directional():
    torch.manual_seed(0)
    model = create_model("tcn")
    model.eval()
    motion = torch.randn(2, 3, 100, 25)
    gesture = torch.tensor([0, 1], dtype=torch.long)
    with torch.no_grad():
        before = torch.sigmoid(model(motion).gather(1, gesture[:, None]).squeeze(1))
    cf, metrics = optimize_batch(
        model,
        motion,
        gesture,
        "ScoreOnly",
        steps=5,
        learning_rate=0.01,
        target_probability=0.30,
    )
    assert cf.shape == motion.shape
    assert torch.isfinite(cf).all()
    after = torch.from_numpy(metrics["cf_probability"])
    assert torch.all(after <= before + 1e-6)
