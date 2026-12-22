import math

import pytest
import torch

from src.predictors import DiscreteMLPPredictor, NeuralODEPredictor, rk4_integrate, rollout


def test_rk4_matches_analytic_solution_for_a_partial_step():
    initial = torch.tensor([[1.0, -2.0], [3.0, 0.0]], dtype=torch.double)
    duration = 0.37
    result = rk4_integrate(lambda z: -2 * z, initial, duration, max_step=0.04)
    torch.testing.assert_close(result, initial * math.exp(-2 * duration), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("predictor_type", [NeuralODEPredictor, DiscreteMLPPredictor])
def test_training_backpropagates_through_predictions(predictor_type):
    predictor = predictor_type(3, hidden_dim=4)
    initial = torch.zeros(2, 3, requires_grad=True)
    prediction = predictor(initial, 0.23)
    assert prediction.shape == initial.shape
    prediction.square().mean().backward()
    assert initial.grad is not None
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in predictor.parameters())
    assert any(torch.count_nonzero(p.grad) for p in predictor.parameters())


def test_rollout_uses_each_irregular_gap_and_feeds_back_predictions():
    predictor = DiscreteMLPPredictor(1, hidden_dim=1)
    with torch.no_grad():
        predictor.transition[0].weight.copy_(torch.tensor([[1.0, 2.0]]))
        predictor.transition[0].bias.zero_()
        predictor.transition[2].weight.fill_(1.0)
        predictor.transition[2].bias.zero_()
    result = rollout(predictor, torch.tensor([[0.0], [1.0]]), [1.0, 1.1, 1.43])
    for i, initial in enumerate([0.0, 1.0]):
        first = initial + math.tanh(initial + 2 * 0.1)
        second = first + math.tanh(first + 2 * 0.33)
        torch.testing.assert_close(result[i, :, 0], torch.tensor([initial, first, second]))


@pytest.mark.parametrize("times", [[], [0.0, 0.0], [1.0, 0.9], [0.0, math.nan]])
def test_rollout_rejects_invalid_timestamps(times):
    with pytest.raises(ValueError):
        rollout(NeuralODEPredictor(1), torch.zeros(1), times)
