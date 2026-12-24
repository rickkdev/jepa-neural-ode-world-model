import math
import sys

import torch

from forecast import DT, ROOT, PendulumField, angle_error, decode, features, forecast

sys.path.insert(0, str(ROOT / "01-jepa-video-encoder"))
from pendulum import simulate


def test_readout_is_periodic_and_preserves_speed():
    state = torch.tensor([[7.0, -3.0], [-9.0, 4.0]])
    recovered = decode(features(state))
    assert angle_error(recovered, state).max() < 1e-6
    torch.testing.assert_close(recovered[:, 1], state[:, 1])


def test_error_crosses_angle_seam():
    left = torch.tensor([math.pi - 0.1, 2.0])
    right = torch.tensor([-math.pi + 0.1, -1.0])
    torch.testing.assert_close(angle_error(left, right), torch.tensor(0.2))


def test_zero_residual_matches_undamped_simulator():
    field = PendulumField(9.81)
    with torch.no_grad():
        for parameter in field.parameters():
            parameter.zero_()
    initial = torch.tensor([[0.7, -1.0], [-2.0, 3.0]])
    expected = simulate(initial, 11, dt=DT, damping=0.0)
    torch.testing.assert_close(forecast(field, initial, 10), expected[:, 1:])


def test_future_loss_reaches_initial_state_and_force_network():
    field = PendulumField(0.0)
    initial = torch.tensor([[0.7, -1.0]], requires_grad=True)
    forecast(field, initial, 8)[:, -1].sum().backward()
    for tensor in (initial, *field.parameters()):
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().sum() > 0
