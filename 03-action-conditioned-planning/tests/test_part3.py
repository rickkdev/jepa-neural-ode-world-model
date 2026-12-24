from pathlib import Path
import sys

import pytest
import torch

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "01-jepa-video-encoder"),
                str(root / "02-continuous-time-predictor" / "src")]

from pendulum import simulate
from src.controlled_pendulum import make_controlled_videos, simulate_controlled
from src.planning import ActionConditionedODE, gradient_plan, planning_cost, random_shooting, rk4_step, rollout_actions


def test_zero_torque_reproduces_part_one_and_constant_torque_matches_analytic_motion():
    initial = torch.tensor([[0.0, 0.0], [0.7, 2.0]])
    torch.testing.assert_close(simulate_controlled(initial, torch.zeros(2, 5)), simulate(initial, 6))
    actions = torch.tensor([[3.0] * 5, [-3.0] * 5])
    states = simulate_controlled(torch.zeros_like(initial), actions, gravity=0.0, damping=0.0)
    time = torch.arange(6) * 0.08
    acceleration = actions[:, :1]
    torch.testing.assert_close(states[..., 0], 0.5 * acceleration * time.square())
    torch.testing.assert_close(states[..., 1], acceleration * time)


def test_controlled_videos_reproduce_aligned_actions_and_frames():
    first = make_controlled_videos(4, 6, seed=15)
    second = make_controlled_videos(4, 6, seed=15)
    for a, b in zip(first, second):
        torch.testing.assert_close(a, b)
    videos, states, actions = first
    assert videos.shape == (4, 6, 32, 32)
    assert actions.shape == (4, 5)
    assert actions.abs().max() <= 8.0
    assert torch.count_nonzero(actions)
    torch.testing.assert_close(simulate_controlled(states[:, 0], actions), states)


@pytest.mark.parametrize("actions", [torch.zeros(3, 2), torch.tensor([9.0]), torch.tensor([float("nan")])])
def test_simulator_rejects_invalid_actions(actions):
    with pytest.raises(ValueError):
        simulate_controlled(torch.zeros(2), actions)


def test_rollout_has_gradients_for_all_actions_and_includes_the_initial_latent():
    torch.manual_seed(7)
    model = ActionConditionedODE(3, hidden_dim=8)
    initial = torch.randn(2, 3)
    actions = torch.zeros(2, 5, requires_grad=True)
    result = rollout_actions(model, initial, actions)
    assert result.shape == (2, 6, 3)
    torch.testing.assert_close(result[:, 0], initial)
    result[:, -1].square().mean().backward()
    assert torch.isfinite(actions.grad).all()
    assert torch.count_nonzero(actions.grad) == actions.numel()


def test_empty_rollout_returns_initial_state_and_has_no_planning_cost():
    initial = torch.tensor([2.0, 1.0])
    actions = torch.empty(0)
    model = ActionConditionedODE(2)
    torch.testing.assert_close(rollout_actions(model, initial, actions), initial.unsqueeze(0))
    torch.testing.assert_close(simulate_controlled(initial, actions), initial.unsqueeze(0))
    with pytest.raises(ValueError, match="at least one action"):
        planning_cost(model, initial, initial, actions)


@pytest.mark.parametrize("actions, dt", [(torch.zeros(3), 0.08), (torch.zeros(2, 3), 0),
                                         (torch.empty(2, 0), float("nan"))])
def test_rollout_rejects_invalid_shapes_or_step_durations(actions, dt):
    with pytest.raises(ValueError):
        rollout_actions(ActionConditionedODE(3), torch.zeros(2, 3), actions, dt)


class Integrator:
    u_max = 2.0

    def __call__(self, latent, action, dt):
        return rk4_step(lambda z, u: u.unsqueeze(-1).expand_as(z), latent, action, dt)


@pytest.mark.parametrize("plan, options", [
    (gradient_plan, {"restarts": 3, "iterations": 24}),
    (random_shooting, {"samples": 256, "batch_size": 64}),
])
def test_planners_improve_the_same_bounded_objective(plan, options):
    initial, goal = torch.zeros(1), torch.tensor([1.0])
    model = Integrator()
    actions, history = plan(model, initial, goal, horizon=3, hold=2, dt=0.2, **options)
    assert actions.shape == (6,)
    assert actions.abs().max() <= model.u_max
    torch.testing.assert_close(actions[::2], actions[1::2])
    assert history[-1] < 0.05 * planning_cost(model, initial, goal, torch.zeros(6), 0.2)
    assert history == sorted(history, reverse=True)
    assert history[-1] == pytest.approx(planning_cost(model, initial, goal, actions, 0.2).item())


@pytest.mark.parametrize("plan", [gradient_plan, random_shooting])
def test_planners_reject_empty_horizons(plan):
    with pytest.raises(ValueError, match="positive"):
        plan(Integrator(), torch.zeros(1), torch.ones(1), horizon=0)
