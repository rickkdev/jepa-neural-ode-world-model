"""Pendulum videos with one held torque input per video frame interval."""

import math

import torch

from pendulum import render
from predictors import rk4_integrate


def simulate_controlled(initial, actions, *, dt=0.08, gravity=9.81, damping=0.18, u_max=8.0):
    """Return states [..., steps + 1, 2] for torques [..., steps]."""
    if (initial.ndim < 1 or initial.shape[-1] != 2 or actions.ndim != initial.ndim
            or actions.shape[:-1] != initial.shape[:-1]):
        raise ValueError("expected initial [..., 2] and actions [..., steps] with matching batches")
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(u_max) or u_max <= 0:
        raise ValueError("dt and u_max must be positive and finite")
    if not torch.isfinite(actions).all() or (actions.abs() > u_max).any():
        raise ValueError("actions must be finite and within the torque bound")

    states = [initial]
    for torque in actions.unbind(dim=-1):
        def derivative(state):
            angle, velocity = state.unbind(dim=-1)
            return torch.stack((velocity, -gravity * angle.sin() - damping * velocity + torque), dim=-1)

        states.append(rk4_integrate(derivative, states[-1], dt, max_step=dt))
    return torch.stack(states, dim=-2)


def make_controlled_videos(n_videos, n_frames, *, seed, dt=0.08, u_max=8.0):
    """Render seeded trajectories; actions[:, t] moves frame t to frame t + 1."""
    if n_videos < 1 or n_frames < 2:
        raise ValueError("expected at least one video with at least two frames")
    generator = torch.Generator().manual_seed(seed)
    initial = (2 * torch.rand(n_videos, 2, generator=generator) - 1) * torch.tensor([math.pi, 5.0])
    initial[::4] *= 0.08
    initial[1::4] = initial[1::4] * 0.12 + torch.tensor([math.pi, 0.0])
    actions = 2 * torch.rand(n_videos, n_frames - 1, generator=generator) - 1
    for offset, hold in enumerate((2, 3, 4, 6)):
        rows = actions[offset::4]
        actions[offset::4] = rows[:, ::hold].repeat_interleave(hold, dim=-1)[:, :n_frames - 1]
    actions[::4, :3] = 0
    actions[1::4, :3] = 0
    actions = actions * u_max
    states = simulate_controlled(initial, actions, dt=dt, u_max=u_max)
    return render(states[..., 0]), states, actions
