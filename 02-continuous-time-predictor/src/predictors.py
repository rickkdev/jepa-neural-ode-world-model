"""Continuous and discrete transition models for a frozen video latent space."""

import math

import torch
from torch import nn


def _positive_duration(duration):
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be positive and finite")


def rk4_integrate(field, initial, duration, *, max_step=0.1):
    """Integrate dz/dt = field(z) over a positive duration using equal RK4 steps."""
    _positive_duration(duration)
    if not math.isfinite(max_step) or max_step <= 0:
        raise ValueError("max_step must be positive and finite")
    steps = math.ceil(duration / max_step)
    h = duration / steps
    state = initial
    for _ in range(steps):
        k1 = field(state)
        k2 = field(state + h * k1 / 2)
        k3 = field(state + h * k2 / 2)
        k4 = field(state + h * k3)
        state = state + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return state


class NeuralODEPredictor(nn.Module):
    def __init__(self, latent_dim, hidden_dim=64, *, max_step=0.1):
        super().__init__()
        self.field = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, latent_dim)
        )
        self.max_step = max_step

    def forward(self, latent, duration):
        return rk4_integrate(self.field, latent, duration, max_step=self.max_step)


class DiscreteMLPPredictor(nn.Module):
    def __init__(self, latent_dim, hidden_dim=64):
        super().__init__()
        self.transition = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, latent_dim)
        )

    def forward(self, latent, duration):
        _positive_duration(duration)
        time = torch.full_like(latent[..., :1], duration)
        return latent + self.transition(torch.cat((latent, time), dim=-1))


def rollout(predictor, initial, times):
    """Return predictions at increasing timestamps, including the given initial state."""
    times = tuple(times)
    if not times or not math.isfinite(times[0]):
        raise ValueError("times must start with a finite timestamp")
    states = [initial]
    for start, end in zip(times, times[1:]):
        duration = end - start
        _positive_duration(duration)
        states.append(predictor(states[-1], duration))
    return torch.stack(states, dim=-2)
