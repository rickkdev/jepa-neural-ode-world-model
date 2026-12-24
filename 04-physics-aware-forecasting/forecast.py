"""Matched video-to-state forecasts with and without a gravity prior."""

import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "02-continuous-time-predictor" / "src"))
from predictors import rk4_integrate

DT = 0.08
SPEED_SCALE = 6.0


def features(state):
    angle, speed = state.unbind(-1)
    return torch.stack((angle.sin(), angle.cos(), speed / SPEED_SCALE), -1)


def decode(output):
    sine, cosine, speed = output.unbind(-1)
    return torch.stack((torch.atan2(sine, cosine), speed * SPEED_SCALE), -1)


class PendulumField(nn.Module):
    def __init__(self, gravity):
        super().__init__()
        self.gravity = gravity
        self.acceleration = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, state):
        angle, speed = state.unbind(-1)
        learned = self.acceleration(features(state)).squeeze(-1)
        return torch.stack((speed, learned - self.gravity * angle.sin()), -1)


def forecast(field, initial, steps):
    """Return future states only; no teacher forcing."""
    states = []
    state = initial
    for _ in range(steps):
        state = rk4_integrate(field, state, DT)
        states.append(state)
    return torch.stack(states, dim=-2)


def angle_error(predicted, actual):
    """Shortest distance around the circle, in radians."""
    difference = predicted[..., 0] - actual[..., 0]
    return torch.atan2(difference.sin(), difference.cos()).abs()
