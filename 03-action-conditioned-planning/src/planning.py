"""Action-conditioned latent dynamics and open-loop latent-space planners."""

import math

import torch
from torch import nn

from predictors import rk4_integrate


def rk4_step(field, latent, action, dt=0.08):
    """Advance one interval, holding the same action at all four stages."""
    return rk4_integrate(lambda state: field(state, action), latent, dt, max_step=dt)


class ActionConditionedODE(nn.Module):
    def __init__(self, latent_dim, hidden_dim=96, *, u_max=8.0):
        super().__init__()
        if not math.isfinite(u_max) or u_max <= 0:
            raise ValueError("u_max must be positive and finite")
        self.u_max = u_max
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 1, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, latent_dim),
        )

    def field(self, latent, action):
        return self.net(torch.cat((latent, action.unsqueeze(-1) / self.u_max), dim=-1))

    def forward(self, latent, action, dt=0.08):
        return rk4_step(self.field, latent, action, dt)


def rollout_actions(model, initial, actions, dt=0.08):
    """Return [..., steps + 1, latent_dim], including the starting latent."""
    if initial.ndim < 1 or actions.ndim != initial.ndim or actions.shape[:-1] != initial.shape[:-1]:
        raise ValueError("expected initial [..., latent_dim] and actions [..., steps] with matching batches")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    states = [initial]
    for action in actions.unbind(dim=-1):
        states.append(model(states[-1], action, dt))
    return torch.stack(states, dim=-2)


def planning_cost(model, initial, goal, actions, dt=0.08):
    """One cost per plan: terminal latent MSE plus small effort and slew penalties."""
    if actions.size(-1) == 0:
        raise ValueError("planning requires at least one action")
    terminal = rollout_actions(model, initial, actions, dt)[..., -1, :]
    scaled = actions / model.u_max
    effort = scaled.square().mean(dim=-1)
    slew = scaled.diff(dim=-1).square().mean(dim=-1) if actions.size(-1) > 1 else 0.0
    return (terminal - goal).square().mean(dim=-1) + 0.005 * (effort + slew)


def _validate_plan(initial, goal, horizon, hold, count, iterations):
    if initial.ndim != 1 or initial.shape != goal.shape:
        raise ValueError("expected initial and goal vectors of the same size")
    if min(horizon, hold, count, iterations) < 1:
        raise ValueError("horizon, hold, and search sizes must be positive")


def _sample(initial, count, horizon, generator):
    return 2 * torch.rand(count, horizon, generator=generator, device=initial.device, dtype=initial.dtype) - 1


def gradient_plan(model, initial, goal, *, horizon, hold=1, dt=0.08,
                  restarts=8, iterations=100, seed=0, lr=0.08):
    """Optimize torque blocks through RK4; return expanded actions and best costs."""
    _validate_plan(initial, goal, horizon, hold, restarts, iterations)
    generator = torch.Generator(device=initial.device).manual_seed(seed)
    samples = _sample(initial, restarts, horizon, generator)
    samples[0].zero_()
    raw = samples.clamp(-0.99, 0.99).atanh().requires_grad_()
    optimizer = torch.optim.Adam([raw], lr=lr)
    start = initial.expand(restarts, -1)
    best_cost = math.inf
    history = []
    for iteration in range(iterations + 1):
        actions = (model.u_max * raw.tanh()).repeat_interleave(hold, dim=-1)
        costs = planning_cost(model, start, goal, actions, dt)
        value, index = costs.detach().min(dim=0)
        if value.item() < best_cost:
            best_cost = value.item()
            best_actions = actions[index].detach().clone()
        history.append(best_cost)
        if iteration < iterations:
            raw.grad, = torch.autograd.grad(costs.sum(), raw)
            optimizer.step()
    return best_actions, history


@torch.no_grad()
def random_shooting(model, initial, goal, *, horizon, hold=1, dt=0.08,
                    samples=808, batch_size=128, seed=0):
    """Score uniformly sampled torque blocks with the same objective and bounds."""
    _validate_plan(initial, goal, horizon, hold, samples, batch_size)
    generator = torch.Generator(device=initial.device).manual_seed(seed)
    best_cost = math.inf
    history = []
    for offset in range(0, samples, batch_size):
        count = min(batch_size, samples - offset)
        draws = _sample(initial, count, horizon, generator)
        if offset == 0:
            draws[0].zero_()
        actions = (model.u_max * draws).repeat_interleave(hold, dim=-1)
        costs = planning_cost(model, initial.expand(count, -1), goal, actions, dt)
        value, index = costs.min(dim=0)
        if value.item() < best_cost:
            best_cost = value.item()
            best_actions = actions[index].clone()
        history.append(best_cost)
    return best_actions, history
