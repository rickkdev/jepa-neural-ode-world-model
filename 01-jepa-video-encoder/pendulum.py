"""Generate grayscale pendulum clips and their simulator states on CPU."""

import math

import torch


def simulate(initial, n_frames, dt=0.08, gravity=9.81, damping=0.18):
    """Integrate (angle, angular velocity) with RK4; return [video, time, 2]."""
    def derivative(state):
        angle, velocity = state.unbind(dim=-1)
        return torch.stack((velocity, -gravity * angle.sin() - damping * velocity), dim=-1)

    state = initial
    frames = [state]
    for _ in range(n_frames - 1):
        k1 = derivative(state)
        k2 = derivative(state + dt * k1 / 2)
        k3 = derivative(state + dt * k2 / 2)
        k4 = derivative(state + dt * k3)
        state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        frames.append(state)
    return torch.stack(frames, dim=1)


def render(angles, size=32):
    """Draw an antialiased rod and bob for each angle; zero points down."""
    scale = size / 32
    pixels = torch.arange(size, dtype=angles.dtype, device=angles.device)
    y, x = torch.meshgrid(pixels, pixels, indexing="ij")
    x = x - (size - 1) / 2
    y = y - (size - 1) / 2
    bob_x = (11 * scale * angles.sin())[..., None, None]
    bob_y = (11 * scale * angles.cos())[..., None, None]
    along = ((x * bob_x + y * bob_y) / (11 * scale) ** 2).clamp(0, 1)
    rod_d2 = (x - along * bob_x).square() + (y - along * bob_y).square()
    bob_d2 = (x - bob_x).square() + (y - bob_y).square()
    rod = 0.55 * (-rod_d2 / (2 * (0.65 * scale) ** 2)).exp()
    bob = (-bob_d2 / (2 * (1.35 * scale) ** 2)).exp()
    return torch.maximum(rod, bob)


def make_videos(n_videos, n_frames, *, seed):
    """Sample reproducible trajectories, then render only their angles."""
    generator = torch.Generator().manual_seed(seed)
    initial = (2 * torch.rand(n_videos, 2, generator=generator) - 1)
    initial = initial * torch.tensor([math.pi, 6.0])
    states = simulate(initial, n_frames)
    return render(states[..., 0]), states


def make_examples(videos, states, *, clip_frames=4, gap=0):
    """Return overlapping examples within each trajectory and no cross-video windows.

    The target starts after all context frames and `gap` intervening frames.
    Labels describe the last observed context frame, not the target.
    """
    span = 2 * clip_frames + gap
    windows = videos.unfold(1, span, 1).movedim(-1, 2)
    n_windows = windows.size(1)
    context = windows[:, :, :clip_frames].flatten(0, 1)
    future = windows[:, :, clip_frames + gap:].flatten(0, 1)
    angle, velocity = states[:, clip_frames - 1:clip_frames - 1 + n_windows].unbind(dim=-1)
    labels = torch.stack((angle.sin(), angle.cos(), velocity), dim=-1).flatten(0, 1)
    return context, future, labels
