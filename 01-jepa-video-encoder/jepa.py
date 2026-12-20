"""A small video JEPA and a frozen-encoder linear probe."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


class ClipEncoder(nn.Module):
    def __init__(self, clip_frames=4, latent_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(clip_frames, 12, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv2d(12, 24, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, latent_dim),
        )

    def forward(self, clip):
        return self.net(clip)


class VideoJEPA(nn.Module):
    def __init__(self, clip_frames=4, latent_dim=16):
        super().__init__()
        self.context_encoder = ClipEncoder(clip_frames, latent_dim)
        self.target_encoder = deepcopy(self.context_encoder).requires_grad_(False)
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.GELU(), nn.Linear(64, latent_dim)
        )

    def forward(self, context, future):
        latent = self.context_encoder(context)
        with torch.no_grad():
            target = self.target_encoder(future)
        return latent, self.predictor(latent), target

    @torch.no_grad()
    def update_target(self, momentum):
        for target, online in zip(self.target_encoder.parameters(), self.context_encoder.parameters()):
            target.lerp_(online, 1 - momentum)


def jepa_loss(latent, predicted, target, *, std_floor=0.5, variance_weight=0.5):
    mse = F.mse_loss(predicted, target)
    std = (latent.var(dim=0, unbiased=False) + 1e-4).sqrt()
    variance_penalty = (std_floor - std).relu().mean()
    return mse + variance_weight * variance_penalty, mse


@torch.no_grad()
def encode_clips(encoder, clips, batch_size=128):
    return torch.cat([encoder(batch) for batch in clips.split(batch_size)])


def probe_r2(train_latent, train_labels, test_latent, test_labels, ridge=1e-2):
    """Fit a linear readout on train embeddings only; return one test R² per label."""
    mean = train_latent.mean(dim=0)
    scale = train_latent.std(dim=0, unbiased=False).clamp_min(1e-6)
    x = (train_latent - mean) / scale
    label_mean = train_labels.mean(dim=0)
    eye = torch.eye(x.size(1), dtype=x.dtype, device=x.device)
    weights = torch.linalg.solve(x.T @ x + ridge * eye, x.T @ (train_labels - label_mean))
    prediction = ((test_latent - mean) / scale) @ weights + label_mean
    residual = (test_labels - prediction).square().sum(dim=0)
    total = (test_labels - test_labels.mean(dim=0)).square().sum(dim=0)
    return 1 - residual / total
