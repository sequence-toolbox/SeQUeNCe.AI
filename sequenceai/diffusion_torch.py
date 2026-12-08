"""PyTorch counterpart of the GenerativeModelProtocols tabular diffusion model."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


class TabularDenoiser(nn.Module):
    """Lux-equivalent SiLU residual denoiser with sinusoidal diffusion time."""

    def __init__(self, steps=250, width=32, hidden_layers=5, residual_layers=3):
        super().__init__()
        self.steps = steps
        half = math.ceil(steps / 2)
        self.register_buffer('frequencies', torch.exp(
            -torch.arange(half, dtype=torch.float32) * math.log(10000) / (half - 1)))
        layers = [nn.Linear(steps, width), nn.SiLU()]
        for _ in range(hidden_layers - 1):
            layers.extend((nn.Linear(width, width), nn.SiLU()))
        layers.append(nn.Linear(width, width))
        self.time_mlp = nn.Sequential(*layers)
        self.input_projection = nn.Sequential(nn.Linear(2, width), nn.SiLU())
        self.residual = nn.ModuleList([
            nn.Sequential(nn.Linear(width, width), nn.SiLU()) for _ in range(residual_layers)])
        self.time_projection = nn.ModuleList([
            nn.Sequential(nn.Linear(width, width), nn.SiLU()) for _ in range(residual_layers)])
        self.output_projection = nn.Linear(width, 2)

    def forward(self, x, t):
        angles = t[:, None] * self.frequencies[None, :]
        embedding = torch.cat((angles.sin(), angles.cos()), dim=1)[:, :self.steps]
        context = self.time_mlp(embedding)
        hidden = self.input_projection(x)
        for residual, projection in zip(self.residual, self.time_projection):
            hidden = hidden + residual(hidden) + projection(context)
        return self.output_projection(hidden)


def schedule(steps, device):
    beta = torch.linspace(1e-4, 0.02, steps, device=device)
    alpha = 1 - beta
    return beta, alpha, torch.cumprod(alpha, dim=0)


@torch.no_grad()
def sample_torch(model, count, device):
    """DDPM reverse process with posterior variance, matching the Julia model."""
    model.eval()
    beta, alpha, cumulative = schedule(model.steps, device)
    x = torch.randn(count, 2, device=device)
    for i in reversed(range(model.steps)):
        t = torch.full((count,), i + 1, device=device, dtype=x.dtype)
        x = (x - beta[i] / (1 - cumulative[i]).sqrt() * model(x, t)) / alpha[i].sqrt()
        if i > 0:
            variance = beta[i] * (1 - cumulative[i - 1]) / (1 - cumulative[i])
            x += variance.sqrt() * torch.randn_like(x)
    return x.cpu().numpy()


def fit_torch(data, args):
    torch.manual_seed(args.seed)
    # Small tabular batches are slower with many CPU worker threads.
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model = TabularDenoiser(args.steps).to(device)
    values = torch.tensor(data, dtype=torch.float32, device=device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.learning_rate, betas=(0.95, 0.999))
    _, _, cumulative = schedule(args.steps, device)
    history = []
    for epoch in range(args.epochs):
        total = 0.0
        order = torch.randperm(len(values), device=device)
        for indices in order.split(args.batch_size):
            clean = values[indices]
            t = torch.randint(args.steps, (len(clean),), device=device)
            noise = torch.randn_like(clean)
            a = cumulative[t, None]
            noisy = a.sqrt() * clean + (1 - a).sqrt() * noise
            loss = (model(noisy, (t + 1).float()) - noise).square().mean()
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(clean)
        history.append(total / len(values))
        print(f'Epoch {epoch + 1}/{args.epochs}: noise MSE={history[-1]:.6f}', flush=True)
    torch.save({'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
                'steps': args.steps}, args.output)
    return history


