"""Estimators trained on simulated twins: wrist readings in, base error out.

Two are provided. ``LinearEstimator`` is the plain baseline: ridge regression
that accounts for sensor noise exactly. ``LearnedEstimator`` is a small
ensemble of neural networks that also says how sure it is. Both are trained on
the data from ``scripts/health_check/make_twins.py``, with fresh sensor noise
added during training, and answer in milliseconds.
"""
from pathlib import Path

import numpy as np

from .health import N_BASE, PRIOR, Sensor


def load_twins(directory):
    """(theta, readings) from every saved piece; readings are flattened."""
    pieces = sorted(p for p in Path(directory).glob("piece_*.npz") if ".partial" not in p.name)
    if not pieces:
        raise FileNotFoundError(f"no twin data in {directory}; run scripts/health_check/make_twins.py")
    theta, readings, names = [], [], None
    for piece in pieces:
        with np.load(piece) as data:
            found = tuple(data["checkpoints"])
            if names not in (None, found):
                raise ValueError(f"{piece.name} was made with different probing moves")
            names = found
            theta.append(data["theta"])
            readings.append(data["force_torque"].reshape(len(data["theta"]), -1))
    return np.concatenate(theta), np.concatenate(readings).astype(np.float64)


class _Scaled:
    """Shared input and output scaling."""

    def __init__(self, readings, sensor: Sensor):
        self.sensor = sensor
        self.noise = sensor.sigma(readings.shape[1] // 12)
        self.mean = readings.mean(axis=0)
        # Dividing by signal plus noise keeps channels that are mostly noise small.
        self.scale = np.sqrt(readings.var(axis=0) + self.noise**2)

    def inputs(self, readings):
        return (np.atleast_2d(readings) - self.mean) / self.scale


class LinearEstimator(_Scaled):
    def __init__(self, theta, readings, sensor: Sensor, ridge=1e-3):
        super().__init__(readings, sensor)
        x = self.inputs(readings)
        y = theta[:, :N_BASE] / PRIOR[:N_BASE]
        count = len(x)
        # Expected value of the normal equations over the sensor noise.
        gram = x.T @ x + count * np.diag((self.noise / self.scale) ** 2) + ridge * np.eye(x.shape[1])
        self.offset = y.mean(axis=0)
        self.weights = np.linalg.solve(gram, x.T @ (y - self.offset))

    def predict(self, readings):
        """(base error, 1 sigma or None) in SI units, one row per reading."""
        return (self.inputs(readings) @ self.weights + self.offset) * PRIOR[:N_BASE], None


class LearnedEstimator(_Scaled):
    """Ensemble of small networks, each predicting a mean and a variance."""

    def __init__(self, theta, readings, sensor: Sensor, members=5, width=256, depth=4,
                 epochs=300, batch=512, rate=2e-3, seed=0, device=None, log=None):
        import torch

        super().__init__(readings, sensor)
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        x = torch.tensor(self.inputs(readings), dtype=torch.float32, device=self.device)
        y = torch.tensor(theta[:, :N_BASE] / PRIOR[:N_BASE], dtype=torch.float32, device=self.device)
        noise = torch.tensor(self.noise / self.scale, dtype=torch.float32, device=self.device)

        sizes = [x.shape[1], *([width] * depth), 2 * N_BASE]
        self.layers = []
        for inside, outside in zip(sizes[:-1], sizes[1:]):
            weight = torch.randn(members, inside, outside, device=self.device) / np.sqrt(inside)
            bias = torch.zeros(members, 1, outside, device=self.device)
            self.layers.append((weight.requires_grad_(), bias.requires_grad_()))
        weights = [w for w, _ in self.layers]
        biases = [b for _, b in self.layers]
        optimiser = torch.optim.AdamW([{"params": weights, "weight_decay": 0.02},
                                       {"params": biases, "weight_decay": 0.0}], lr=rate)
        steps = epochs * (len(x) // batch)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rate, total_steps=steps, pct_start=0.05)
        warm_up = steps // 4
        step = 0
        for epoch in range(epochs):
            # Every member sees the data in its own order, with its own noise.
            order = torch.argsort(torch.rand(members, len(x), device=self.device), dim=1)
            for first in range(0, len(x) - batch + 1, batch):
                chosen = order[:, first:first + batch]
                inputs = x[chosen]
                inputs = inputs + noise * torch.randn_like(inputs)
                mean, log_variance = self._forward(inputs)
                error = (y[chosen] - mean) ** 2
                if step < warm_up:
                    loss = error.mean()
                else:
                    loss = 0.5 * (log_variance + error * torch.exp(-log_variance)).mean()
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                optimiser.step()
                schedule.step()
                step += 1
            if log and (epoch + 1) % max(1, epochs // 5) == 0:
                log(f"    epoch {epoch + 1}/{epochs}  rms error {float(error.mean().sqrt()):.3f} of prior")

    def _forward(self, inputs):
        torch = self.torch
        hidden = inputs
        for weight, bias in self.layers[:-1]:
            hidden = torch.nn.functional.silu(torch.bmm(hidden, weight) + bias)
        weight, bias = self.layers[-1]
        out = torch.bmm(hidden, weight) + bias
        return out[..., :N_BASE], out[..., N_BASE:].clamp(-10.0, 3.0)

    def predict(self, readings):
        """(base error, 1 sigma) in SI units, one row per reading."""
        torch = self.torch
        with torch.no_grad():
            x = torch.tensor(self.inputs(readings), dtype=torch.float32, device=self.device)
            mean, log_variance = self._forward(x.expand(self.layers[0][0].shape[0], -1, -1))
            combined = mean.mean(dim=0)
            variance = torch.exp(log_variance).mean(dim=0) + mean.var(dim=0, unbiased=False)
        scale = PRIOR[:N_BASE]
        return combined.cpu().numpy() * scale, variance.sqrt().cpu().numpy() * scale
