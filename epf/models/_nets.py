"""Shared PyTorch pieces for the DNN families: one MLP and one training loop.

`dnn` (per-row, single output) and `dnn_multi`/`ddnn` (per-day, 24 x k outputs)
differ only in head width and whether the trailing dim is squeezed, so they use
the same module and trainer. Separate from `base` because defining an
`nn.Module` needs torch at import time, and `base` stays importable without it.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from epf.models.base import berhu_torch, seed_everything

# sigmoid/softplus/softmax are the extra choices in the Marcjasz et al. 2023
# search space (used by ddnn); the dnn/dnn_multi configs offer only the first four.
ACTIVATIONS: dict[str, Any] = {
    "relu": nn.ReLU, "elu": nn.ELU, "selu": nn.SELU, "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid, "softplus": nn.Softplus,
    "softmax": partial(nn.Softmax, dim=-1),
}


def resolve_loss(name: str):
    """Map the config `training.loss` key to a callable(pred, target) -> scalar.
    'berhu' is the self-calibrating reverse-Huber; 'l1'/'mse' are kept for
    comparison. The chosen loss also drives early stopping and the Optuna
    objective, so training and model selection stay consistent — pure-MAE
    selection would re-pick the magnitude-shrinking fit Berhu exists to correct."""
    if name == "l1":
        return nn.L1Loss()
    if name == "mse":
        return nn.MSELoss()
    if name == "berhu":
        return berhu_torch
    raise ValueError(f"Unknown training.loss {name!r} (use 'berhu', 'l1' or 'mse').")


class MLP(nn.Module):
    """Feedforward net. Layer block: Linear -> [BatchNorm] -> Activation -> Dropout.
    `squeeze_output` drops the trailing dim so a 1-neuron head emits (n_rows,)
    rather than (n_rows, 1) — the per-row contract the runner expects."""

    def __init__(
        self,
        n_features: int,
        n_layers: int,
        n_neurons: int,
        dropout_rate: float,
        batch_normalization: bool,
        activation: str,
        n_outputs: int = 1,
        squeeze_output: bool = False,
    ) -> None:
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unsupported activation: {activation!r}")
        act = ACTIVATIONS[activation]

        layers: list[nn.Module] = []
        in_dim = n_features
        for _ in range(n_layers):
            layers.append(nn.Linear(in_dim, n_neurons))
            if batch_normalization:
                layers.append(nn.BatchNorm1d(n_neurons))
            layers.append(act())
            if dropout_rate > 0.0:
                layers.append(nn.Dropout(dropout_rate))
            in_dim = n_neurons
        layers.append(nn.Linear(in_dim, n_outputs))
        self.net = nn.Sequential(*layers)
        self._squeeze = squeeze_output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out.squeeze(-1) if self._squeeze else out


def train_one(
    X_tr: np.ndarray, y_tr: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    n_features: int, hyperparams: dict, training: dict,
    device: torch.device, seed: int, deterministic: bool,
    n_outputs: int = 1, squeeze_output: bool = False, loss_fn: Any = None,
) -> tuple[MLP, float]:
    """Train one net; returns (best-checkpoint model, best val loss). `loss_fn`
    overrides the config-resolved loss — ddnn passes its distributional NLL,
    which reads the same flat head as (batch, 24, n_params)."""
    seed_everything(seed, deterministic)

    model = MLP(
        n_features=n_features,
        n_layers=int(hyperparams["n_layers"]),
        n_neurons=int(hyperparams["n_neurons"]),
        dropout_rate=float(hyperparams["dropout_rate"]),
        batch_normalization=bool(hyperparams["batch_normalization"]),
        activation=str(hyperparams["activation"]),
        n_outputs=n_outputs,
        squeeze_output=squeeze_output,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(hyperparams["learning_rate"]),
        weight_decay=float(hyperparams["weight_decay"]),
    )
    loss_fn = loss_fn or resolve_loss(training.get("loss", "l1"))
    grad_clip = float(training.get("gradient_clip_norm", 0.0))
    # L1 weight penalty (Marcjasz et al. 2023 regularize the hidden + distribution
    # layers with L1, not Adam's L2). 0.0 -> off, so the other families are unaffected.
    l1_rate = float(hyperparams.get("l1_rate", 0.0))

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr, dtype=torch.float32),
                      torch.tensor(y_tr, dtype=torch.float32)),
        batch_size=int(hyperparams["batch_size"]), shuffle=True,
        num_workers=int(training.get("num_workers", 0)),
        pin_memory=(device.type == "cuda"),
        drop_last=True,   # BatchNorm1d crashes on a size-1 final batch
    )
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=device)

    max_epochs = int(training.get("max_epochs", 1500))
    patience = int(training.get("early_stopping_patience", 40))

    best_val = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    for _ in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            if l1_rate > 0.0:
                loss = loss + l1_rate * sum(
                    p.abs().sum() for p in model.parameters() if p.dim() > 1
                )
            loss.backward()
            if grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_score = loss_fn(model(X_val_t), y_val_t).item()  # same loss picks the checkpoint

        if val_score < best_val - 1e-6:
            best_val = val_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.cpu()
    del train_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model, best_val
