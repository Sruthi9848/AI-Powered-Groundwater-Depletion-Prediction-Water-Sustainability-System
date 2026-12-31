"""LSTM and GRU that predict the next seasonal change from the last WINDOW seasons."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.features.feature_engineering import WINDOW


def sequences(f: pd.DataFrame, env_cols: list[str]) -> np.ndarray:
    """(rows, WINDOW, channels), oldest step first."""
    steps = []
    for k in range(WINDOW, 0, -1):
        angle = 2 * np.pi * ((f["slot"].to_numpy() - k) % 4) / 4
        channels = [(f[f"level_lag{k}"] - f["level_lag1"]).to_numpy(), np.sin(angle), np.cos(angle)]
        channels += [f[f"{e}_lag{k}"].to_numpy() for e in env_cols]
        steps.append(np.stack(channels, axis=1))
    return np.stack(steps, axis=1).astype("float32")


class Recurrent(nn.Module):
    def __init__(self, kind: str, channels: int, hidden: int = 32):
        super().__init__()
        self.rnn = {"LSTM": nn.LSTM, "GRU": nn.GRU}[kind](channels, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).squeeze(-1)


class SequenceModel:
    """Scaling is fitted on training rows only."""

    def __init__(self, kind: str, env_cols: list[str], seed: int = 42,
                 epochs: int = 200, patience: int = 20):
        self.kind, self.env_cols, self.seed = kind, env_cols, seed
        self.epochs, self.patience = epochs, patience
        self.history: dict[str, list[float]] = {"train": [], "validation": []}

    def _x(self, f):
        return torch.from_numpy((sequences(f, self.env_cols) - self.mean) / self.std).float()

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> "SequenceModel":
        torch.manual_seed(self.seed)
        raw = sequences(train, self.env_cols)
        self.mean = raw.mean((0, 1))
        self.std = raw.std((0, 1)) + 1e-6
        self.y_std = float(train["delta"].std()) + 1e-6
        x, xv = self._x(train), self._x(val)
        y = torch.tensor(train["delta"].to_numpy() / self.y_std, dtype=torch.float32)
        yv = torch.tensor(val["delta"].to_numpy() / self.y_std, dtype=torch.float32)
        self.net = Recurrent(self.kind, x.shape[2])
        opt = torch.optim.Adam(self.net.parameters(), lr=0.01, weight_decay=1e-4)
        best, state, waited = float("inf"), None, 0
        for _ in range(self.epochs):
            self.net.train()
            total = 0.0
            for batch in torch.randperm(len(x)).split(64):
                opt.zero_grad()
                loss = nn.functional.mse_loss(self.net(x[batch]), y[batch])
                loss.backward()
                opt.step()
                total += loss.item() * len(batch)
            self.net.eval()
            with torch.no_grad():
                vloss = nn.functional.mse_loss(self.net(xv), yv).item()
            self.history["train"].append(total / len(x))
            self.history["validation"].append(vloss)
            if vloss < best - 1e-5:
                best, waited = vloss, 0
                state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                waited += 1
                if waited >= self.patience:
                    break
        self.net.load_state_dict(state)
        return self

    def predict(self, f: pd.DataFrame) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            return self.net(self._x(f)).numpy() * self.y_std
