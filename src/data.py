"""Benchmark loading with the standard LTSF splits (Informer/Autoformer/DLinear/PatchTST protocol).

The dataset is chosen with the DATASET environment variable (default ETTh1):
ETTh1/ETTh2 use 12/4/4 months of hourly data, ETTm1 the same months at 15-minute resolution,
and Weather a 70/10/20 chronological split.
"""
import os
import numpy as np
import pandas as pd
import torch

DATASET = os.environ.get("DATASET", "ETTh1")
ROOT = os.path.join(os.path.dirname(__file__), "..")
FILES = {"ETTh1": "ETTh1.csv", "ETTh2": "ETTh2.csv", "ETTm1": "ETTm1.csv", "Weather": "weather.csv"}


def pred_dir(dataset=DATASET):
    # ETTh1 keeps its original location so that earlier runs stay valid
    return os.path.join(ROOT, "results", "preds") if dataset == "ETTh1" else os.path.join(ROOT, "results", dataset, "preds")


def borders(dataset, n_rows):
    """End indices of the train, validation and test target ranges."""
    if dataset.startswith("ETTh"):
        m = 30 * 24
        return 12 * m, 16 * m, 20 * m
    if dataset.startswith("ETTm"):
        m = 30 * 24 * 4
        return 12 * m, 16 * m, 20 * m
    n_train, n_test = int(n_rows * 0.7), int(n_rows * 0.2)
    return n_train, n_rows - n_test, n_rows


def load_scaled(dataset=DATASET):
    df = pd.read_csv(os.path.join(ROOT, "data", FILES[dataset]))
    x = df.iloc[:, 1:].values.astype(np.float32)
    tr, _, _ = borders(dataset, len(x))
    mu, sd = x[:tr].mean(0), x[:tr].std(0)
    return (x - mu) / sd, borders(dataset, len(x))


class Windows:
    """All sliding windows of one split kept on the GPU; indexing returns (x, y) batches.

    The first target step of the val/test split is fixed at the split boundary regardless of the
    look-back L, so predictions from models with different L are aligned window-for-window.
    """

    def __init__(self, series, bnd, split, L, H, device):
        tr, va, te = bnd
        b1 = {"train": 0, "val": tr - L, "test": va - L}[split]
        b2 = {"train": tr, "val": va, "test": te}[split]
        self.s = torch.tensor(series[b1:b2], device=device)
        self.L, self.H = L, H
        self.n = len(self.s) - L - H + 1
        self.offs = torch.arange(L + H, device=device)

    def __len__(self):
        return self.n

    def batch(self, idx):
        w = self.s[idx[:, None] + self.offs]  # (B, L+H, C)
        return w[:, : self.L], w[:, self.L :]

    def targets(self):
        return self.batch(torch.arange(self.n, device=self.s.device))[1]
