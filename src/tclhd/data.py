"""GTSRB 32x32 from the LHD study's cached tensor file.

Loading follows lhd/src/experiments/data.py. Pixels scaled to 0..1 and
standardized per color channel with training set statistics. Validation
is a fixed 4,000 image subset of the test split, seed 2. The LHD probe
batch is 256 of those images, seed 0.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

GTSRB_PATH = os.environ.get("TCLHD_GTSRB", os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "lhd", "data", "gtsrb32.pt")))
VAL_SIZE = 4000
PROBE_SIZE = 256
EVAL_CHUNK = 2048


@dataclass
class GTSRB:
    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    probe: object  # numpy array, the LHD probe batch

    def batches(self, generator: torch.Generator, batch_size: int):
        """One epoch of shuffled training batches."""
        order = torch.randperm(len(self.train_x), generator=generator)
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            yield self.train_x[idx], self.train_y[idx]

    def steps_per_epoch(self, batch_size: int) -> int:
        return -(-len(self.train_x) // batch_size)


def load(path: str = GTSRB_PATH) -> GTSRB:
    raw = torch.load(path)
    train = raw["train_x"].float() / 255.0
    test = raw["test_x"].float() / 255.0
    mean = train.mean(dim=(0, 2, 3), keepdim=True)
    std = train.std(dim=(0, 2, 3), keepdim=True)
    train = (train - mean) / std
    test = (test - mean) / std
    pick = torch.randperm(len(test), generator=torch.Generator().manual_seed(2))[:VAL_SIZE]
    val_x, val_y = test[pick], raw["test_y"][pick]
    probe_idx = torch.randperm(len(val_x), generator=torch.Generator().manual_seed(0))[:PROBE_SIZE]
    return GTSRB(train, raw["train_y"], val_x, val_y, val_x[probe_idx].numpy())


def evaluate(model, xs: torch.Tensor, ys: torch.Tensor) -> tuple[float, float]:
    """Accuracy and mean cross entropy in eval mode, then back to train mode."""
    model.eval()
    correct = 0
    loss_sum = 0.0
    with torch.no_grad():
        for start in range(0, len(xs), EVAL_CHUNK):
            x, y = xs[start:start + EVAL_CHUNK], ys[start:start + EVAL_CHUNK]
            logits = model(x)
            correct += int((logits.argmax(-1) == y).sum())
            loss_sum += float(F.cross_entropy(logits, y, reduction="sum"))
    model.train()
    return correct / len(xs), loss_sum / len(xs)
