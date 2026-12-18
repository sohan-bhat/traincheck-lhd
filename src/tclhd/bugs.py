"""The planted bugs. Each one switches on at a fixed training step.

LHD faults, planted the way lhd/src/lhd/faults.py and
lhd/src/experiments/train.py plant them.
  frozen               FrozenLayer, weights put back after every optimizer step
  dead                 kill_units on a share of units, zero incoming weights, bias -1

TrainCheck style bugs.
  no_zero_grad         optimizer.zero_grad is no longer called
  opt_missing_layer    the optimizer is rebuilt without one layer's parameters
  requires_grad_off    one layer's parameters get requires_grad False,
                       the half of pytorch-forum-84911 that LHD can see
"""

from __future__ import annotations

import numpy as np
import torch

from lhd.faults import FrozenLayer, kill_units

KINDS = ("none", "frozen", "dead", "no_zero_grad", "opt_missing_layer", "requires_grad_off")
LHD_KINDS = ("frozen", "dead")
TC_KINDS = ("no_zero_grad", "opt_missing_layer", "requires_grad_off")
DEAD_BIAS = -1.0


class Bug:
    def __init__(self, kind: str, layer: str | None, step: int | None,
                 fraction: float, seed: int, model, adapter):
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.layer = layer
        self.step = step
        self.fraction = fraction
        self.seed = seed
        self.model = model
        self.adapter = adapter
        self.on = False
        self.units: list[int] | None = None
        self._frozen: FrozenLayer | None = None

    def maybe_plant(self, step: int, optimizer, make_optimizer):
        """Switch the bug on at its step. Returns the optimizer to use from now on."""
        if self.kind == "none" or step != self.step:
            return optimizer
        self.on = True
        if self.kind == "frozen":
            self._frozen = FrozenLayer(self.adapter, self.layer)
        elif self.kind == "dead":
            self._kill(optimizer)
        elif self.kind == "opt_missing_layer":
            left_out = {id(p) for p in self.model.get_submodule(self.layer).parameters()}
            kept = [p for p in self.model.parameters() if id(p) not in left_out]
            optimizer = make_optimizer(kept, optimizer.param_groups[0]["lr"])
        elif self.kind == "requires_grad_off":
            for p in self.model.get_submodule(self.layer).parameters():
                p.requires_grad_(False)
        return optimizer

    def skip_zero_grad(self) -> bool:
        return self.on and self.kind == "no_zero_grad"

    def after_optimizer_step(self) -> None:
        if self._frozen is not None:
            self._frozen.restore()

    def _kill(self, optimizer) -> None:
        count = self.adapter.parameters(self.layer)["weights"].shape[0]
        n = max(1, int(round(self.fraction * count)))
        rng = np.random.default_rng(self.seed + 7919)
        self.units = sorted(int(u) for u in rng.choice(count, size=n, replace=False))
        kill_units(self.adapter, self.layer, self.units, weight_axis=0, bias_value=DEAD_BIAS)
        module = self.model.get_submodule(self.layer)
        for param in (module.weight, module.bias):
            state = optimizer.state.get(param, {})
            for key in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
                if key in state and state[key] is not None:
                    state[key][self.units] = 0.0


def lr_at_epoch(lr: float, gamma: float, epoch: int) -> float:
    """SignNet's schedule, lr times gamma after every epoch. epoch counts from 1."""
    return lr * gamma ** (epoch - 1)


def set_lr(optimizer, value: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = value


def make_sgd(params, lr: float):
    return torch.optim.SGD(params, lr=lr)
