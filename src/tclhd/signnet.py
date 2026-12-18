"""SignNet in PyTorch.

Same layers as the NumPy SignNet in projects/signnet, signnet/train.py.
Conv 32 3x3 valid, ReLU, MaxPool 2, Conv 64 3x3 valid, ReLU, MaxPool 2,
Flatten 2304, Dense 2304 to 128, ReLU, Dense 128 to 43.
Weights start from N(0, 0.1^2) and biases from 0, as in signnet/layers.py.
Every ReLU is its own module so LHD can hook its output.
"""

import torch
from torch import nn

INIT_STD = 0.1
CLASSES = 43


class SignNet(nn.Module):
    def __init__(self, classes: int = CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3)
        self.act1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.act2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(2304, 128)
        self.act3 = nn.ReLU()
        self.fc2 = nn.Linear(128, classes)
        for layer in (self.conv1, self.conv2, self.fc1, self.fc2):
            nn.init.normal_(layer.weight, 0.0, INIT_STD)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.act1(self.conv1(x)))
        x = self.pool2(self.act2(self.conv2(x)))
        x = self.act3(self.fc1(self.flatten(x)))
        return self.fc2(x)

    def lhd_layers(self) -> dict:
        """Watched layers for lhd.torch_adapter.TorchAdapter, in data order."""
        return {
            "conv1": (self.conv1, self.act1, 1),
            "conv2": (self.conv2, self.act2, 1),
            "fc1": (self.fc1, self.act3, -1),
            "fc2": (self.fc2, self.fc2, -1),
        }
