"""
DQN neural network: FC → BatchNorm → ReLU → Dropout  (Section 4.2 in paper).
"""

import torch
import torch.nn as nn
from config.config import DQNConfig


class DQNNetwork(nn.Module):

    def __init__(self, state_dim: int, n_actions: int, cfg: DQNConfig):
        super().__init__()
        layers = []
        in_size = state_dim
        for h in cfg.hidden_sizes:
            layers += [
                nn.Linear(in_size, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(p=cfg.dropout_rate),
            ]
            in_size = h
        layers.append(nn.Linear(in_size, n_actions))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
