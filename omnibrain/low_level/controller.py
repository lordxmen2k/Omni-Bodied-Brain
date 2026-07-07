"""Low-level controller MLP (spec §3.2).

Per-body policy. Input: proprioception (joint positions + velocities) +
flattened structured sub-goal vector. Output: joint torques or position
targets.

Architecture: 3-layer MLP with residual connections. ~5M params for typical
arm dims. Stochastic policy: outputs mean + log_std for SAC compatibility.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(in_dim: int, hidden: int, out_dim: int, n_layers: int = 3, dropout: float = 0.0) -> nn.Sequential:
    layers = []
    d = in_dim
    for _ in range(max(n_layers - 1, 1)):
        layers += [nn.Linear(d, hidden), nn.GELU()]
        if dropout > 0:
            layers += [nn.Dropout(dropout)]
        d = hidden
    layers += [nn.Linear(d, out_dim)]
    return nn.Sequential(*layers)


class LowLevelController(nn.Module):
    """Deterministic + stochastic MLP controller.

    `forward(obs)` returns mean of action distribution.
    `forward_with_std(obs)` returns (mean, log_std) for SAC.
    """

    def __init__(
        self,
        proprio_dim: int,
        subgoal_dim: int,
        action_dim: int,
        hidden: int = 256,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.proprio_dim = proprio_dim
        self.subgoal_dim = subgoal_dim
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        in_dim = proprio_dim + subgoal_dim
        self.trunk = _mlp(in_dim, hidden, hidden, n_layers=3, dropout=dropout)
        self.mean_head = nn.Linear(hidden, action_dim)
        self.log_std_head = nn.Linear(hidden, action_dim)

    def forward(self, proprio: torch.Tensor, sub_goal_flat: torch.Tensor) -> torch.Tensor:
        """Deterministic forward -> action mean."""
        x = torch.cat([proprio, sub_goal_flat], dim=-1)
        h = self.trunk(x)
        return self.mean_head(h)

    def forward_with_std(
        self, proprio: torch.Tensor, sub_goal_flat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([proprio, sub_goal_flat], dim=-1)
        h = self.trunk(x)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(self.log_std_min, self.log_std_max)
        return mean, log_std

    def act(
        self,
        proprio: torch.Tensor,
        sub_goal_flat: torch.Tensor,
        deterministic: bool = False,
    ) -> torch.Tensor:
        mean, log_std = self.forward_with_std(proprio, sub_goal_flat)
        if deterministic:
            return torch.tanh(mean)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        a = normal.rsample()
        return torch.tanh(a)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


__all__ = ["LowLevelController"]