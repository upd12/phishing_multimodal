from __future__ import annotations

import torch
import torch.nn as nn


class GatedFusion(nn.Module):
    def __init__(
        self,
        text_dim: int,
        image_dim: int,
        hidden_dim: int,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )

        self.image_proj = nn.Sequential(
            nn.Linear(image_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )

        self.text_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )

        self.image_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )

        self.fusion_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )

        self.image_residual_scale = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))

    def forward(self, text_feat: torch.Tensor, image_feat: torch.Tensor) -> torch.Tensor:
        t = self.text_proj(text_feat)
        v = self.image_proj(image_feat)

        joint = torch.cat([t, v], dim=1)

        g_t = self.text_gate(joint)
        g_v = self.image_gate(joint)

        t_hat = g_t * t
        v_hat = g_v * v

        fused = self.fusion_mlp(torch.cat([t_hat, v_hat], dim=1))
        fused = fused + self.image_residual_scale * v_hat

        return fused