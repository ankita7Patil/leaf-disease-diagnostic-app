from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import timm


class GatedFusionHybrid(nn.Module):
    def __init__(self, num_classes: int, fusion_dim: int = 512, dropout: float = 0.3) -> None:
        super().__init__()

        self.eff = timm.create_model(
            "efficientnet_b2",
            pretrained=False,
            num_classes=0,
            global_pool="avg",
        )

        self.swin = timm.create_model(
            "swin_tiny_patch4_window7_224",
            pretrained=False,
            num_classes=0,
            global_pool="avg",
        )

        self.eff_dim = self.eff.num_features
        self.swin_dim = self.swin.num_features

        self.eff_proj = nn.Linear(self.eff_dim, fusion_dim)
        self.swin_proj = nn.Linear(self.swin_dim, fusion_dim)

        self.gate = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        eff_feat = self.eff(x)
        swin_feat = self.swin(x)

        eff_feat = self.eff_proj(eff_feat)
        swin_feat = self.swin_proj(swin_feat)

        gate = self.gate(torch.cat([eff_feat, swin_feat], dim=1))
        fused = gate * eff_feat + (1.0 - gate) * swin_feat
        return self.classifier(fused)


def load_hybrid_checkpoint(
    checkpoint_path: Path,
    num_classes: int,
    device: torch.device,
) -> tuple[nn.Module, dict]:
    model = GatedFusionHybrid(num_classes=num_classes).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if "model_state" not in checkpoint:
        raise ValueError("Checkpoint does not contain 'model_state'. Use the hybrid training checkpoint.")

    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint
