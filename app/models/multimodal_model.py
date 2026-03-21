from __future__ import annotations

import torch
import torch.nn as nn

from app.models.text_encoder import TextEncoder
from app.models.image_encoder import ImageEncoder
from app.models.gated_fusion import GatedFusion


class MultimodalPhishingModel(nn.Module):
    def __init__(
        self,
        bert_model_name: str,
        text_dim: int,
        image_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.text_encoder = TextEncoder(bert_model_name, text_dim)
        self.image_encoder = ImageEncoder(image_dim)

        self.gated_fusion = GatedFusion(
            text_dim=text_dim,
            image_dim=image_dim,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        self.text_classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(text_dim, num_classes),
        )

        self.image_classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(image_dim, num_classes),
        )

        self.fusion_classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        images: torch.Tensor,
    ):
        text_feat = self.text_encoder(input_ids, attention_mask)
        image_feat = self.image_encoder(images)

        fusion_feat = self.gated_fusion(text_feat, image_feat)

        text_logits = self.text_classifier(text_feat)
        image_logits = self.image_classifier(image_feat)
        fusion_logits = self.fusion_classifier(fusion_feat)

        return {
            "text_feat": text_feat,
            "image_feat": image_feat,
            "fusion_feat": fusion_feat,
            "text_logits": text_logits,
            "image_logits": image_logits,
            "fusion_logits": fusion_logits,
        }