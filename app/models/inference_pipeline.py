from __future__ import annotations

from pathlib import Path
from typing import Any
import joblib
import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer

from app.config import settings
from app.models.multimodal_model import MultimodalPhishingModel
from app.utils.io_utils import file_exists
from app.utils.text_image import build_image_transform


class InferencePipeline:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() and settings.device != 'cpu' else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(settings.bert_model_name)
        self.transform = build_image_transform(settings.image_size)
        self.model = None
        self.meta_model = None
        self.model_loaded = False
        self.meta_loaded = False
        self._load_models()

    def _build_model(self) -> MultimodalPhishingModel:
        return MultimodalPhishingModel(
            bert_model_name=settings.bert_model_name,
            text_dim=settings.text_feature_dim,
            image_dim=settings.image_feature_dim,
            hidden_dim=settings.fusion_hidden_dim,
            num_classes=settings.num_classes,
            dropout=settings.dropout,
        )

    def _load_models(self) -> None:
        model_path = settings.resolve_path(settings.multimodal_model_path)
        meta_path = settings.resolve_path(settings.meta_model_path)

        if file_exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model = self._build_model().to(self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            self.model_loaded = True

        if file_exists(meta_path):
            self.meta_model = joblib.load(meta_path)
            self.meta_loaded = True

    def _heuristic_score(self, text: str) -> tuple[float, list[str]]:
        keywords = ['verify', 'password', 'login', 'urgent', 'account', 'payment', 'invoice', 'security', 'confirm', 'suspended']
        lower = text.lower()
        hit = [k for k in keywords if k in lower]
        score = min(0.95, 0.08 * len(hit))
        return score, hit

    def predict(self, text: str, image_path: str | Path | None = None) -> dict[str, Any]:
        if not self.model_loaded:
            score, signals = self._heuristic_score(text)
            return {
                'mode': 'heuristic',
                'label': 'phishing' if score >= 0.5 else 'ham',
                'risk_score': round(score, 4),
                'signals': signals,
                'model_loaded': False,
                'meta_loaded': False,
            }

        tokenized = self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=settings.max_text_len,
            return_tensors='pt',
        )
        input_ids = tokenized['input_ids'].to(self.device)
        attention_mask = tokenized['attention_mask'].to(self.device)

        if image_path and Path(image_path).exists():
            image = Image.open(image_path).convert('RGB')
        else:
            image = Image.new('RGB', (settings.image_size, settings.image_size), color=(255, 255, 255))

        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, images=image_tensor)
            text_prob = torch.softmax(outputs['text_logits'], dim=1)[0, 1].item()
            image_prob = torch.softmax(outputs['image_logits'], dim=1)[0, 1].item()
            fusion_prob = torch.softmax(outputs['fusion_logits'], dim=1)[0, 1].item()

        final_prob = fusion_prob
        mode = 'fusion_model'

        if self.meta_loaded:
            meta_x = np.array([[text_prob, image_prob, fusion_prob, max(text_prob, 1-text_prob), max(image_prob, 1-image_prob), max(fusion_prob, 1-fusion_prob)]])
            final_prob = float(self.meta_model.predict_proba(meta_x)[0, 1])
            mode = 'fusion_plus_xgboost'

        return {
            'mode': mode,
            'label': 'phishing' if final_prob >= 0.5 else 'ham',
            'risk_score': round(final_prob, 4),
            'text_prob': round(text_prob, 4),
            'image_prob': round(image_prob, 4),
            'fusion_prob': round(fusion_prob, 4),
            'model_loaded': self.model_loaded,
            'meta_loaded': self.meta_loaded,
        }
