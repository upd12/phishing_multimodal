from __future__ import annotations

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from app.config import settings
from app.data.multimodal_dataset import MultimodalEmailDataset
from app.models.multimodal_model import MultimodalPhishingModel
from app.utils.metrics import classification_metrics, report_text

TEST_MANIFEST = "dataset/work/manifests/multimodal_test_200_balanced_main.csv"


def select_device():
    return torch.device("cuda" if torch.cuda.is_available() and settings.device != "cpu" else "cpu")


def build_model(device: torch.device):
    model = MultimodalPhishingModel(
        bert_model_name=settings.bert_model_name,
        text_dim=settings.text_feature_dim,
        image_dim=settings.image_feature_dim,
        hidden_dim=settings.fusion_hidden_dim,
        num_classes=settings.num_classes,
        dropout=settings.dropout,
    )
    return model.to(device)


def main():
    device = select_device()
    print(f"device = {device}")

    test_ds = MultimodalEmailDataset(TEST_MANIFEST)
    test_loader = DataLoader(
        test_ds,
        batch_size=settings.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    model = build_model(device)

    ckpt_path = settings.resolve_path(settings.multimodal_model_path)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    criterion = nn.CrossEntropyLoss()

    all_true, all_pred = [], []
    total_loss = 0.0
    feature_rows = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, images=images)
            text_logits = outputs["text_logits"]
            image_logits = outputs["image_logits"]
            fusion_logits = outputs["fusion_logits"]

            loss = criterion(fusion_logits, labels)
            total_loss += loss.item()

            preds = torch.argmax(fusion_logits, dim=1)
            all_true.extend(labels.cpu().tolist())
            all_pred.extend(preds.cpu().tolist())

            text_probs = torch.softmax(text_logits, dim=1)[:, 1].cpu().tolist()
            image_probs = torch.softmax(image_logits, dim=1)[:, 1].cpu().tolist()
            fusion_probs = torch.softmax(fusion_logits, dim=1)[:, 1].cpu().tolist()

            for i in range(len(labels)):
                feature_rows.append({
                    "id": batch["id"][i],
                    "label": int(labels[i].cpu().item()),
                    "text_prob": float(text_probs[i]),
                    "image_prob": float(image_probs[i]),
                    "fusion_prob": float(fusion_probs[i]),
                    "text_conf": float(max(text_probs[i], 1 - text_probs[i])),
                    "image_conf": float(max(image_probs[i], 1 - image_probs[i])),
                    "fusion_conf": float(max(fusion_probs[i], 1 - fusion_probs[i])),
                })

    metrics = classification_metrics(all_true, all_pred)

    print(f"medium_hard_test_loss={total_loss / max(len(test_loader), 1):.4f}")
    print(metrics)
    print(report_text(all_true, all_pred))

    medium_feat_path = settings.resolve_path(settings.artifacts_dir / "test_features_medium_hard.csv")
    pd.DataFrame(feature_rows).to_csv(medium_feat_path, index=False, encoding="utf-8-sig")
    print(f"Saved medium hard test features -> {medium_feat_path}")


if __name__ == "__main__":
    main()