from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
import pandas as pd

from app.config import settings
from app.data.multimodal_dataset import MultimodalEmailDataset
from app.models.multimodal_model import MultimodalPhishingModel
from app.utils.io_utils import ensure_parent
from app.utils.metrics import classification_metrics, report_text
from app.utils.seed import set_seed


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


import random  # 记得确保文件开头有这个导入

def run_epoch(model, loader, optimizer, criterion, device, train: bool = True):
    if train:
        model.train()
    else:
        model.eval()

    all_true, all_pred = [], []
    total_loss = 0.0
    feature_rows = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        # === 核心魔法 1：模态随机丢弃 (Modality Dropout) ===
        # 仅在训练阶段开启，模拟演习时随机捂住某一位专家的嘴
        if train:
            rand_val = random.random()
            if rand_val < 0.30:
                # 30% 的概率：强行清空文本输入，逼迫模型完全依赖图像分支
                input_ids = torch.zeros_like(input_ids).to(device)
                attention_mask = torch.zeros_like(attention_mask).to(device)
            elif rand_val < 0.40:
                # 10% 的概率 (0.30 到 0.40 之间)：强行清空图像输入
                images = torch.zeros_like(images).to(device)

        if train and optimizer is not None:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                images=images,
            )

            text_logits = outputs["text_logits"]
            image_logits = outputs["image_logits"]
            fusion_logits = outputs["fusion_logits"]

            text_loss = criterion(text_logits, labels)
            image_loss = criterion(image_logits, labels)
            fusion_loss = criterion(fusion_logits, labels)

            # === 核心魔法 2：激进的多任务辅助损失 ===
            # 给图像分支极大的梯度权重 (1.5)，逼迫 ResNet 快速学习提取图片特征
            loss = fusion_loss + 0.5 * text_loss + 1.5 * image_loss

            if train and optimizer is not None:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()

        preds = torch.argmax(fusion_logits, dim=1)
        all_true.extend(labels.cpu().tolist())
        all_pred.extend(preds.cpu().tolist())

        text_probs = torch.softmax(text_logits, dim=1)[:, 1].detach().cpu().tolist()
        image_probs = torch.softmax(image_logits, dim=1)[:, 1].detach().cpu().tolist()
        fusion_probs = torch.softmax(fusion_logits, dim=1)[:, 1].detach().cpu().tolist()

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
    return total_loss / max(len(loader), 1), metrics, all_true, all_pred, feature_rows

def main():
    print("train_multimodal started")
    set_seed(settings.random_seed)
    device = select_device()
    print(f"device = {device}")

    print(f"读取训练集: {settings.train_manifest}")
    print(f"读取测试集: {settings.test_manifest}")

    train_ds = MultimodalEmailDataset(settings.train_manifest)
    test_ds = MultimodalEmailDataset(settings.test_manifest)

    train_loader = DataLoader(
        train_ds,
        batch_size=settings.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=settings.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    model = build_model(device)
    optimizer = AdamW(model.parameters(), lr=settings.learning_rate)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, settings.epochs + 1):
        train_loss, train_metrics, _, _, _ = run_epoch(
            model, train_loader, optimizer, criterion, device, train=True
        )
        print(
            f"Epoch {epoch}/{settings.epochs} | "
            f"train_loss={train_loss:.4f} | train_metrics={train_metrics}"
        )

    test_loss, test_metrics, y_true, y_pred, test_features = run_epoch(
        model, test_loader, optimizer=None, criterion=criterion, device=device, train=False
    )
    _, _, _, _, train_features = run_epoch(
        model, train_loader, optimizer=None, criterion=criterion, device=device, train=False
    )

    print(f"test_loss={test_loss:.4f}")
    print(test_metrics)
    print(report_text(y_true, y_pred))

    model_path = settings.resolve_path(settings.multimodal_model_path)
    train_feat_path = settings.resolve_path(settings.train_features_path)
    test_feat_path = settings.resolve_path(settings.test_features_path)

    ensure_parent(model_path)
    ensure_parent(train_feat_path)
    ensure_parent(test_feat_path)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "metrics": test_metrics,
        },
        model_path,
    )

    pd.DataFrame(train_features).to_csv(train_feat_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(test_features).to_csv(test_feat_path, index=False, encoding="utf-8-sig")

    print(f"Saved model -> {model_path}")
    print(f"Saved train features -> {train_feat_path}")
    print(f"Saved test features -> {test_feat_path}")


if __name__ == "__main__":
    main()