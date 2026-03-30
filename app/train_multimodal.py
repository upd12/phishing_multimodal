from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
import pandas as pd
import random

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


def run_epoch(model, loader, optimizer, criterion, device, train: bool = True):
    if train:
        model.train()
    else:
        model.eval()

    all_true = []
    # 分别收集三个分支的预测结果
    text_preds_all, image_preds_all, fusion_preds_all = [], [], []
    total_loss = 0.0
    feature_rows = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        images = batch["image"].to(device)
        labels = batch["label"].to(device)

        if train and optimizer is not None:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                images=images,
            )

            # 获取三个分支的输出
            text_logits = outputs["text_logits"]
            image_logits = outputs["image_logits"]
            fusion_logits = outputs["fusion_logits"]

            # 分别计算三个分支的 Loss
            t_loss = criterion(text_logits, labels)
            i_loss = criterion(image_logits, labels)
            f_loss = criterion(fusion_logits, labels)

            # 均衡训练，让文本和图像特征同时独立学习并融合
            # 【Exp A 配置】只让文本分支学习，屏蔽图像和融合
            loss = 1.0 * t_loss + 0.0 * i_loss + 0.0 * f_loss

            if train and optimizer is not None:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()

        # 脱离梯度环境，收集概率和预测值
        all_true.extend(labels.cpu().tolist())

        text_preds_all.extend(torch.argmax(text_logits.detach(), dim=1).cpu().tolist())
        image_preds_all.extend(torch.argmax(image_logits.detach(), dim=1).cpu().tolist())
        fusion_preds_all.extend(torch.argmax(fusion_logits.detach(), dim=1).cpu().tolist())

        text_probs = torch.softmax(text_logits.detach(), dim=1)[:, 1].cpu().tolist()
        image_probs = torch.softmax(image_logits.detach(), dim=1)[:, 1].cpu().tolist()
        fusion_probs = torch.softmax(fusion_logits.detach(), dim=1)[:, 1].cpu().tolist()

        batch_ids = batch.get("id", [str(i) for i in range(len(labels))])

        for i in range(len(labels)):
            feature_rows.append({
                "id": batch_ids[i],
                "label": int(labels[i].cpu().item()),
                "text_prob": float(text_probs[i]),
                "image_prob": float(image_probs[i]),
                "fusion_prob": float(fusion_probs[i]),
                "text_conf": float(max(text_probs[i], 1 - text_probs[i])),
                "image_conf": float(max(image_probs[i], 1 - image_probs[i])),
                "fusion_conf": float(max(fusion_probs[i], 1 - fusion_probs[i])),
            })

    # 分别计算三个分支的指标
    metrics = {
        "text": classification_metrics(all_true, text_preds_all),
        "image": classification_metrics(all_true, image_preds_all),
        "fusion": classification_metrics(all_true, fusion_preds_all)
    }

    return total_loss / max(len(loader), 1), metrics, all_true, fusion_preds_all, feature_rows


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
        print(f"Epoch {epoch}/{settings.epochs} | train_loss={train_loss:.4f}")
        # 分别打印三个分支的 Accuracy 和 Recall，方便观察变化
        print(
            f"  --> [Text]   Acc: {train_metrics['text']['accuracy']:.4f}, Recall: {train_metrics['text']['recall']:.4f}")
        print(
            f"  --> [Image]  Acc: {train_metrics['image']['accuracy']:.4f}, Recall: {train_metrics['image']['recall']:.4f}")
        print(
            f"  --> [Fusion] Acc: {train_metrics['fusion']['accuracy']:.4f}, Recall: {train_metrics['fusion']['recall']:.4f}")

    # 测试集最终评估
    print("\n" + "=" * 50)
    print("开始最终测试集评估...")
    test_loss, test_metrics, y_true, y_pred, test_features = run_epoch(
        model, test_loader, optimizer=None, criterion=criterion, device=device, train=False
    )
    _, _, _, _, train_features = run_epoch(
        model, train_loader, optimizer=None, criterion=criterion, device=device, train=False
    )

    print(f"test_loss={test_loss:.4f}")
    print("\n🏆 === 消融实验三大分支最终结果 ===")
    print(f"[Exp A: 纯文本分支] {test_metrics['text']}")
    print(f"[Exp B: 纯图像分支] {test_metrics['image']}")
    print(f"[Exp D: 完整融合层] {test_metrics['fusion']}")
    print("===================================\n")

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