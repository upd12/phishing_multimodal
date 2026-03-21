from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from app.config import settings
from app.data.multimodal_dataset import MultimodalEmailDataset
from app.models.multimodal_model import MultimodalPhishingModel
from app.utils.metrics import classification_metrics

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


def evaluate_mode(model, dataloader, device, mode="full"):
    model.eval()
    all_true, all_pred = [], []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            # 核心原理：根据不同模式，动态“蒙上专家的眼睛”
            if mode == "text_only":
                # 屏蔽图像：将图像张量全部置为 0，视觉专家提交白卷
                images = torch.zeros_like(images).to(device)
            elif mode == "image_only":
                # 屏蔽文本：将文本的 input_ids 全部置为 0，阅读专家提交白卷
                input_ids = torch.zeros_like(input_ids).to(device)
                attention_mask = torch.zeros_like(attention_mask).to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, images=images)
            fusion_logits = outputs["fusion_logits"]

            preds = torch.argmax(fusion_logits, dim=1)
            all_true.extend(labels.cpu().tolist())
            all_pred.extend(preds.cpu().tolist())

    metrics = classification_metrics(all_true, all_pred)
    return metrics


def main():
    device = select_device()
    print(f"========== 开始消融实验 (Ablation Study) ==========")
    print(f"[Info] 测试设备: {device}")

    # 加载数据集
    test_ds = MultimodalEmailDataset(TEST_MANIFEST)
    test_loader = DataLoader(
        test_ds,
        batch_size=settings.batch_size,
        shuffle=False,
        num_workers=0
    )

    # 加载已经训练好的最优模型
    model = build_model(device)
    ckpt_path = settings.resolve_path(settings.multimodal_model_path)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    print("[Info] 完整模型权重加载成功！\n")

    # 1. 测试完整多模态 (Full)
    print(">>> 正在评估: 完整多模态模型 (Text + Image)")
    metrics_full = evaluate_mode(model, test_loader, device, mode="full")

    # 2. 测试纯文本 (Text Only)
    print(">>> 正在评估: 纯文本模型 (屏蔽图像特征)")
    metrics_text = evaluate_mode(model, test_loader, device, mode="text_only")

    # 3. 测试纯图像 (Image Only)
    print(">>> 正在评估: 纯图像模型 (屏蔽文本特征)")
    metrics_image = evaluate_mode(model, test_loader, device, mode="image_only")

    # 打印最终可直接复制进论文的 Markdown/文本表格
    print("\n========== 消融实验结果对比 (Ablation Study) ==========")
    print(f"{'模型配置':<22} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 75)
    print(
        f"{'纯图像 (Image Only)':<18} | {metrics_image['accuracy']:<10.4f} | {metrics_image['precision']:<10.4f} | {metrics_image['recall']:<10.4f} | {metrics_image['f1']:<10.4f}")
    print(
        f"{'纯文本 (Text Only)':<19} | {metrics_text['accuracy']:<10.4f} | {metrics_text['precision']:<10.4f} | {metrics_text['recall']:<10.4f} | {metrics_text['f1']:<10.4f}")
    print(
        f"{'多模态融合 (Full Model)':<16} | {metrics_full['accuracy']:<10.4f} | {metrics_full['precision']:<10.4f} | {metrics_full['recall']:<10.4f} | {metrics_full['f1']:<10.4f}")
    print("===========================================================================")


if __name__ == "__main__":
    main()