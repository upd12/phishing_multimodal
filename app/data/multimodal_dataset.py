from pathlib import Path
from typing import Optional
import os

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from app.config import settings
from app.utils.text_image import build_image_transform, load_image_safe
from app.utils.io_utils import normalize_relative_path


class MultimodalEmailDataset(Dataset):
    def __init__(
            self,
            manifest_path: Path,
            tokenizer_name: Optional[str] = None,
            max_len: Optional[int] = None,
            image_size: Optional[int] = None,
    ):
        self.base_dir = settings.base_dir
        self.manifest_path = settings.resolve_path(manifest_path)

        print(f"[Dataset] 读取清单: {self.manifest_path}")
        df = pd.read_csv(self.manifest_path, encoding="utf-8-sig")
        print(f"[Dataset] 原始样本数: {len(df)}")

        needed_cols = ["id", "text_combined", "label", "image_path"]
        for col in needed_cols:
            if col not in df.columns:
                df[col] = ""

        df = df[needed_cols].copy()
        df["text_combined"] = df["text_combined"].fillna("").astype(str)
        df["image_path"] = df["image_path"].fillna("").astype(str)
        df["id"] = df["id"].fillna("").astype(str)
        df["label"] = df["label"].astype(int)

        self.samples = df.to_dict(orient="records")

        # === 核心修复逻辑开始 ===
        # 1. 获取模型路径并处理 Windows 路径歧义
        raw_path = tokenizer_name or settings.bert_model_name

        # 2. 转换为绝对路径字符串，这能强迫 transformers 识别为本地文件夹而非远程 Repo ID
        model_abs_path = os.path.abspath(raw_path)

        print(f"[*] 正在从本地路径加载 Tokenizer: {model_abs_path}")

        # 3. 检查关键文件是否存在，防止路径错误导致误报
        if not os.path.exists(os.path.join(model_abs_path, "config.json")):
            print(f"⚠️  警告: 在路径 {model_abs_path} 下未找到 config.json!")
            print(f"请检查文件夹内是否直接包含模型文件，而不是嵌套在子文件夹中。")

        # 4. 加载 Tokenizer，强制 local_files_only 绕过网络检查逻辑
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_abs_path,
            local_files_only=True,
            trust_remote_code=True,
            use_fast=False  # 多语言模型在 Windows 上建议关闭 Fast 模式以增强稳定性
        )
        # === 核心修复逻辑结束 ===

        self.max_len = max_len or settings.max_text_len
        self.image_size = image_size or settings.image_size
        self.image_transform = build_image_transform(self.image_size)

        print("[Dataset] 开始预编码文本...")
        texts = [s["text_combined"] for s in self.samples]

        encodings = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )

        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        print("[Dataset] 文本预编码完成")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        row = self.samples[idx]

        label = int(row["label"])
        text = row["text_combined"]

        image_path_raw = row["image_path"].strip()
        image_path = normalize_relative_path(self.base_dir, image_path_raw) if image_path_raw else Path("")

        image_tensor = load_image_safe(image_path, self.image_transform, self.image_size)

        return {
            "id": row["id"] if row["id"] else str(idx),
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "image": image_tensor,
            "label": torch.tensor(label, dtype=torch.long),
            "text": text,
            "image_path": str(image_path),
        }