from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from app.config import settings
from app.utils.io_utils import normalize_relative_path
from app.utils.text_image import build_image_transform, load_image_safe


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

        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name or settings.bert_model_name,
            local_files_only=True
        )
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