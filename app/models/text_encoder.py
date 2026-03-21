import torch.nn as nn
from transformers import AutoModel

class TextEncoder(nn.Module):
    def __init__(self, model_name: str, output_dim: int):
        super().__init__()
        self.bert = AutoModel.from_pretrained(
            model_name,
            local_files_only=True
        )
        hidden_size = self.bert.config.hidden_size
        self.proj = nn.Linear(hidden_size, output_dim)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_feat = outputs.last_hidden_state[:, 0, :]
        return self.proj(cls_feat)