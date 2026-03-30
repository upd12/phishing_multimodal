import torch
import torch.nn as nn

class GatedFusion(nn.Module):
    def __init__(
        self,
        text_dim: int,
        image_dim: int,
        hidden_dim: int,
        dropout: float = 0.3,
    ):
        super().__init__()

        # 1. 特征投影层：将 BERT(768) 和 ResNet(2048) 映射到统一的 hidden_dim
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )
        self.image_proj = nn.Sequential(
            nn.Linear(image_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )

        # 2. 单门控生成器：输入拼接特征，输出一个 0~1 的系数 g
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, 1),
            nn.Sigmoid()
        )

        # 3. 融合后的进一步提取层
        self.fusion_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim)
        )

    def forward(self, text_feat: torch.Tensor, image_feat: torch.Tensor) -> torch.Tensor:
        # 映射特征
        t = self.text_proj(text_feat)
        v = self.image_proj(image_feat)

        # 计算门控权重 g
        # 拼接后输入门控网络，得到 (batch_size, 1) 的权重
        joint = torch.cat([t, v], dim=1)
        g = self.gate(joint)

        # 标准动态融合公式：F = g * T + (1 - g) * V
        fused = g * t + (1 - g) * v

        # 最后通过 MLP 增强特征表达
        return self.fusion_mlp(fused)