from torchvision import models
import torch.nn as nn

class ImageEncoder(nn.Module):
    def __init__(self, output_dim: int):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.proj = nn.Linear(in_features, output_dim)

    def forward(self, x):
        feat = self.backbone(x)
        return self.proj(feat)