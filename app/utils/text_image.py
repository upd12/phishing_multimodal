from pathlib import Path
from typing import Tuple
from PIL import Image
from torchvision import transforms


def build_image_transform(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_image_safe(image_path: Path, transform, image_size: int = 224):
    try:
        image = Image.open(image_path).convert('RGB')
        return transform(image)
    except Exception:
        return transforms.ToTensor()(Image.new('RGB', (image_size, image_size), color=(255, 255, 255)))
