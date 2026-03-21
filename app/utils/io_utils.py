from pathlib import Path
from typing import Iterable


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def file_exists(path: Path) -> bool:
    return path.exists() and path.is_file()


def normalize_relative_path(base_dir: Path, raw_path: str | Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def list_image_files(folder: Path) -> list[Path]:
    exts = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts])
