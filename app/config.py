from pathlib import Path
from typing import Union

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "多模态钓鱼邮件检测系统"
    debug: bool = False
    base_dir: Path = Path(__file__).resolve().parents[1]

    train_manifest: Path = Path("dataset/work/manifests/multimodal_train_1000.csv")
    test_manifest: Path = Path("dataset/work/manifests/multimodal_test_200_balanced_main.csv")

    bert_model_name: str = "bert-base-uncased"
    max_text_len: int = 128
    image_size: int = 224
    batch_size: int = 4
    epochs: int = 3
    learning_rate: float = 2e-5

    text_feature_dim: int = 256
    image_feature_dim: int = 256
    fusion_hidden_dim: int = 256
    num_classes: int = 2
    dropout: float = 0.3
    random_seed: int = 42
    device: str = "cpu"

    artifacts_dir: Path = Path("artifacts")
    multimodal_model_path: Path = Path("artifacts/multimodal_model.pt")
    train_features_path: Path = Path("artifacts/train_features.csv")
    test_features_path: Path = Path("artifacts/test_features.csv")
    meta_model_path: Path = Path("artifacts/meta_xgboost.joblib")
    upload_dir: Path = Path("artifacts/uploads")

    def resolve_path(self, path_value: Union[str, Path]) -> Path:
        path_value = Path(path_value)
        if path_value.is_absolute():
            return path_value
        return (self.base_dir / path_value).resolve()


settings = Settings()