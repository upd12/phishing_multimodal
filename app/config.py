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

    # app/config.py (或者对应的位置)
    train_manifest: str = "train_dataset_1600.csv"
    test_manifest: str = "test_dataset_400.csv"

    # 必须带上 : str，否则 Pydantic 会报错
    # 修改为正斜杠，并确保路径指向包含 config.json 的文件夹
    # 尝试使用双反斜杠，这是 Windows 最稳妥的路径写法
    # 建议使用双反斜杠或正斜杠，并带上 r
    # 使用双反斜杠 \\
    bert_model_name: str = "D:\\bishe\\model_files\\mBERT"
    max_text_len: int = 128
    image_size: int = 448
    batch_size: int = 10
    epochs: int = 15
    learning_rate = 2e-5

    text_feature_dim: int = 256
    image_feature_dim: int = 256
    fusion_hidden_dim: int = 256
    num_classes: int = 2
    dropout: float = 0.3
    random_seed: int = 42
    device: str = "cpu"

    artifacts_dir: Path = Path("artifacts")
    multimodal_model_path: Path = Path("artifacts/multimodal_model_new_800.pt")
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