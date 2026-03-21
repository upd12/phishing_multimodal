from __future__ import annotations

import joblib
import pandas as pd

from app.config import settings
from app.utils.metrics import classification_metrics, report_text


META_FEATURE_COLUMNS = [
    "text_prob",
    "image_prob",
    "fusion_prob",
    "text_conf",
    "image_conf",
    "fusion_conf",
]


def main():
    medium_feat_path = settings.resolve_path(settings.artifacts_dir / "test_features_medium_hard.csv")
    meta_model_path = settings.resolve_path(settings.meta_model_path)

    print(f"读取中等难度测试特征: {medium_feat_path}")
    test_df = pd.read_csv(medium_feat_path, encoding="utf-8-sig")

    model = joblib.load(meta_model_path)

    X_test = test_df[META_FEATURE_COLUMNS]
    y_test = test_df["label"].astype(int)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = classification_metrics(y_test.tolist(), y_pred.tolist())
    print("Meta classifier medium-hard evaluation:")
    print(metrics)
    print(report_text(y_test.tolist(), y_pred.tolist()))

    out_path = settings.resolve_path(settings.artifacts_dir / "meta_test_predictions_medium_hard.csv")
    result_df = test_df.copy()
    result_df["meta_prob"] = y_prob
    result_df["meta_pred"] = y_pred
    result_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved medium-hard meta predictions -> {out_path}")


if __name__ == "__main__":
    main()