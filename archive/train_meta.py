from __future__ import annotations

import joblib
import pandas as pd
from xgboost import XGBClassifier

from app.config import settings
from app.utils.io_utils import ensure_parent
from app.utils.metrics import classification_metrics, report_text


META_FEATURE_COLUMNS = [
    "text_prob",
    "image_prob",
    "fusion_prob",
    "text_conf",
    "image_conf",
    "fusion_conf",
]


def load_features(path):
    path = settings.resolve_path(path)
    df = pd.read_csv(path, encoding="utf-8-sig")
    return df


def main():
    train_path = settings.resolve_path(settings.train_features_path)
    test_path = settings.resolve_path(settings.test_features_path)
    meta_model_path = settings.resolve_path(settings.meta_model_path)

    print(f"读取训练特征: {train_path}")
    train_df = load_features(train_path)

    print(f"读取测试特征: {test_path}")
    test_df = load_features(test_path)

    for col in META_FEATURE_COLUMNS + ["label"]:
        if col not in train_df.columns:
            raise ValueError(f"训练特征缺少列: {col}")
        if col not in test_df.columns:
            raise ValueError(f"测试特征缺少列: {col}")

    X_train = train_df[META_FEATURE_COLUMNS]
    y_train = train_df["label"].astype(int)

    X_test = test_df[META_FEATURE_COLUMNS]
    y_test = test_df["label"].astype(int)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=settings.random_seed,
        use_label_encoder=False,
    )

    print("开始训练 XGBoost 元分类器...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = classification_metrics(y_test.tolist(), y_pred.tolist())

    print("XGBoost 元分类器测试结果：")
    print(metrics)
    print(report_text(y_test.tolist(), y_pred.tolist()))

    # 保存预测结果
    result_df = test_df.copy()
    result_df["meta_prob"] = y_prob
    result_df["meta_pred"] = y_pred

    ensure_parent(meta_model_path)
    joblib.dump(model, meta_model_path)

    result_path = settings.resolve_path(settings.artifacts_dir / "meta_test_predictions.csv")
    result_df.to_csv(result_path, index=False, encoding="utf-8-sig")

    print(f"Saved meta model -> {meta_model_path}")
    print(f"Saved meta predictions -> {result_path}")


if __name__ == "__main__":
    main()