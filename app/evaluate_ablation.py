import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 读取最新生成的测试特征
file_path = "artifacts/test_features.csv"

try:
    df = pd.read_csv(file_path)
    y_true = df['label']


    def calculate_metrics(probs, name):
        preds = (probs > 0.5).astype(int)
        return {
            "实验组": name,
            "Accuracy": accuracy_score(y_true, preds),
            "Precision": precision_score(y_true, preds),
            "Recall": recall_score(y_true, preds),
            "F1-Score": f1_score(y_true, preds)
        }


    results = []
    results.append(calculate_metrics(df['text_prob'], "Exp A: 仅文本分支 (Text-Only)"))
    results.append(calculate_metrics(df['image_prob'], "Exp B: 仅图像分支 (Image-Only)"))
    results.append(calculate_metrics(df['fusion_prob'], "Exp D: 完整融合模型 (Proposed)"))

    res_df = pd.DataFrame(results)
    print("\n✅ 最新消融实验 A/B/D 结果提取完成：")
    print("-" * 70)
    print(res_df.to_string(index=False))
    print("-" * 70)

    res_df.to_csv("artifacts/ablation_summary_NEW.csv", index=False)
    print("结果已保存至 artifacts/ablation_summary_NEW.csv")

except FileNotFoundError:
    print(f"❌ 错误：找不到文件 {file_path}")