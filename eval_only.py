import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, f1_score

# 1. 读取你刚才跑完 15 轮生成的测试结果
df = pd.read_csv("artifacts/test_features.csv")
y_true = df['label']

def get_metrics(probs, name):
    preds = (probs > 0.5).astype(int)
    acc = accuracy_score(y_true, preds)
    rec = recall_score(y_true, preds)
    f1 = f1_score(y_true, preds)
    return {"实验组": name, "Accuracy": acc, "Recall": rec, "F1": f1}

# 2. 提取三组数据
results = []
results.append(get_metrics(df['text_prob'], "Exp A: 仅文本分支"))
results.append(get_metrics(df['image_prob'], "Exp B: 仅图像分支"))
results.append(get_metrics(df['fusion_prob'], "Exp D: 完整融合模型"))

# 3. 打印对比表格
res_df = pd.DataFrame(results)
print("\n📊 消融实验对比结果 (直接从模型输出提取):")
print(res_df.to_string(index=False))