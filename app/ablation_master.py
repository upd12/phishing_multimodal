from app.train_multimodal import main as train_main
import pandas as pd
from sklearn.metrics import accuracy_score


def run_ablation():
    # 定义 4 组消融实验的任务清单
    tasks = [
        {"name": "Exp_D_Full", "w": (1.0, 1.0, 1.0)},  # 完整模型
        {"name": "Exp_C_Base", "w": (1.0, 0.0, 0.0)},  # 无辅助监督
        # Exp A 和 B 其实可以从 Exp D 的结果里直接提取，不需要重跑
    ]

    summary = []

    for task in tasks:
        print(f"\n实验开始: {task['name']}...")
        train_main(weights=task['w'], exp_name=task['name'])

        # 读取刚跑完的结果
        df = pd.read_csv(f"artifacts/test_features_{task['name']}.csv")
        acc = accuracy_score(df['label'], (df['fusion_prob'] > 0.5).astype(int))
        summary.append({"实验": task['name'], "Accuracy": acc})

    # 最后从 Exp_D 中提取 A 和 B 的表现
    df_d = pd.read_csv("artifacts/test_features_Exp_D_Full.csv")
    summary.append(
        {"实验": "Exp_A_Text_Only", "Accuracy": accuracy_score(df_d['label'], (df_d['text_prob'] > 0.5).astype(int))})
    summary.append(
        {"实验": "Exp_B_Image_Only", "Accuracy": accuracy_score(df_d['label'], (df_d['image_prob'] > 0.5).astype(int))})

    # 打印最终对比表
    print("\n✨ 所有消融实验已完成！最终汇总：")
    print(pd.DataFrame(summary))


if __name__ == "__main__":
    run_ablation()