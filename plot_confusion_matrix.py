import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os

# 1. 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 或 'Microsoft YaHei'
plt.rcParams['axes.unicode_minus'] = False

# 2. 读取数据
file_path = 'artifacts/test_features.csv'
if not os.path.exists(file_path):
    print(f"❌ 找不到文件 {file_path}，请确保路径正确！")
    exit()

df = pd.read_csv(file_path)
y_true = df['label']
# 将融合概率转化为 0 或 1 的预测结果 (阈值设为0.5)
y_pred = (df['fusion_prob'] > 0.5).astype(int)

# 3. 计算混淆矩阵
cm = confusion_matrix(y_true, y_pred)

# 4. 开始画图
plt.figure(figsize=(8, 6), dpi=300)

# 使用 seaborn 画热力图，颜色越深代表数量越多
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['正常邮件 (0)', '钓鱼邮件 (1)'],
            yticklabels=['正常邮件 (0)', '钓鱼邮件 (1)'],
            annot_kws={"size": 18}) # 调整数字大小

plt.ylabel('真实类别 (True Label)', fontsize=14)
plt.xlabel('预测类别 (Predicted Label)', fontsize=14)
plt.title('多模态融合模型混淆矩阵 (Confusion Matrix)', fontsize=16, pad=20)

plt.tight_layout()
save_path = 'confusion_matrix_fusion.png'
plt.savefig(save_path)
print(f"✅ 混淆矩阵已成功绘制并保存至: {save_path}")