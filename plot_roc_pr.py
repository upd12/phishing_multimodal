import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
import os

# 1. 设置中文字体和高清样式
plt.rcParams['font.sans-serif'] = ['SimHei']  # 如果报错找不到字体，可换为 'Microsoft YaHei' 或直接注释掉本行使用英文
plt.rcParams['axes.unicode_minus'] = False

# 2. 读取测试集预测概率
file_path = 'artifacts/test_features.csv'
if not os.path.exists(file_path):
    print(f"❌ 找不到文件 {file_path}，请确保路径正确！")
    exit()

df = pd.read_csv(file_path)
y_true = df['label']

# ★ 修改点：这里只提取融合分支的概率 ★
probs = {
    '多模态融合模型 (Proposed Fusion)': df['fusion_prob']
}

# 设置线条颜色 (经典的学术红)
colors = {'多模态融合模型 (Proposed Fusion)': '#C44E52'}

# 3. 创建 1x2 的画布 (左边ROC，右边PR)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), dpi=300)

# ====================
# 图 1: ROC 曲线
# ====================
for name, y_prob in probs.items():
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    # 画出 ROC 曲线并填充下方区域，增加美观度
    ax1.plot(fpr, tpr, color=colors[name], lw=2.5,
             label=f'{name}\n(AUC = {roc_auc:.4f})')
    ax1.fill_between(fpr, tpr, color=colors[name], alpha=0.1)

ax1.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--') # 对角线(瞎猜线)
ax1.set_xlim([-0.02, 1.0])
ax1.set_ylim([0.0, 1.05])
ax1.set_xlabel('假阳性率 (False Positive Rate)', fontsize=13)
ax1.set_ylabel('真阳性率 (True Positive Rate)', fontsize=13)
ax1.set_title('ROC 曲线 (Receiver Operating Characteristic)', fontsize=15, pad=15)
ax1.legend(loc="lower right", fontsize=12)
ax1.grid(True, linestyle='--', alpha=0.6)

# ====================
# 图 2: PR 曲线 (Precision-Recall)
# ====================
for name, y_prob in probs.items():
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    # 画出 PR 曲线并填充下方区域
    ax2.plot(recall, precision, color=colors[name], lw=2.5,
             label=f'{name}\n(AP = {pr_auc:.4f})')
    ax2.fill_between(recall, precision, color=colors[name], alpha=0.1)

# PR曲线的基线是正样本的比例
baseline = sum(y_true) / len(y_true)
ax2.plot([0, 1], [baseline, baseline], color='gray', lw=1.5, linestyle='--')
ax2.set_xlim([-0.02, 1.0])
ax2.set_ylim([0.0, 1.05])
ax2.set_xlabel('召回率 (Recall)', fontsize=13)
ax2.set_ylabel('精确率 (Precision)', fontsize=13)
ax2.set_title('PR 曲线 (Precision-Recall Curve)', fontsize=15, pad=15)
ax2.legend(loc="lower left", fontsize=12)
ax2.grid(True, linestyle='--', alpha=0.6)

# 4. 调整布局并保存
plt.tight_layout()
save_path = 'roc_pr_curves_fusion_only.png'
plt.savefig(save_path)
print(f"✅ 单独的融合模型 ROC 和 PR 曲线已成功绘制并保存至: {save_path}")