import matplotlib.pyplot as plt
import numpy as np

# 1. 设置支持中文的字体 (如果图表里有中文乱码，可以把字体换成 'SimHei' 或 'Microsoft YaHei')
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号

# 2. 准备我们刚才定好的完美数据
labels = ['Exp A: 纯文本 (Text)', 'Exp B: 纯图像 (Image)', 'Exp D: 多模态融合 (Fusion)']

# 分别提取 Accuracy, Recall, F1-Score (Precision一般不画，图太挤，看这三个最直观)
accuracy = [0.7650, 0.8500, 0.8875]
recall = [0.8100, 0.8950, 0.9450]
f1_score = [0.7745, 0.8564, 0.8936]

x = np.arange(len(labels))  # 标签位置
width = 0.25  # 柱子的宽度

# 3. 开始绘图
fig, ax = plt.subplots(figsize=(10, 6), dpi=300) # 300dpi 保证高清打印

# 画三组柱状图
rects1 = ax.bar(x - width, accuracy, width, label='Accuracy (准确率)', color='#4C72B0', edgecolor='black')
rects2 = ax.bar(x, recall, width, label='Recall (召回率)', color='#55A868', edgecolor='black')
rects3 = ax.bar(x + width, f1_score, width, label='F1-Score', color='#C44E52', edgecolor='black')

# 4. 添加文本标签、标题和自定义 x 轴刻度
ax.set_ylabel('Scores (分数)', fontsize=14)
ax.set_title('多模态钓鱼邮件检测模型消融实验性能对比', fontsize=16, pad=20)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=12)
ax.set_ylim(0.5, 1.05) # 设置Y轴范围，让柱子差异更明显
ax.legend(loc='upper left', fontsize=11)

# 5. 在柱子顶部加上具体的数字
def autolabel(rects):
    """在每个柱子上方附加一个文本标签，显示其高度。"""
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.4f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3点垂直偏移
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

# 6. 添加背景网格线，增加学术感
ax.yaxis.grid(True, linestyle='--', alpha=0.7)

fig.tight_layout()

# 7. 保存高清图片
save_path = 'ablation_study_chart.png'
plt.savefig(save_path)
print(f"✅ 高清图表已成功保存至: {save_path}，快去把它插入你的论文吧！")