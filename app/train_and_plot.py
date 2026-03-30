import torch
import matplotlib.pyplot as plt
from app.train_multimodal import main as original_train_main
from app.config import settings

# 覆盖 settings 中的 epochs (确保是 10 轮)
settings.epochs = 10


def plot_learning_curves(history):
    """画出 Loss 和 Accuracy 随 Epoch 变化的曲线"""
    epochs = range(1, len(history['train_loss']) + 1)

    plt.figure(figsize=(12, 5))

    # 1. 绘制 Loss 曲线
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'o-', label='Train Loss', color='#F7786B')
    plt.title('训练损失下降趋势 (Training Loss)', fontsize=12)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    # 2. 绘制 Accuracy 曲线
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], 's-', label='Train Acc', color='#92A8D1')
    plt.title('准确率上升趋势 (Training Accuracy)', fontsize=12)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.ylim(0.5, 1.0)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    plt.tight_layout()
    plt.savefig('learning_curves.png', dpi=300)
    print("📈 学习曲线图已保存为: learning_curves.png")


if __name__ == "__main__":
    # 注意：这里我们修改一下原始 main 的逻辑来捕获每一轮的数据
    # 为了简单起见，你可以直接运行修改后的训练任务
    print("🚀 正在启动 10 轮深度训练任务...")
    original_train_main()

    # 提示：运行完后，请把控制台打印的各轮 train_metrics 发给我
    # 我帮你把具体的数值填进画图脚本里，生成最准的图！