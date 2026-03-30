import json
import csv
import os
import random

# ================= 配置区 =================
# 1. 文本路径 (指向你 dataset/raw_text 里的文件)
PHISH_JSONL = "./dataset/raw_text/datacon2023_1.jsonl"
HAM_JSONL = "./dataset/raw_text/CEAS_08_0.jsonl"

# 2. 图像文件夹路径
PHISH_IMG_DIR = "./dataset/external_images/phishing_site_1"
HAM_IMG_DIR = "./dataset/external_images/genuine_site_0"

# 3. 输出文件名
TRAIN_CSV = "train_dataset_800.csv"
TEST_CSV = "test_dataset_200.csv"
# ==========================================

def get_image_list(path):
    return [os.path.join(path, f).replace('\\', '/') for f in os.listdir(path)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

def load_all_texts(jsonl_path, is_phish=True):
    texts = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            if is_phish: # datacon 格式
                subj = data.get("Metadata", {}).get("Subject", "")
                body = data.get("Body", {}).get("text", "")
            else: # CEAS 格式
                subj = data.get("subject", "")
                body = data.get("body", "")
            full_text = f"Subject: {subj} | Content: {body}".strip().replace('\n', ' ')[:1000]
            texts.append(full_text)
    return texts

print("📦 正在加载素材...")
# 加载并打乱图片
phish_imgs = get_image_list(PHISH_IMG_DIR)
ham_imgs = get_image_list(HAM_IMG_DIR)
random.shuffle(phish_imgs)
random.shuffle(ham_imgs)

# 加载并打乱文本
phish_texts = load_all_texts(PHISH_JSONL, True)
ham_texts = load_all_texts(HAM_JSONL, False)
random.shuffle(phish_texts)
random.shuffle(ham_texts)

# 确保图片够用
if len(phish_imgs) < 500 or len(ham_imgs) < 500:
    print(f"❌ 错误：图片数量不足！当前钓鱼图 {len(phish_imgs)}，正常图 {len(ham_imgs)}")
    exit()

# --- 开始构建数据对 ---
# 1. 抽取 500 对钓鱼数据 (Label: 1)
phish_pairs = []
for i in range(500):
    phish_pairs.append([phish_texts[i], phish_imgs[i], 1])

# 2. 抽取 500 对正常数据 (Label: 0)
ham_pairs = []
for i in range(500):
    ham_pairs.append([ham_texts[i], ham_imgs[i], 0])

# --- 按照 4:1 比例切分训练和测试集 ---
# 训练集：400 钓鱼 + 400 正常
train_data = phish_pairs[:400] + ham_pairs[:400]
# 测试集：100 钓鱼 + 100 正常
test_data = phish_pairs[400:500] + ham_pairs[400:500]

# 打乱最终结果，防止模型学习到顺序
random.shuffle(train_data)
random.shuffle(test_data)

# --- 保存为 CSV ---
def save_csv(filename, data):
    with open(filename, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["text", "image_path", "label"])
        writer.writerows(data)

save_csv(TRAIN_CSV, train_data)
save_csv(TEST_CSV, test_data)

print(f"✅ 构建完成！")
print(f"🔥 训练集: {TRAIN_CSV} (800条，正负1:1)")
print(f"🔍 测试集: {TEST_CSV} (200条，正负1:1)")