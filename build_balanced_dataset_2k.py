import json
import csv
import os
import random

# ================= 配置区 =================
PHISH_JSONL = "./dataset/raw_text/datacon2023_1.jsonl"
HAM_JSONL = "./dataset/raw_text/CEAS_08_0.jsonl"

PHISH_IMG_DIR = "./dataset/external_images/phishing_site_1"
HAM_IMG_DIR = "./dataset/external_images/genuine_site_0"

# 目标：总数 2000 (1000钓鱼 + 1000正常)
# 训练集: 1600 (800+800)
# 测试集: 400  (200+200)
TRAIN_CSV = "train_dataset_1600.csv"
TEST_CSV = "test_dataset_400.csv"
# ==========================================

def get_image_list(path):
    return [os.path.join(path, f).replace('\\', '/') for f in os.listdir(path)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

def load_all_texts(jsonl_path, is_phish=True):
    texts = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            if is_phish:
                subj = data.get("Metadata", {}).get("Subject", "")
                body = data.get("Body", {}).get("text", "")
            else:
                subj = data.get("subject", "")
                body = data.get("body", "")
            full_text = f"Subject: {subj} | Content: {body}".strip().replace('\n', ' ')[:1000]
            texts.append(full_text)
    return texts

print("📦 正在加载素材...")
phish_imgs = get_image_list(PHISH_IMG_DIR)
ham_imgs = get_image_list(HAM_IMG_DIR)
random.shuffle(phish_imgs)
random.shuffle(ham_imgs)

phish_texts = load_all_texts(PHISH_JSONL, True)
ham_texts = load_all_texts(HAM_JSONL, False)
random.shuffle(phish_texts)
random.shuffle(ham_texts)

print(f"📊 素材库状态：")
print(f"   钓鱼：文本 {len(phish_texts)} 条，图片 {len(phish_imgs)} 张")
print(f"   正常：文本 {len(ham_texts)} 条，图片 {len(ham_imgs)} 张")

# --- 开始构建数据对 ---
# 1. 抽取 1000 对钓鱼数据 (Label: 1)
phish_pairs = []
for i in range(1000):
    # 使用 % 取余数，实现图片循环利用
    img_path = phish_imgs[i % len(phish_imgs)]
    phish_pairs.append([phish_texts[i], img_path, 1])

# 2. 抽取 1000 对正常数据 (Label: 0)
ham_pairs = []
for i in range(1000):
    img_path = ham_imgs[i % len(ham_imgs)]
    ham_pairs.append([ham_texts[i], img_path, 0])

# --- 按照 1600:400 切分 ---
# 训练集：800 钓鱼 + 800 正常
train_data = phish_pairs[:800] + ham_pairs[:800]
# 测试集：200 钓鱼 + 200 正常
test_data = phish_pairs[800:1000] + ham_pairs[800:1000]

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
print(f"🔥 训练集: {TRAIN_CSV} (1600条，正负1:1)")
print(f"🔍 测试集: {TEST_CSV} (400条，正负1:1)")