from app.models.inference_pipeline import InferencePipeline

def main():
    print("🚀 正在加载多模态钓鱼邮件检测系统 (BERT + ResNet)...")
    # 初始化你的推理管线，它会自动加载你刚才跑出来的 96 分的 .pt 权重
    pipeline = InferencePipeline()
    print("✅ 系统加载完毕！\n")

    # --- 测试案例 1：纯正的钓鱼邮件 ---
    phish_text = "URGENT: Your bank account will be suspended in 24 hours. Click the secure link to verify your identity."
    # 随便从你刚才生成的假图片里挑一张带有 WARNING 的钓鱼图片路径
    phish_image = "dataset/work/images/multimodal_test_200_balanced_main_0.jpg"

    print("🔍 正在检测案例 1...")
    result1 = pipeline.predict(text=phish_text, image_path=phish_image)
    print(f"📄 文本内容: {phish_text}")
    print(f"🖼️ 图片路径: {phish_image}")
    print(f"🚨 检测结果: 【{result1['label'].upper()}】 (风险得分: {result1['risk_score']})")
    print(f"📊 详细概率 -> 文本: {result1['text_prob']}, 图像: {result1['image_prob']}, 融合: {result1['fusion_prob']}\n")

    # --- 测试案例 2：正常的公司邮件 ---
    ham_text = "Hi team, please find the attached summary report for Q3. Let's discuss this at 2 PM."
    # 随便挑一张安全的图片
    ham_image = "dataset/work/images/multimodal_test_200_balanced_main_1.jpg"

    print("🔍 正在检测案例 2...")
    result2 = pipeline.predict(text=ham_text, image_path=ham_image)
    print(f"📄 文本内容: {ham_text}")
    print(f"🖼️ 图片路径: {ham_image}")
    print(f"✅ 检测结果: 【{result2['label'].upper()}】 (风险得分: {result2['risk_score']})")

if __name__ == "__main__":
    main()