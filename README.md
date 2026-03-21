# 多模态钓鱼邮件检测系统（完整项目版）

本项目实现一套可落地的多模态钓鱼邮件检测系统，采用：

- 文本特征提取：BERT
- 图像特征提取：ResNet50
- 融合方式：门控式特征融合（特征级融合为核心）
- 决策级补充：XGBoost 元分类器
- 服务层：FastAPI

## 一、项目结构

```text
phishing_multimodal_full_project/
├── app/
│   ├── config.py
│   ├── main.py
│   ├── train_multimodal.py
│   ├── evaluate_multimodal.py
│   ├── train_meta.py
│   ├── predict_multimodal.py
│   ├── data/
│   │   ├── multimodal_dataset.py
│   │   └── email_parser.py
│   ├── models/
│   │   ├── text_encoder.py
│   │   ├── image_encoder.py
│   │   ├── gated_fusion.py
│   │   ├── multimodal_model.py
│   │   └── inference_pipeline.py
│   ├── routers/
│   │   ├── api.py
│   │   └── web.py
│   ├── services/
│   │   └── email_service.py
│   ├── utils/
│   │   ├── io_utils.py
│   │   ├── metrics.py
│   │   ├── seed.py
│   │   └── text_image.py
│   ├── templates/
│   │   └── index.html
│   └── static/
│       └── style.css
├── artifacts/
├── dataset/
│   └── work/manifests/
├── scripts/
└── requirements.txt
```

## 二、数据集要求

你自己放入以下两个文件即可：

- `dataset/work/manifests/multimodal_train_4000.csv`
- `dataset/work/manifests/multimodal_test_1000.csv`

推荐字段如下：

```csv
id,source,label,subject,message,text_combined,has_image,image_path,vision_type
sample_0001,phishing_kaggle,1,Verify your account,...,Verify your account ...,1,dataset/work/phish_images/phish_0001.png,fake_login
sample_0002,enron_ham,0,Meeting today,...,Meeting today ...,1,dataset/work/ham_images/ham_0001.png,legit_notice
```

至少需要以下列：

- `label`
- `text_combined`
- `image_path`

其余列可选，但建议保留。

## 三、训练顺序

### 1）训练多模态主模型

```bash
python -m app.train_multimodal
```

输出：

- `artifacts/multimodal_model.pt`
- `artifacts/train_features.csv`
- `artifacts/test_features.csv`

### 2）训练 XGBoost 元分类器

```bash
python -m app.train_meta
```

输出：

- `artifacts/meta_xgboost.joblib`

### 3）评估

```bash
python -m app.evaluate_multimodal
```

## 四、启动 FastAPI

```bash
uvicorn app.main:app --reload
```

访问：

- 首页：`http://127.0.0.1:8000`
- 接口文档：`http://127.0.0.1:8000/docs`

## 五、推理逻辑

服务推理优先级：

1. 若加载到主模型 + XGBoost，则走完整多模态预测
2. 若只加载到主模型，则输出融合模型结果
3. 若模型文件不存在，则退化为启发式检测，确保系统可运行

## 六、说明

- 项目代码完整可运行，但训练效果取决于你放入的数据集质量。
- 这是“特征级融合为核心、决策级融合作为补充”的实现版本。
- 当前实现不依赖验证集，按 train/test 方式运行。
