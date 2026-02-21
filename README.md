# Dogs vs Cats (PyTorch 2.2 + CUDA 12.1)

基于 PyTorch 的猫狗图像二分类实战项目。本项目修复了原版中陈旧的 Python 2 语法与弃用的 PyTorch 接口，全面适配 Python 3.10。

## 🛠️ 环境配置

本项目提供完整的 Conda 环境配置，一键安装包含 CUDA 12.1 的深度学习环境：

```bash
conda env create -f environment.yml
conda activate dogsvscats-py310
```

## 🚀 极速训练指南

**1. 准备数据**

**1. 准备数据**
本项目使用 Kaggle 经典的 "Dogs vs. Cats" 数据集。由于数据量较大，未包含在代码仓库中。

* **下载地址**：请前往  [Kaggle - Dogs vs. Cats](https://www.kaggle.com/c/dogs-vs-cats/data) 下载。
* **数据目录结构**：下载并解压后，请在项目根目录下手动创建 `data/` 文件夹，并严格按照以下结构摆放图片：

```text
dogs-vs-cats-pytorch/
│
├── data/
│   └── catvsdog/
│       ├── train/   # 存放 25000 张带标签的训练集图片 (如 cat.1.jpg, dog.1.jpg...)
│       └── test/    # 存放 12500 张无标签的测试集图片 (如 1.jpg, 2.jpg...)
│
├── checkpoints/     # 训练好的模型会自动保存到这里
├── models/
├── main.py
...                  # 注：请确保不要修改原有的命名规则，代码依赖于 cat.x.jpg 和 dog.x.jpg 提取标签
```

**2. 启动可视化画板**

```bash
python -m visdom.server
# 浏览器访问 http://localhost:8097 查看实时 Loss 曲线
```

**3. 开始训练 (GPU 加速)**
```bash
python main.py train --batch-size=64 --num-workers=4 --use-gpu=True --max-epoch=10
```
*注：训练产生的模型将自动保存在 `checkpoints/` 目录下。*

**4. 模型测试**
```bash
python main.py test --load-model-path='checkpoints/你的模型名.pth' --use-gpu=True --batch-size=32
```
*注：测试完成后，会在根目录生成 `submission.csv`。*
