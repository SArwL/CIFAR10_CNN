# CIFAR-10 CNN 图像分类

基于 **PyTorch** 的 CIFAR-10 图像分类项目，从零实现了一个小型卷积神经网络（CNN），包含完整的训练、GPU 训练续训和单张图片推理流程。

## 项目简介

CIFAR-10 是经典的 10 类彩色图像数据集（32×32），本项目用一个约 5 万参数的自定义 CNN 完成分类任务，涵盖 10 个类别：

`airplane` `automobile` `bird` `cat` `deer` `dog` `frog` `horse` `ship` `truck`

## 模型结构

核心模型定义在 `src/CNN_TEST/src/model.py` 的 `CNN_Test` 类中，结构如下：

| 层 | 操作 | 输出尺寸 |
|----|------|---------|
| conv1 | Conv2d(3, 32, 5, padding=2) + ReLU | 32×32 |
| maxpool1 | MaxPool2d(2) | 16×16 |
| conv2 | Conv2d(32, 32, 5, padding=2) + ReLU | 16×16 |
| maxpool2 | MaxPool2d(2) | 8×8 |
| conv3 | Conv2d(32, 64, 5, padding=2) + ReLU | 8×8 |
| maxpool3 | MaxPool2d(2) | 4×4 |
| flatten | Flatten() | 1024 |
| linear1 | Linear(1024, 64) + ReLU | 64 |
| linear2 | Linear(64, 10) | 10 |

- 输入：`(batch, 3, 32, 32)`，输出：`(batch, 10)` 的类别 logits
- `src/nn_seq.py` 提供了使用 `nn.Sequential` 实现的等价版本 `Seq_Test`

## 目录结构

```
├── main.py                      # 入口：自定义 Dataset 读取示例
├── CNN_model.pth                # 训练好的模型权重（不入库）
├── src/
│   ├── data_read.py             # 自定义 Dataset 类 Mydata
│   ├── nn_seq.py                # Sequential 版模型
│   ├── test.py                  # 简易训练脚本
│   ├── alter.py                 # 动态修改模型结构示例
│   └── CNN_TEST/
│       ├── src/
│       │   ├── model.py         # CNN_Test 模型定义
│       │   ├── train.py         # CPU 训练脚本（10 轮）
│       │   ├── train_gpu.py     # GPU/CPU 训练脚本（20 轮，可续训）
│       │   ├── test.py          # 单张图片推理脚本
│       │   └── model_loader.py  # 加载已保存的模型
│       ├── model/               # 训练权重 trained_model*.pth（不入库）
│       ├── imgs/                # 推理用示例图片（不入库）
│       └── CIFAR10/             # 数据集（不入库，自动下载）
```

## 环境依赖

- Python ≥ 3.8
- PyTorch ≥ 1.13（CPU / CUDA 均可）
- torchvision
- Pillow

```bash
pip install torch torchvision pillow
```

## 使用方法

### 1. 训练模型（CPU）

```bash
python src/CNN_TEST/src/train.py
```

- 自动下载 CIFAR-10 数据集到 `src/CNN_TEST/CIFAR10/`
- 训练 10 轮，batch_size=64，交叉熵损失 + SGD（lr=0.01）
- 训练完成后保存为 `src/CNN_TEST/model/trained_model.pth`

### 2. 训练模型（GPU，支持续训）

```bash
python src/CNN_TEST/src/train_gpu.py
```

- 自动选择 CUDA（不可用则回退 CPU）
- 训练 20 轮，会加载已有 `trained_model3.pth` 继续训练并覆盖保存

### 3. 单张图片推理

将待识别的图片放到 `src/CNN_TEST/imgs/`（需 32×32，RGB），修改 `src/CNN_TEST/src/test.py` 中的 `img_root` 路径后运行：

```bash
python src/CNN_TEST/src/test.py
```

脚本加载 `src/CNN_TEST/model/trained_model3.pth`，输出预测类别，例如 `cat`。

### 4. 自定义数据集读取（main.py）

`src/data_read.py` 中的 `Mydata` 类是一个通用的文件夹式数据集读取器：每个类别一个子目录，目录名即标签。`main.py` 演示了如何配合 `transforms` 做缩放、转张量和归一化：

```bash
python main.py
```

## 常见问题

- **数据集下载慢/失败**：可在有网环境先下载 `cifar-10-python.tar.gz` 并解压到对应 `CIFAR10/` 目录，torchvision 会自动识别。
- **文件未入库**：数据集（`CIFAR10/`、`data/`、`data1/`）、训练权重（`*.pth`）、TensorBoard 日志（`log/`）与示例图片（`src/CNN_TEST/imgs/`）体积大或属生成产物，已在 `.gitignore` 中忽略，clone 后按需自行准备。

## License

仅供学习使用。
