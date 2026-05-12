# DDPM 图像生成模型实现

## 项目概述

这是一个基于 PyTorch 实现的极简 DDPM（Denoising Diffusion Probabilistic Models）图像生成模型。该实现完整包含了扩散模型的核心组件：前向扩散过程、反向采样过程、U-Net 噪声预测网络以及训练流程，专为 MNIST 手写数字数据集设计。

## 核心特性

- ✅ **完整的 DDPM 实现**：包含前向扩散（q(xₜ|x₀)）和反向采样（p(xₜ₋₁|xₜ)）过程
- ✅ **先进的 U-Net 架构**：集成残差连接、时间嵌入、自注意力机制
- ✅ **多种 beta 调度模式**：支持线性（linear）、二次（quadratic）和余弦（cosine）调度
- ✅ **模块化设计**：清晰分离配置、扩散过程、模型架构和训练逻辑
- ✅ **完整的训练和采样流程**：自动数据加载、模型训练、定期保存和样本生成

## 文件结构

```
simple_ddpm.py  # 主要实现文件，包含所有核心组件
```

## 核心组件说明

### 1. DDPMConfig 配置类
- 数据集配置：MNIST 数据集、28×28 图像尺寸、单通道
- 扩散参数：1000 步扩散、beta 起始/结束值、调度模式
- 训练参数：批量大小、学习率、训练轮数、设备选择
- 采样参数：生成样本数量、结果保存目录
- U-Net 参数：特征维度、时间嵌入维度

### 2. DiffusionProcess 扩散过程类
- **前向扩散 (q_sample)**：根据时间步 t 将原始图像 x₀ 逐步添加高斯噪声得到 xₜ
- **反向采样 (p_sample)**：使用训练好的模型预测噪声，逐步去噪生成 xₜ₋₁
- **完整采样 (p_sample_loop)**：从纯噪声开始，执行完整的反向扩散过程
- **beta 调度生成**：支持线性、二次和余弦三种调度模式
- **辅助系数计算**：alpha、alpha_cumprod、后验方差等关键参数

### 3. U-Net 模型架构
- **时间嵌入**：正弦位置编码 + 全连接层，为不同时间步提供条件信息
- **基础块 (Block)**：GroupNorm + SiLU 激活函数
- **残差块 (ResidualBlock)**：集成时间嵌入的条件调整
- **注意力块 (AttentionBlock)**：自注意力机制增强特征表达能力
- **完整 U-Net 结构**：下采样路径、中间层（含注意力）、上采样路径

### 4. DDPMTrainer 训练器
- **数据加载**：自动下载和预处理 MNIST 数据集
- **训练循环**：随机时间步选择、噪声预测、MSE 损失计算
- **模型保存**：每 5 个 epoch 保存模型检查点
- **样本生成**：定期生成并保存可视化样本
- **结果保存**：自动生成样本图像到 results 目录

## 使用方法

### 环境要求
- Python 3.7+
- PyTorch 1.7.0+
- CUDA（可选，支持 GPU 加速）
- 其他依赖：numpy, matplotlib, tqdm, torchvision

### 快速开始

```bash
# 安装依赖
pip install torch torchvision numpy matplotlib tqdm

# 运行训练
python simple_ddpm.py
```

### 自定义配置
修改 `simple_ddpm.py` 中的 `DDPMConfig` 类来调整以下参数：
- `dataset`: 更换数据集（如 'CIFAR10'）
- `image_size`: 图像尺寸
- `timesteps`: 扩散步数
- `beta_start/beta_end`: beta 调度范围
- `sched_mode`: 调度模式 ('linear', 'quadratic', 'cosine')
- `batch_size`: 批量大小
- `learning_rate`: 学习率
- `num_epochs`: 训练轮数

## 训练过程

1. **数据准备**：自动下载 MNIST 数据集并进行归一化处理（[-1, 1]）
2. **模型初始化**：构建 U-Net 模型和扩散过程
3. **训练循环**：
   - 随机选择时间步 t
   - 前向扩散：x₀ → xₜ
   - 噪声预测：模型预测添加的噪声
   - MSE 损失：预测噪声与真实噪声的均方误差
4. **周期性评估**：每 5 个 epoch 生成样本并保存模型

## 输出结果

- **模型检查点**：`./results/model_epoch_X.pth`
- **生成样本**：`./results/samples_epoch_X.png`
- **最终样本**：`./results/samples_final.png`

## 技术细节

- **前向扩散**：xₜ = √ᾱₜ·x₀ + √(1-ᾱₜ)·ε，其中 ᾱₜ 是累积 alpha
- **反向采样**：xₜ₋₁ = (1/√αₜ)·[xₜ - βₜ/√(1-ᾱₜ)·ε̂] + √β̃ₜ·z，其中 ε̂ 是模型预测噪声
- **损失函数**：L = ||ε - ε̂||²（均方误差）
- **时间嵌入**：正弦位置编码确保模型理解时间步的相对关系

## 参考文献

- Ho, J., Jain, A., & Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. arXiv:2006.11239.
- Nichol, A. Q., & Dhariwal, P. (2021). Improved Denoising Diffusion Probabilistic Models. arXiv:2102.09672.