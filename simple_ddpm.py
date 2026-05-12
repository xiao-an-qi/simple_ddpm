import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import os


class DDPMConfig:
    """DDPM配置类，包含所有超参数"""

    def __init__(self):
        # 数据集相关
        self.dataset = 'MNIST'  # 使用MNIST数据集
        self.image_size = 28  # 图像尺寸
        self.channels = 1  # 通道数

        # 扩散过程参数
        self.timesteps = 1000   # 扩散步数
        self.beta_start = 1e-4  # beta起始值
        self.beta_end = 0.02    # beta结束值
        self.sched_mode = 'linear'  # 调度模式

        # 训练参数
        self.batch_size = 128
        self.learning_rate = 1e-3
        self.num_epochs = 50
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # 采样参数
        self.num_samples = 16
        self.save_dir = './results'

        # U-Net参数
        self.feature_dim = 64
        self.time_emb_dim = 256


class DiffusionProcess:
    """扩散过程类，包含前向和反向扩散过程"""

    def __init__(self, config):
        """
        初始化扩散过程

        Args:
            config (DDPMConfig): 配置对象
        """
        self.config = config
        self.device = config.device

        # 1. 生成beta调度
        self.betas = self._generate_beta_schedule()

        # 2. 计算alpha和累积乘积
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        # 3. 计算alpha_bar_prev, sqrt_recip_alphas等辅助变量 todo ?
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        # 4. 计算各种系数
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        # 5. 后验方差计算 todo ?
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)

        # 将所有参数移动到设备
        self._move_to_device()

    def _generate_beta_schedule(self):
        """
        生成beta调度

        Returns:
            torch.Tensor: beta值序列 [timesteps]
        """
        if self.config.sched_mode == 'linear':
            return torch.linspace(self.config.beta_start, self.config.beta_end, self.config.timesteps)
        elif self.config.sched_mode == 'quadratic':
            return torch.linspace(self.config.beta_start ** 0.5, self.config.beta_end ** 0.5,
                                  self.config.timesteps) ** 2
        elif self.config.sched_mode == 'cosine':
            steps = self.config.timesteps + 1
            x = torch.linspace(0, steps, steps)
            alphas_cumprod = torch.cos(((x / steps) + 0.008) / 1.008 * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return torch.clip(betas, 0.0001, 0.9999)
        else:
            raise ValueError(f'Unsupported schedule mode: {self.config.sched_mode}')

    def _move_to_device(self):
        """将所有参数移动到指定设备"""
        self.betas = self.betas.to(self.device)
        self.alphas = self.alphas.to(self.device)
        self.alphas_cumprod = self.alphas_cumprod.to(self.device)
        self.alphas_cumprod_prev = self.alphas_cumprod_prev.to(self.device)
        self.sqrt_alphas_cumprod = self.sqrt_alphas_cumprod.to(self.device)
        self.sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod.to(self.device)
        self.sqrt_recip_alphas = self.sqrt_recip_alphas.to(self.device)
        self.posterior_variance = self.posterior_variance.to(self.device)

    def q_sample(self, x_start, t, noise=None):
        """
        前向扩散过程：q(x_t | x_0)

        Args:
            x_start (torch.Tensor): 原始图像 [batch_size, channels, height, width]
            t (torch.Tensor): 时间步 [batch_size]
            noise (torch.Tensor, optional): 噪声，默认None

        Returns:
            torch.Tensor: 加噪后的图像 x_t
        """
        if noise is None:
            noise = torch.randn_like(x_start).to(self.device)

        # 获取对应时间步的系数
        sqrt_alphas_cumprod_t = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        # 计算x_t
        x_t = sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
        return x_t, noise

    def p_sample(self, model, x_t, t, t_index):
        """
        反向扩散过程单步采样：p(x_{t-1} | x_t)

        Args:
            model (nn.Module): 预测模型
            x_t (torch.Tensor): 当前时间步的噪声图像
            t (torch.Tensor): 当前时间步
            t_index (int): 时间步索引

        Returns:
            torch.Tensor: 采样得到的x_{t-1}
        """
        # 预测噪声
        model_output = model(x_t, t)

        # 计算均值
        betas_t = self._extract(self.betas, t, x_t.shape)
        sqrt_one_minus_alphas_cumprod_t = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_t.shape)
        sqrt_recip_alphas_t = self._extract(self.sqrt_recip_alphas, t, x_t.shape)

        # 均值 = (1/sqrt(alpha_t)) * (x_t - (beta_t / sqrt(1 - alpha_cumprod_t)) * predicted_noise)
        model_mean = sqrt_recip_alphas_t * (
                x_t - betas_t * model_output / sqrt_one_minus_alphas_cumprod_t
        )

        # 如果是最后一步，方差为0， todo 注意
        if t_index == 0:
            return model_mean
        else:
            # 计算方差
            posterior_variance_t = self._extract(self.posterior_variance, t, x_t.shape)
            noise = torch.randn_like(x_t)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    def p_sample_loop(self, model, shape):
        """
        完整的反向扩散采样过程

        Args:
            model (nn.Module): 训练好的模型
            shape (tuple): 生成图像的形状 (batch_size, channels, height, width)

        Returns:
            torch.Tensor: 生成的图像
        """
        batch_size = shape[0]
        device = next(model.parameters()).device

        # 从纯噪声开始
        x_t = torch.randn(shape, device=device)

        # 逐步去噪
        for i in tqdm(reversed(range(self.config.timesteps)), desc='Sampling', total=self.config.timesteps):
            t = torch.full((batch_size,), i, device=device, dtype=torch.long)
            x_t = self.p_sample(model, x_t, t, i)

        return x_t

    def _extract(self, a, t, x_shape):
        """
        从系数数组中提取对应时间步的值

        Args:
            a (torch.Tensor): 系数数组 [timesteps]
            t (torch.Tensor): 时间步 [batch_size]
            x_shape (tuple): 目标张量形状

        Returns:
            torch.Tensor: 提取后的值，形状与x_shape匹配
        """
        batch_size = t.shape[0]
        out = a.gather(-1, t)
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(self.device)


class SinusoidalPositionEmbeddings(nn.Module):
    """正弦位置编码，用于时间步编码"""

    def __init__(self, dim):
        """
        初始化位置编码

        Args:
            dim (int): 编码维度
        """
        super().__init__()
        self.dim = dim

    def forward(self, time):
        """
        前向传播

        Args:
            time (torch.Tensor): 时间步 [batch_size]

        Returns:
            torch.Tensor: 位置编码 [batch_size, dim]
        """
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class Block(nn.Module):
    """基础卷积块，包含GroupNorm和SiLU激活"""

    def __init__(self, in_channels, out_channels, groups=8):
        """
        初始化卷积块

        Args:
            in_channels (int): 输入通道数
            out_channels (int): 输出通道数
            groups (int): GroupNorm分组数
        """
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.activation = nn.SiLU()

    def forward(self, x):
        """
        前向传播

        Args:
            x (torch.Tensor): 输入张量

        Returns:
            torch.Tensor: 输出张量
        """
        x = self.conv(x)
        x = self.norm(x)
        x = self.activation(x)
        return x


class ResidualBlock(nn.Module):
    """残差块，包含时间嵌入"""

    def __init__(self, in_channels, out_channels, time_emb_dim=None, groups=8):
        """
        初始化残差块

        Args:
            in_channels (int): 输入通道数
            out_channels (int): 输出通道数
            time_emb_dim (int, optional): 时间嵌入维度
            groups (int): GroupNorm分组数
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.block1 = Block(in_channels, out_channels, groups=groups)
        self.block2 = Block(out_channels, out_channels, groups=groups)

        # 时间嵌入投影
        if time_emb_dim is not None:
            self.time_proj = nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, out_channels * 2)
            )
        else:
            self.time_proj = None

        # 残差连接
        if in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual_conv = nn.Identity()

    def forward(self, x, time_emb=None):
        """
        前向传播

        Args:
            x (torch.Tensor): 输入张量
            time_emb (torch.Tensor, optional): 时间嵌入

        Returns:
            torch.Tensor: 输出张量
        """
        h = self.block1(x)

        # 如果有时间嵌入，进行条件调整
        if time_emb is not None and self.time_proj is not None:
            time_emb = self.time_proj(time_emb)
            time_emb = time_emb[:, :, None, None]  # [batch, channels*2, 1, 1]
            scale, shift = time_emb.chunk(2, dim=1)
            h = h * (scale + 1) + shift

        h = self.block2(h)
        return h + self.residual_conv(x)


class AttentionBlock(nn.Module):
    """自注意力块"""

    def __init__(self, channels, num_heads=4, head_dim=32):
        """
        初始化注意力块

        Args:
            channels (int): 通道数
            num_heads (int): 注意力头数
            head_dim (int): 每个头的维度
        """
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv1d(channels, 3 * num_heads * head_dim, kernel_size=1)
        self.proj = nn.Conv1d(num_heads * head_dim, channels, kernel_size=1)

    def forward(self, x):
        """
        前向传播

        Args:
            x (torch.Tensor): 输入张量 [batch, channels, height, width]

        Returns:
            torch.Tensor: 输出张量
        """
        batch_size, channels, height, width = x.shape
        h = self.norm(x)
        h = h.reshape(batch_size, channels, height * width)

        qkv = self.qkv(h)
        qkv = qkv.reshape(batch_size, 3, self.num_heads, self.head_dim, height * width)
        q, k, v = qkv.unbind(1)

        q = q * self.scale
        attn = torch.einsum('bhid,bhjd->bhij', q, k)
        attn = attn.softmax(dim=-1)

        out = torch.einsum('bhij,bhjd->bhid', attn, v)
        out = out.reshape(batch_size, self.num_heads * self.head_dim, height * width)
        out = self.proj(out)
        out = out.reshape(batch_size, channels, height, width)

        return out + x


class UNet(nn.Module):
    """完整的U-Net模型，用于预测噪声"""

    def __init__(self, config):
        """
        初始化U-Net

        Args:
            config (DDPMConfig): 配置对象
        """
        super().__init__()
        self.config = config

        # 时间嵌入模块
        self.time_dim = config.time_emb_dim
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(self.time_dim),
            nn.Linear(self.time_dim, self.time_dim),
            nn.SiLU(),
            nn.Linear(self.time_dim, self.time_dim)
        )

        # 输入层
        self.input_conv = nn.Conv2d(config.channels, config.feature_dim, kernel_size=3, padding=1)

        # 下采样路径
        self.down_blocks = nn.ModuleList([
            ResidualBlock(config.feature_dim, config.feature_dim * 2, self.time_dim),
            ResidualBlock(config.feature_dim * 2, config.feature_dim * 2, self.time_dim),
            nn.Conv2d(config.feature_dim * 2, config.feature_dim * 4, kernel_size=3, stride=2, padding=1),

            ResidualBlock(config.feature_dim * 4, config.feature_dim * 4, self.time_dim),
            ResidualBlock(config.feature_dim * 4, config.feature_dim * 4, self.time_dim),
            nn.Conv2d(config.feature_dim * 4, config.feature_dim * 8, kernel_size=3, stride=2, padding=1),

            ResidualBlock(config.feature_dim * 8, config.feature_dim * 8, self.time_dim),
            ResidualBlock(config.feature_dim * 8, config.feature_dim * 8, self.time_dim),
        ])

        # 中间层
        self.mid_block1 = ResidualBlock(config.feature_dim * 8, config.feature_dim * 8, self.time_dim)
        self.mid_attn = AttentionBlock(config.feature_dim * 8)
        self.mid_block2 = ResidualBlock(config.feature_dim * 8, config.feature_dim * 8, self.time_dim)

        # 上采样路径
        self.up_blocks = nn.ModuleList([
            ResidualBlock(config.feature_dim * 8 * 2, config.feature_dim * 8, self.time_dim),
            ResidualBlock(config.feature_dim * 8 * 2, config.feature_dim * 8, self.time_dim),
            ResidualBlock(config.feature_dim * 8 * 2, config.feature_dim * 8, self.time_dim),
            nn.ConvTranspose2d(config.feature_dim * 8, config.feature_dim * 4, kernel_size=4, stride=2, padding=1),

            ResidualBlock(config.feature_dim * 4 * 2, config.feature_dim * 4, self.time_dim),
            ResidualBlock(config.feature_dim * 4 * 2, config.feature_dim * 4, self.time_dim),
            ResidualBlock(config.feature_dim * 4 * 2, config.feature_dim * 4, self.time_dim),
            nn.ConvTranspose2d(config.feature_dim * 4, config.feature_dim * 2, kernel_size=4, stride=2, padding=1),

            ResidualBlock(config.feature_dim * 2 * 2, config.feature_dim * 2, self.time_dim),
            ResidualBlock(config.feature_dim * 2 * 2, config.feature_dim * 2, self.time_dim),
            ResidualBlock(config.feature_dim * 2, config.feature_dim, self.time_dim),
        ])

        # 输出层
        self.output_conv = nn.Sequential(
            nn.GroupNorm(8, config.feature_dim),
            nn.SiLU(),
            nn.Conv2d(config.feature_dim, config.channels, kernel_size=3, padding=1)
        )

    def forward(self, x, t):
        """
        前向传播

        Args:
            x (torch.Tensor): 带噪声的图像 [batch_size, channels, height, width]
            t (torch.Tensor): 时间步 [batch_size]

        Returns:
            torch.Tensor: 预测的噪声
        """
        # 时间嵌入
        time_emb = self.time_mlp(t)

        # 输入
        x = self.input_conv(x)
        x_skip = [x]

        # 下采样
        for block in self.down_blocks:
            if isinstance(block, ResidualBlock):
                x = block(x, time_emb)
                x_skip.append(x)
            else:  # 下采样卷积
                x = block(x)
                x_skip.append(x)

        # 中间层
        x = self.mid_block1(x, time_emb)
        x = self.mid_attn(x)
        x = self.mid_block2(x, time_emb)

        # 上采样
        for block in self.up_blocks:
            if isinstance(block, ResidualBlock):
                if x.shape[1] != block.in_channels:
                    skip = x_skip.pop()
                    x = torch.cat([x, skip], dim=1)
                x = block(x, time_emb)
            else:  # 上采样转置卷积
                x = block(x)

        # 输出
        return self.output_conv(x)


class DDPMTrainer:
    """DDPM训练器，包含训练和采样功能"""

    def __init__(self, config):
        """
        初始化训练器

        Args:
            config (DDPMConfig): 配置对象
        """
        self.config = config
        self.device = config.device

        # 创建扩散过程
        self.diffusion = DiffusionProcess(config)

        # 创建模型
        self.model = UNet(config).to(self.device)

        # 优化器
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.learning_rate)

        # 创建保存目录
        os.makedirs(config.save_dir, exist_ok=True)

    def load_data(self):
        """加载MNIST数据集"""
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))  # 归一化到[-1, 1]
        ])

        dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True
        )

        return dataloader

    def train_step(self, x_0):
        """
        单步训练

        Args:
            x_0 (torch.Tensor): 原始图像

        Returns:
            float: 损失值
        """
        self.optimizer.zero_grad()

        # 随机选择时间步
        t = torch.randint(0, self.config.timesteps, (x_0.shape[0],), device=self.device).long()

        # 前向扩散, x_t是加噪后的图像, noise是加的噪声
        x_t, noise = self.diffusion.q_sample(x_0, t)

        # 预测噪声
        predicted_noise = self.model(x_t, t)

        # 计算损失 (MSE)
        loss = F.mse_loss(predicted_noise, noise)

        # 反向传播
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def train(self):
        """训练模型"""
        dataloader = self.load_data()

        for epoch in range(self.config.num_epochs):
            self.model.train()
            epoch_loss = 0

            for batch_idx, (x_0, _) in enumerate(tqdm(dataloader, desc=f'Epoch {epoch + 1}/{self.config.num_epochs}')):
                x_0 = x_0.to(self.device)
                loss = self.train_step(x_0)
                epoch_loss += loss

            avg_loss = epoch_loss / len(dataloader)
            print(f'Epoch {epoch + 1}/{self.config.num_epochs}, Loss: {avg_loss:.6f}')

            # 每5个epoch保存一次模型和生成样本
            if (epoch + 1) % 5 == 0:
                self.save_model(epoch + 1)
                self.generate_samples(epoch + 1)

    def generate_samples(self, epoch=None):
        """生成样本并保存"""
        self.model.eval()

        with torch.no_grad():
            shape = (self.config.num_samples, self.config.channels, self.config.image_size, self.config.image_size)
            samples = self.diffusion.p_sample_loop(self.model, shape)

            # 重新缩放图像到[0, 1]
            samples = (samples + 1) / 2
            samples = torch.clamp(samples, 0, 1)

            # 创建网格
            grid_size = int(math.sqrt(self.config.num_samples))
            fig, axes = plt.subplots(grid_size, grid_size, figsize=(10, 10))

            for i, ax in enumerate(axes.flat):
                if i < self.config.num_samples:
                    img = samples[i].cpu().numpy().squeeze()
                    ax.imshow(img, cmap='gray')
                    ax.axis('off')

            plt.tight_layout()

            # 保存图像
            if epoch is not None:
                save_path = os.path.join(self.config.save_dir, f'samples_epoch_{epoch}.png')
            else:
                save_path = os.path.join(self.config.save_dir, 'samples_final.png')

            plt.savefig(save_path)
            plt.close()
            print(f'Samples saved to {save_path}')

    def save_model(self, epoch):
        """保存模型"""
        model_path = os.path.join(self.config.save_dir, f'model_epoch_{epoch}.pth')
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, model_path)
        print(f'Model saved to {model_path}')

    def load_model(self, model_path):
        """加载模型"""
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f'Model loaded from {model_path}')


def main():
    """主函数"""
    # 1. 配置
    config = DDPMConfig()

    # 2. 创建训练器
    trainer = DDPMTrainer(config)

    # 3. 训练
    print("Starting training...")
    trainer.train()

    # 4. 生成最终样本
    print("Generating final samples...")
    trainer.generate_samples()

    print("Training completed!")


if __name__ == "__main__":
    main()
