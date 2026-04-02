import os
import sys
import csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# 设置GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

print("PyTorch版本:", torch.__version__)
print("可用GPU设备:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("当前使用GPU:", torch.cuda.get_device_name(0))
else:
    print("无可用GPU")

# 尝试导入MONAI
try:
    from monai.networks.nets import SwinUNETR
    print("✅ MONAI导入成功")
except ImportError as e:
    print(f"❌ MONAI导入失败: {e}")
    print("请安装: pip install monai")
    sys.exit(1)

print("正在加载数据...")

# ============== 数据路径配置 ==============
train_img_dir = os.path.join(os.getcwd(), "picking_input_512_ly")
val_img_dir = os.path.join(os.getcwd(), "picking_output_512_ly")

# ============== 参数配置 ==============
target_size = (512, 512)  # 目标尺寸（必须是1024，因为SwinUNETR要求输入能被4^5=1024整除）
input_dir = train_img_dir
label_dir = val_img_dir
batch_size = 1
test_size = 0.1
num_epochs = 1000
learning_rate = 1e-4

# ============== 数据预处理函数 ==============
def preprocess_npy(arr, target_size=(512, 512)):
    """
    将数组裁剪或填充到目标尺寸
    """
    height, width = arr.shape
    
    # 计算需要填充的量
    pad_height = max(target_size[0] - height, 0)
    pad_width = max(target_size[1] - width, 0)
    
    # 填充
    padded = np.pad(arr, 
                   ((0, pad_height), (0, pad_width)),
                   mode='constant', constant_values=0)
    
    # 裁剪到目标尺寸
    arr2 = padded[:target_size[0], :target_size[1]]
    return arr2


def normalize_array(arr):
    """
    归一化数组到0-1范围
    """
    min_val = np.nanmin(arr)
    max_val = np.nanmax(arr)
    if max_val - min_val > 1e-8:
        return (arr - min_val) / (max_val - min_val)
    return np.zeros_like(arr)


def add_column_noise(img, relative_noise_range=(0, 0.1)):
    """
    针对浮点数图像优化的逐列噪声添加函数
    """
    if img.size == 0:
        return img
    
    orig_dtype = img.dtype
    working_img = img.astype(np.float64)
    H, W = working_img.shape
    
    # 计算每列的有效值范围
    col_mins = np.nanmin(working_img, axis=0)
    col_maxs = np.nanmax(working_img, axis=0)
    col_ranges = col_maxs - col_mins
    
    # 检测并处理特殊列
    nan_cols = np.isnan(col_ranges)
    const_cols = col_ranges < np.finfo(np.float64).eps
    
    valid_ranges = col_ranges[~nan_cols & ~const_cols]
    global_range = np.nanmax(valid_ranges) if len(valid_ranges) > 0 else 1.0
    
    col_ranges[nan_cols] = 0.0
    col_ranges[const_cols] = global_range if global_range > 0 else 1.0
    
    # 生成每列随机噪声比例
    noise_factors = np.random.uniform(*relative_noise_range, size=W)
    noise_factors[nan_cols] = 0.0
    
    col_noise_magnitudes = col_ranges * noise_factors
    base_noise = np.random.randn(H, W)
    scaled_noise = base_noise * (col_noise_magnitudes / 3.0)
    
    nan_mask = np.isnan(working_img)
    noisy_img = working_img + scaled_noise
    noisy_img[nan_mask] = np.nan
    
    return noisy_img.astype(orig_dtype)


# ============== 数据集类 ==============
class CustomDataset(Dataset):
    def __init__(self, file_list, input_dir, label_dir, target_size=(512, 512)):
        self.file_list = file_list
        self.input_dir = input_dir
        self.label_dir = label_dir
        self.target_size = target_size
        
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, index):
        file = self.file_list[index]
        
        input_path = os.path.join(self.input_dir, file)
        label_path = os.path.join(self.label_dir, file)
        
        # 加载数据
        input_arr = np.load(input_path)
        label_arr = np.load(label_path)
        
        # 添加噪声（仅训练集）
        input_arr = add_column_noise(input_arr)
        
        # 预处理
        processed_input = preprocess_npy(input_arr, self.target_size)
        processed_label = preprocess_npy(label_arr, self.target_size)
        
        # 归一化
        processed_input = normalize_array(processed_input)
        processed_label = normalize_array(processed_label)
        
        # 转换为PyTorch张量 (C, H, W)
        input_tensor = torch.tensor(processed_input, dtype=torch.float32).unsqueeze(0)
        label_tensor = torch.tensor(processed_label, dtype=torch.float32).unsqueeze(0)
        
        return input_tensor, label_tensor


# ============== 混合损失函数 (Dice + BCE + 峰值约束 + 振幅约束) ==============
class HybridLoss(nn.Module):
    def __init__(self, dice_weight=0.5, bce_weight=0.5, peak_penalty_weight=0.1, amplitude_penalty_weight=0.1, smooth=1e-6):
        super(HybridLoss, self).__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.peak_penalty_weight = peak_penalty_weight
        self.amplitude_penalty_weight = amplitude_penalty_weight
        self.smooth = smooth
        self.bce_loss = nn.BCELoss()
    
    def forward(self, y_pred, y_true, inputs):
        # BCE Loss
        bce = self.bce_loss(y_pred, y_true)
        
        # Dice Loss
        intersection = torch.sum(y_true * y_pred)
        union = torch.sum(y_true) + torch.sum(y_pred)
        dice = 1 - (2. * intersection + self.smooth) / (union + self.smooth)
        
        # 峰值约束损失：确保概率最大的点大于前一个点
        # 挤压通道维度，得到 (B, H, W)
        y_pred_squeezed = y_pred.squeeze(1)
        inputs_squeezed = inputs.squeeze(1)
        B, H, W = y_pred_squeezed.shape
        
        # 找到每个列中概率最大的位置
        argmax = torch.argmax(y_pred_squeezed, dim=1)  # (B, W)
        
        # 获取最大概率值
        max_prob = torch.gather(y_pred_squeezed, 1, argmax.unsqueeze(1)).squeeze(1)  # (B, W)
        
        # 获取前一个位置的概率值（处理边界情况）
        prev_indices = (argmax - 1).clamp(min=0)  # (B, W)
        prev_prob = torch.gather(y_pred_squeezed, 1, prev_indices.unsqueeze(1)).squeeze(1)  # (B, W)
        
        # 计算 penalty：当最大概率点不大于前一个点时产生损失
        penalty = torch.maximum(torch.zeros_like(max_prob), prev_prob - max_prob)
        total_penalty = penalty.sum() / (B * W)  # 归一化到每个元素
        
        # 振幅比较约束：概率最大点的振幅必须大于前一个点的振幅
        # 获取最大概率点的振幅值
        max_amplitude = torch.gather(inputs_squeezed, 1, argmax.unsqueeze(1)).squeeze(1)  # (B, W)
        # 获取前一个点的振幅值
        prev_amplitude = torch.gather(inputs_squeezed, 1, prev_indices.unsqueeze(1)).squeeze(1)  # (B, W)
        # 计算振幅约束损失
        amplitude_penalty = torch.maximum(torch.zeros_like(max_amplitude), prev_amplitude - max_amplitude)
        total_amplitude_penalty = amplitude_penalty.sum() / (B * W)
        
        # 上升沿约束：确保概率最大点处于上升沿（前一个点的振幅小于当前点）
        # 这里已经在振幅比较约束中实现了
        
        # 非负约束：确保概率最大点的振幅不为负数
        # 使用ReLU来确保非负
        negative_penalty = torch.maximum(torch.zeros_like(max_amplitude), -max_amplitude)
        total_negative_penalty = negative_penalty.sum() / (B * W)
        
        return (self.dice_weight * dice + 
                self.bce_weight * bce + 
                self.peak_penalty_weight * total_penalty +
                self.amplitude_penalty_weight * (total_amplitude_penalty + total_negative_penalty))


# ============== 指标计算函数 ==============
def calculate_accuracy(y_pred, y_true, threshold=0.5):
    y_pred = (y_pred > threshold).float()
    correct = (y_pred == y_true).float().sum()
    total = y_true.numel()
    return correct / total


def calculate_dice(y_pred, y_true, threshold=0.5, smooth=1e-6):
    y_pred = (y_pred > threshold).float()
    intersection = torch.sum(y_true * y_pred)
    union = torch.sum(y_true) + torch.sum(y_pred)
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice.item()


# ============== 获取文件列表 ==============
print("正在扫描数据目录...")
if not os.path.exists(input_dir):
    print(f"❌ 输入目录不存在: {input_dir}")
    sys.exit(1)
if not os.path.exists(label_dir):
    print(f"❌ 标签目录不存在: {label_dir}")
    sys.exit(1)

file_list = sorted([f for f in os.listdir(input_dir) if f.endswith('.npy')])
print(f"找到 {len(file_list)} 个数据文件")

if len(file_list) == 0:
    print("❌ 没有找到任何.npy文件")
    sys.exit(1)

# 拆分数据集
train_files, val_files = train_test_split(file_list, test_size=test_size, shuffle=True, random_state=42)
print(f"训练集: {len(train_files)} 个文件, 验证集: {len(val_files)} 个文件")

# ============== 创建数据集和数据加载器 ==============
train_dataset = CustomDataset(train_files, input_dir, label_dir, target_size)
val_dataset = CustomDataset(val_files, input_dir, label_dir, target_size)

train_generator = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
val_generator = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

# ============== 创建SwinUNETR模型 ==============
print("正在创建SwinUNETR模型...")

# SwinUNETR 2D 正确参数配置
model = SwinUNETR(
    # img_size=target_size,        # 输入图像尺寸 (必需)
    in_channels=1,               # 输入通道数
    out_channels=1,              # 输出通道数
    feature_size=48,             # 特征维度 (默认48)
    depths=[2, 2, 2, 2],         # 每个stage的层数
    num_heads=[3, 6, 12, 24],    # 每个stage的注意力头数
    spatial_dims=2,              # 2D图像
    drop_rate=0.0,
    attn_drop_rate=0.0,
    dropout_path_rate=0.0,
    use_checkpoint=False,
)

# 检查是否有GPU可用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print(f"✅ 模型已加载到设备: {device}")

# ============== 定义优化器和损失函数 ==============
optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-5)
criterion = HybridLoss(dice_weight=0.5, bce_weight=0.5)

# 学习率调度器 - 余弦退火
total_steps = len(train_generator) * num_epochs
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6, verbose=True)

# ============== 检查点路径 ==============
checkpoint_path = "picking_best_model_swin_unet_512.pth"

# ============== 断点续训初始化 ==============
initial_epoch = 0
best_val_loss = float('inf')

if os.path.exists(checkpoint_path):
    print(f"✅ 检测到检查点文件，从 {checkpoint_path} 加载模型...")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        initial_epoch = checkpoint.get('epoch', 0) + 1
        best_val_loss = checkpoint.get('val_loss', float('inf'))
        print(f"⏩ 从第 {initial_epoch} 轮开始继续训练，最佳验证损失: {best_val_loss:.4f}")
    except Exception as e:
        print(f"⚠️ 加载检查点失败: {e}，从头开始训练")
        initial_epoch = 0

# ============== 准备CSV日志 ==============
log_file = 'training_log.csv'
if initial_epoch == 0 or not os.path.exists(log_file):
    with open(log_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'train_accuracy', 'train_dice', 
                        'val_loss', 'val_accuracy', 'val_dice', 'learning_rate'])

# ============== 训练循环 ==============
print("\n" + "="*60)
print("开始训练...")
print("="*60 + "\n")

current_epoch = initial_epoch


for epoch in range(initial_epoch, num_epochs):
        current_epoch = epoch
        
        # ========== 训练阶段 ==========
        model.train()
        train_loss = 0.0
        train_accuracy = 0.0
        train_dice = 0.0
        
        train_pbar = tqdm(train_generator, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", leave=False)
        for batch_idx, (inputs, targets) in enumerate(train_pbar):
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # 清零梯度
            optimizer.zero_grad()
            
            # 前向传播
            outputs = model(inputs)
            # 应用sigmoid激活函数
            outputs = torch.sigmoid(outputs)
            
            # 计算损失
            loss = criterion(outputs, targets, inputs)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # 更新参数
            optimizer.step()
            # 更新学习率（余弦退火）
            scheduler.step()
            
            # 计算指标
            train_loss += loss.item()
            train_accuracy += calculate_accuracy(outputs, targets).item()
            train_dice += calculate_dice(outputs, targets)
            
            train_pbar.set_postfix({'loss': loss.item(), 'acc': calculate_accuracy(outputs, targets).item(), 'dice': calculate_dice(outputs, targets)})
        
        # 计算平均训练指标
        train_loss /= len(train_generator)
        train_accuracy /= len(train_generator)
        train_dice /= len(train_generator)
        
        # ========== 验证阶段 ==========
        model.eval()
        val_loss = 0.0
        val_accuracy = 0.0
        val_dice = 0.0
        
        val_pbar = tqdm(val_generator, desc=f"Epoch {epoch+1}/{num_epochs} [Val]", leave=False)
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(val_pbar):
                inputs = inputs.to(device)
                targets = targets.to(device)
                
                # 前向传播
                outputs = model(inputs)
                outputs = torch.sigmoid(outputs)
                
                # 计算损失
                loss = criterion(outputs, targets, inputs)
                
                # 计算指标
                val_loss += loss.item()
                val_accuracy += calculate_accuracy(outputs, targets).item()
                val_dice += calculate_dice(outputs, targets)
        
        # 计算平均验证指标
        val_loss /= len(val_generator)
        val_accuracy /= len(val_generator)
        val_dice /= len(val_generator)
        
        # 更新学习率
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # ========== 打印训练信息 ==========
        print(f"Epoch [{epoch+1:4d}/{num_epochs}], "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.4f}, Train Dice: {train_dice:.4f} | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}, Val Dice: {val_dice:.4f} | "
              f"LR: {current_lr:.2e}")
        
        # ========== 保存训练日志 ==========
        with open(log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch+1, train_loss, train_accuracy, train_dice, 
                           val_loss, val_accuracy, val_dice, current_lr])
        
        # ========== 保存最佳模型 ==========
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'best_dice': val_dice
            }, checkpoint_path)
            print(f"✅ 保存最佳模型至 {checkpoint_path} (Val Loss: {val_loss:.4f})")
        
        # ========== 每50轮保存一次检查点 ==========
        if (epoch + 1) % 50 == 0:
            checkpoint_backup = f"picking_checkpoint_epoch_{epoch+1}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss
            }, checkpoint_backup)
            print(f"💾 保存检查点至 {checkpoint_backup}")
        
        # ========== 早停逻辑（可选） ==========
        # 如果连续30轮验证损失没有改善，可以提前停止
        # 这里简单实现，可根据需要调整
        



print("\n" + "="*60)
print("训练完成!")
print("="*60)