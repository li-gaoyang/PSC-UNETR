import os
import numpy as np
import pandas as pd
import segyio
import torch
import time
import matplotlib.pyplot as plt
from matplotlib import colors
import cv2
from monai.networks.nets import SwinUNETR
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import minmax_scale
import scipy.signal as signal
from matplotlib.colors import LinearSegmentedColormap
import argparse

print(
    "================地震初至拾取AI脚本，炮号必须在第9个字节，检波器必须在第13个字节======================"
)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
print("PyTorch版本:", torch.__version__)
print("PyTorch GPU可用:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("当前使用GPU:", torch.cuda.get_device_name(0))


def make_dir(folder_path):
    if os.path.exists(folder_path):
        # 从底层向上遍历，确保先删除子文件/子目录
        for root, dirs, files in os.walk(folder_path, topdown=False):
            for file in files:
                os.remove(os.path.join(root, file))  # 删除文件[1,4](@ref)
            for dir in dirs:
                os.rmdir(os.path.join(root, dir))  # 删除空子目录[1,2](@ref)
        os.rmdir(folder_path)  # 删除目标

    time.sleep(3)
    os.makedirs(folder_path)
    result = "已经删除历史文件夹缓存,已创建空文件夹{}。".format(folder_path)
    print(result)


def save_img(image_input_array, image_label_array0, save_img_path):
    # 创建自定义cmap：0→透明，1→红色（半透明）
    colors = [(0, 0, 0, 0), (1, 0, 0, 0.5)]  # (R, G, B, Alpha)
    cmap_mask = LinearSegmentedColormap.from_list("custom_cmap", colors, N=500)
    plt.subplots(figsize=(20, 20))
    plt.imshow(image_input_array, cmap="gray")  # 先绘制背景
    # plt.imshow(image_label_np_thicken, cmap=cmap_mask)  # 上层叠加定制cmap
    plt.imshow(image_label_array0, cmap=cmap_mask)  # 上层叠加定制cmap
    plt.tight_layout(pad=0.1)
    plt.savefig(save_img_path)
    plt.close()


def trace_times(trace_idx_begin, trace_idx_end, sgy_path, samples_per_trace):
    with segyio.open(sgy_path, "r", ignore_geometry=True) as f:
        trace_range = list(range(trace_idx_begin, trace_idx_end))
        trace_times_np = np.empty(
            (samples_per_trace, len(trace_range)), dtype=np.float16
        )  # 每个地震竖线的值和id
        for idx, trace_idx in enumerate(trace_range):
            trace_data = np.array(f.trace[trace_idx].astype(np.float64))
            yz = 10000  # 只筛选值在-0.5到0.5之间的数
            trace_data[trace_data > yz] = yz
            trace_data[trace_data < -1 * yz] = -1 * yz
            scaler = MinMaxScaler(feature_range=(-1, 1))
            trace_data = scaler.fit_transform(trace_data.reshape(-1, 1)).reshape(-1)
            # trace_data = signal.resample_poly(trace_data, up=2, down=1)
            # trace_data = signal.resample_poly(trace_data, up=2, down=1)
            trace_times_np[:, idx] = trace_data
        # print(f.header[9+trace_idx_begin:9+trace_idx_end])
        return trace_times_np


def get_group_indices(n, group_size, batch_size=1):
    """获取每组的起始索引和终止索引
    参数:
        n: 总道数
        group_size: 每组的基础道数（512）
        batch_size: 批次大小，batch_size=1时每组512道，batch_size=2时每组1024道
    """
    actual_group_size = group_size * batch_size
    indices = []
    for i in range(0, n, actual_group_size):
        start_idx = i
        end_idx = min(i + actual_group_size, n)
        indices.append((start_idx, end_idx))
    return indices


def assign_first_nonzero_max_per_column(img):
    # 创建掩码：非零元素为True，零元素为False
    non_zero_mask = img != 0
    # 初始化结果数组（全零）
    result = np.zeros_like(img, dtype=int)
    # 遍历每一列
    for col_idx in range(img.shape[1]):
        col_data = img[:, col_idx]
        col_mask = non_zero_mask[:, col_idx]
        # 若该列全为零，则跳过（保持全0）
        if not np.any(col_mask):
            continue
        # 在该列非零位置中找第一个最大值的行索引
        # 关键：argmax在多个最大值时默认返回第一个索引[5,6](@ref)
        max_row_idx = np.argmax(col_data * col_mask)  # 通过掩码排除0
        # 验证找到的值确实是该列非零最大值（避免全零列误判）
        if col_mask[max_row_idx]:
            result[max_row_idx, col_idx] = 1
    return result


def get_first_nonzero_per_column(binary_img):
    """
    获取二值图像每列第一个1的行号
    参数:
        binary_img: 二维NumPy数组 (仅含0和1)
    返回:
        每列第一个1的行号数组，全0列返回-1
    """
    # 1. 生成掩码：标记所有非零位置
    mask = binary_img.astype(bool)

    # 2. 创建行索引网格，仅1的位置保留行号，其他为最大值
    rows = np.where(
        mask, np.arange(binary_img.shape[0])[:, np.newaxis], binary_img.shape[0]
    )

    # 3. 沿行方向查找最小值（即第一个1的行号）
    first_nonzero = np.min(rows, axis=0)

    # 4. 处理全0列（标记为-1）
    return np.where(first_nonzero < binary_img.shape[0], first_nonzero, -1)


# 初始化网络，和数据预处理

target_size = (512, 512)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SwinUNETR(
    img_size=target_size,
    in_channels=1,
    out_channels=1,
    feature_size=48,
    depths=[2, 2, 2, 2],
    num_heads=[3, 6, 12, 24],
    spatial_dims=2,
    drop_rate=0.0,
    attn_drop_rate=0.0,
    dropout_path_rate=0.0,
    use_checkpoint=False,
)
model.to(device)

checkpoint_path = "picking_best_model_swin_unet_512.pth"
checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"模型已加载 from {checkpoint_path}")


# 如果存在文件夹，则删除重新建立空文件夹
def make_dir(folder_path):
    if os.path.exists(folder_path):
        # 从底层向上遍历，确保先删除子文件/子目录
        for root, dirs, files in os.walk(folder_path, topdown=False):
            for file in files:
                os.remove(os.path.join(root, file))  # 删除文件[1,4](@ref)
            for dir in dirs:
                os.rmdir(os.path.join(root, dir))    # 删除空子目录[1,2](@ref)
        os.rmdir(folder_path)  # 删除目标
    # if os.path.exists(folder_path):
    #     shutil.rmtree(folder_path)
    time.sleep(3)
    os.makedirs(folder_path)
    result = "已经删除历史文件夹缓存,已创建空文件夹{}。".format(folder_path)
    print(result)

def model_pre_process(image_input_array, batch_size=1):
    """
    预处理并批量推理模型
    参数:
        image_input_array: 输入的地震数据，shape 为 (samples, traces)
        batch_size: 批次大小
    返回:
        processed_input_list: 预处理后的输入列表
        processed_output_list: 模型输出列表
    """

    def preprocess_npy(arr):
        height, width = arr.shape
        pad_height = max(target_size[0] - height, 0)
        pad_width = max(target_size[1] - width, 0)
        if arr.max() == 0 or arr.min() == 0:
            padded = np.pad(arr, ((0, pad_height), (0, pad_width)), mode="constant")
            return padded[: target_size[0], : target_size[1]]
        else:
            padded = np.pad(arr, ((0, pad_height), (0, pad_width)), mode="constant")
            return padded[: target_size[0], : target_size[1]]

    def normalize_array(arr):
        min_val = np.nanmin(arr)
        max_val = np.nanmax(arr)
        if max_val - min_val > 1e-8:
            return (arr - min_val) / (max_val - min_val)
        return np.zeros_like(arr)

    num_traces = image_input_array.shape[1]
    traces_per_block = 512
    
    processed_input_list = []
    processed_output_list = []
    
    for batch_idx in range(batch_size):
        start_trace = batch_idx * traces_per_block
        end_trace = min(start_trace + traces_per_block, num_traces)
        
        if start_trace >= num_traces:
            break
        
        block_data = image_input_array[:, start_trace:end_trace]
        
        input_arr = block_data[..., np.newaxis]
        processed_input = preprocess_npy(input_arr.squeeze())
        processed_input = processed_input[..., np.newaxis]
        processed_input = normalize_array(processed_input)
        
        processed_input_list.append(processed_input)
        
        input_tensor = torch.tensor(processed_input, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
        
        with torch.no_grad():
            processed_output = model(input_tensor.reshape([1, 1, 512, 512]))
            processed_output = torch.sigmoid(processed_output)
        
        processed_output_list.append(processed_output.cpu().numpy().squeeze())

    return processed_input_list, processed_output_list


   
def save_img2(image_input_array,image_label_array,save_img_path):
    image_input_array250 = image_input_array
    image_label_array250 = image_label_array[:image_input_array.shape[0]]
    times = np.arange(image_input_array250.shape[0])*-1
# 作为对比，再绘制变面积显示（填充正半轴）
    plt.figure(figsize=(30,16))

    line_x=[]
    line_y=[]
    for i in range(512):
        # print(trace.shape)
        trace_normalized = image_input_array250[:,i]
        # print(trace_normalized.shape)
        # plt.plot(i + trace_normalized.reshape(-1), times, 'k', linewidth=0.5)
        # plt.scatter(i + trace_normalized.reshape(-1), times, 'k')
        # plt.fill_betweenx(times, i, i + trace_normalized, 
        #                          where=trace_normalized > 0, color='k')
        plt.fill_betweenx(times, i, i + trace_normalized, 
                            where=trace_normalized > 0, color='k')
        # 添加散点：当前迹线最大值位置
        trace_picking_idx=image_label_array250[:,i]
        max_index = np.argmax(trace_picking_idx)  # 找到最大值索引
        plt.scatter(
        i + trace_picking_idx[max_index], 
        times[max_index],
        s=20, 
        color='red', 
        zorder=5,
        alpha=0.3 # 新增透明度参数，0.5表示50%透明度
    )
        line_x.append(i + trace_picking_idx[max_index])
        line_y.append(times[max_index])
            # 绘制连线（半透明红色）
    plt.scatter(line_x, line_y, 
                color='red', 
                alpha=0.5,  # 保持相同的透明度
                linewidth=2, 
                zorder=4)  # 比散点低一层

    # plt.gca().invert_yaxis()
    plt.xlabel('Trace Number')
    plt.ylabel('Time (ms)')
    plt.tight_layout(pad=0.1)
    plt.savefig(save_img_path)
    plt.close()    



def predict_full_file_and_save(sgy_path, picking_save_path, save_images=True, batch_size=1):

    # 读取地震体炮点，检波器点的编号

    # filename= './FOR_TOMODEL_LINE500.segy'
    # sgy_path=os.path.join(os.getcwd(),filename)
    print(sgy_path)

    # 定义自定义字段偏移量（字节位置从1开始，转换为索引需减1）
    shot_id_byte_inline = segyio.TraceField(9)  # 对应字节9-12 炮号   SHOTId开始的位置
    rec_id_byte = segyio.TraceField(13)  # 对应字节13-16 道号recid开始的位置
    # cdp_id_byte_crossline = segyio.TraceField(21)   # 对应字节21  corssline开始的位置
    

    rec_id_byte_gx = segyio.TraceField(81)  # 对应字节13-16 道号recid开始的位置
    rec_id_byte_gy = segyio.TraceField(85)  # 对应字节13-16 道号recid开始的位置
    rec_id_byte_gz = segyio.TraceField(41)
    
    shot_id_byte_inline_sx = segyio.TraceField(73)  # 对应字节13-16 道号recid开始的位置
    shot_id_byte_inline_sy = segyio.TraceField(77)  # 对应字节13-16 道号recid开始的位置
    shot_id_byte_inline_sz = segyio.TraceField(45)
    
    with segyio.open(sgy_path, "r", ignore_geometry=True) as f:

        # 批量提取所有道的 shotID 和 recID
        print("开始读取炮点编号..........")
        shot_id_inline = [tr[shot_id_byte_inline] for tr in f.header]
        print("开始读取炮点x坐标..........")
        shot_id_sx =[tr[shot_id_byte_inline_sx] for tr in f.header]
        print("开始读取炮点y坐标..........")
        shot_id_sy =[tr[shot_id_byte_inline_sy] for tr in f.header]
        print("开始读取炮点z坐标..........")
        shot_id_sz =[tr[shot_id_byte_inline_sz] for tr in f.header]
        
        shot_id_inline_np = np.array(shot_id_inline)
        
        
        # 创建DataFrame并重命名列
        Shot_id_T = pd.DataFrame({
            'Shot_id': shot_id_inline,   # 替换实际列名
            'X': shot_id_sx,   # 替换实际列名
            'Y': shot_id_sy,    # 替换实际列,
            'Z': shot_id_sz    # 替换实际列名
        })

        # 去重（删除所有列完全重复的行）
        Shot_id_T_unique = Shot_id_T.drop_duplicates()
        picking_save_path_S=sgy_path+"_S.txt"
        # 保存为TXT文件（空格分隔，不带索引）
        Shot_id_T_unique.to_csv(picking_save_path_S, sep=' ', index=False, header=True)
        
        
        print("开始读取检波器编号..........")
        rec_ids = [tr[rec_id_byte] for tr in f.header]
        print("开始读取检波器x坐标..........")
        rec_id_gx =[tr[rec_id_byte_gx] for tr in f.header]
        print("开始读取检波器y坐标..........")
        rec_id_gy =[tr[rec_id_byte_gy] for tr in f.header]
        print("开始读取检波器z坐标..........")
        rec_id_gz =[tr[rec_id_byte_gz] for tr in f.header]
        rec_ids_np = np.array(rec_ids)
        
        # 创建DataFrame并重命名列
        rec_id_R = pd.DataFrame({
            'Rec_id': rec_ids,   # 替换实际列名
            'X': rec_id_gx,   # 替换实际列名
            'Y': rec_id_gy,    # 替换实际列,
            'Z': rec_id_gz    # 替换实际列名
        })

        # 去重（删除所有列完全重复的行）
        rec_id_R_unique = rec_id_R.drop_duplicates()
        picking_save_path_R=sgy_path+"_R.txt"
        # 保存为TXT文件（空格分隔，不带索引）
        rec_id_R_unique.to_csv(picking_save_path_R, sep=' ', index=False, header=True)
        
        # cdp_ids_crossline = [tr[cdp_id_byte_crossline] for tr in f.header]
        # cdp_ids_crossline_np=np.array(cdp_ids_crossline)

        num_traces = int(f.tracecount)
        samples_per_trace = int(len(f.samples))

        # 打印信息用于调试
        print(f"地震数据信息: 总道数={num_traces}, 每道采样点数={samples_per_trace}")
        print(f"数据类型: {f.dtype}")

    # shot_id_inline_np,rec_ids_np

    # make_dir(os.path.join(os.getcwd(),"picking_output_img_res_LINE500")) #数据集的输出numpy保存路径
    save_txt = picking_save_path  # "picking_output_img_res_LINE500.txt"
    print(f"创建文件: {save_txt}")
    with open(save_txt, "w", encoding="utf-8") as file:
        file.write("shot_id rev_id times(ms) pro\n")  # 添加换行符

    if save_images:
        make_dir(os.path.join(os.getcwd(),"save_img_dir"))

    indices = get_group_indices(num_traces, 512, batch_size)
    for range_idx in indices:
        print(
            "总道数：{}，正在处理第{}道至第{}道,已完成：{:.4f}%".format(
                num_traces, range_idx[0], range_idx[1],range_idx[1] / num_traces * 100
            )
        )

        image_input_array = trace_times(
            range_idx[0], range_idx[1], sgy_path, samples_per_trace
        )
        
        processed_input_list, processed_output_list = model_pre_process(image_input_array, batch_size)
        
        for batch_idx, processed_output in enumerate(processed_output_list):
            block_start_trace = range_idx[0] + batch_idx * 512
            block_end_trace = min(block_start_trace + 512, range_idx[1])
            block_num_traces = block_end_trace - block_start_trace
            
            if block_num_traces <= 0:
                break
            
            mask0 = processed_output[:, :block_num_traces]
            # 闭操作：先膨胀后腐蚀，结构元素3x3
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            mask0_closed = cv2.morphologyEx(mask0, cv2.MORPH_CLOSE, kernel)
            # 圈出区域：使用阈值筛选出概率较高的区域
            # 这里使用0.5作为阈值，可根据实际情况调整
            mask_region = mask0_closed > 0.5
            # 在区域内挑选概率最大的点
            # 创建一个新的掩码，只保留区域内的概率值
            mask0_region = mask0 * mask_region
            # 找到每列区域内的最大值位置
            mask4 = assign_first_nonzero_max_per_column(mask0_region)
            max_row_idx = get_first_nonzero_per_column(mask4)
            mask5_pro = mask4 * mask0
            
            if save_images:
                block_input = image_input_array[:, block_start_trace:block_end_trace]
                save_img_dir = os.path.join(os.getcwd(),"save_img_dir")
                save_img_path = os.path.join(save_img_dir, "第{}道至第{}道".format(block_start_trace, block_end_trace))
                save_img2(block_input, mask5_pro, save_img_path)
            
            with open(save_txt, "a") as file:
                for idx, trace_idx in enumerate(range(block_start_trace, block_end_trace)):
                    if max_row_idx[idx] > 0:
                        file.write(
                            "{} {} {} {}\n".format(
                                shot_id_inline_np[trace_idx],
                                rec_ids_np[trace_idx],
                                max_row_idx[idx] * 8,
                                mask5_pro[:, idx].max(),
                            )
                        )
    # save_img_path=os.path.join(os.path.join(os.getcwd(),"picking_output_img_res_LINE500"),"LINE00_"+str(range_idx[0])+"_"+str(range_idx[1]))
    # save_img(processed_input,mask4,save_img_path)


def process_folder(input_folder, batch_size=1):
    """处理文件夹中的所有sgy文件"""
    if not os.path.exists(input_folder):
        print(f"文件夹不存在: {input_folder}")
        return
    
    sgy_files = [f for f in os.listdir(input_folder) if f.lower().endswith('.sgy') or f.lower().endswith('.segy')]
    
    if not sgy_files:
        print(f"文件夹中没有找到.sgy文件: {input_folder}")
        return
    
    print(f"找到 {len(sgy_files)} 个sgy文件")
    
    for sgy_file in sgy_files:
        sgy_path = os.path.join(input_folder, sgy_file)
        picking_save_path = sgy_path + "_T.txt"
        print(f"\n{'='*50}")
        print(f"开始处理: {sgy_file}")
        print(f"{'='*50}")
        predict_full_file_and_save(sgy_path, picking_save_path, save_images=True, batch_size=batch_size)
        print(f"完成处理: {sgy_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="地震初至拾取AI脚本")
    # parser.add_argument("--input_folder", type=str, required=True,help="输入文件夹路径")
    parser.add_argument("--input_folder", type=str,  default="sgy_dir",help="输入文件夹路径")

    parser.add_argument("--batch_size", type=int, default=4, help="批次大小 (默认: 4)")
    
    args = parser.parse_args()
    
    process_folder(args.input_folder, args.batch_size)
