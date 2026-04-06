#!/usr/bin/env python3
import os
import argparse
import random
import numpy as np
import zarr
import matplotlib.pyplot as plt
from PIL import Image

def main():
    parser = argparse.ArgumentParser(description='从TACO Zarr文件中提取单帧图像')
    parser.add_argument('--zarr', type=str, required=True, help='TACO zarr存储路径')
    parser.add_argument('--index', type=int, default=-1, help='要提取的帧索引 (默认随机选择)')
    parser.add_argument('--output', type=str, default='', help='输出图像路径 (默认为extracted_frame_<index>.png)')
    parser.add_argument('--show_info', action='store_true', help='显示zarr数据集信息')
    args = parser.parse_args()

    # 加载zarr数据
    try:
        store = zarr.DirectoryStore(args.zarr)
        root = zarr.group(store=store, overwrite=False)
        data = root['data']
        img_arr = data['image']
    except Exception as e:
        print(f"错误：无法加载zarr文件 {args.zarr}: {e}")
        return

    # 显示数据集信息
    if args.show_info:
        print(f"数据集信息:")
        print(f"  图像数组形状: {img_arr.shape}")
        print(f"  图像数据类型: {img_arr.dtype}")
        if len(img_arr.shape) >= 3:
            print(f"  图像尺寸: {img_arr.shape[1]}x{img_arr.shape[2]}")
        print(f"  总帧数: {img_arr.shape[0]}")
        
        # 检查是否有其他数据
        if 'instruction' in data:
            print(f"  指令数组形状: {data['instruction'].shape}")
        if 'state' in data:
            print(f"  状态数据可用")
        if 'meta' in root:
            meta = root['meta']
            print(f"  元数据键: {list(meta.keys())}")

    # 检查数据集是否为空
    total_frames = img_arr.shape[0]
    if total_frames == 0:
        print('错误：数据集为空')
        return

    # 选择帧索引
    if args.index >= 0:
        if args.index >= total_frames:
            print(f'错误：索引 {args.index} 超出范围 (总帧数: {total_frames})')
            return
        idx = args.index
    else:
        idx = random.randrange(total_frames)
    
    print(f"提取第 {idx} 帧 (共 {total_frames} 帧)")

    # 提取图像
    try:
        img = img_arr[idx]
        print(f"提取的图像形状: {img.shape}, 数据类型: {img.dtype}")
        
        # 处理图像数据类型
        if img.dtype == np.uint8:
            # 已经是0-255范围
            img_to_save = img
        elif img.dtype == np.float32 or img.dtype == np.float64:
            # 假设是0-1范围，转换为0-255
            if img.max() <= 1.0:
                img_to_save = (img * 255).astype(np.uint8)
            else:
                # 已经是0-255范围但是浮点类型
                img_to_save = img.astype(np.uint8)
        else:
            # 其他类型，尝试归一化到0-255
            img_min, img_max = img.min(), img.max()
            if img_max > img_min:
                img_normalized = (img - img_min) / (img_max - img_min)
                img_to_save = (img_normalized * 255).astype(np.uint8)
            else:
                img_to_save = np.zeros_like(img, dtype=np.uint8)
        
    except Exception as e:
        print(f"错误：无法提取第 {idx} 帧: {e}")
        return

    # 设置输出路径
    if args.output:
        output_path = args.output
    else:
        output_path = f'extracted_frame_{idx}.png'
    
    # 保存图像
    try:
        if len(img_to_save.shape) == 3:
            # RGB图像
            if img_to_save.shape[2] == 3:
                pil_img = Image.fromarray(img_to_save, 'RGB')
            elif img_to_save.shape[2] == 4:
                pil_img = Image.fromarray(img_to_save, 'RGBA')
            else:
                print(f"警告：不支持的通道数 {img_to_save.shape[2]}，尝试保存为RGB")
                pil_img = Image.fromarray(img_to_save[:,:,:3], 'RGB')
        elif len(img_to_save.shape) == 2:
            # 灰度图像
            pil_img = Image.fromarray(img_to_save, 'L')
        else:
            print(f"错误：不支持的图像形状 {img_to_save.shape}")
            return
            
        pil_img.save(output_path)
        print(f"图像已保存到: {output_path}")
        
        # 显示图像信息
        print(f"保存的图像信息:")
        print(f"  尺寸: {pil_img.size}")
        print(f"  模式: {pil_img.mode}")
        print(f"  文件大小: {os.path.getsize(output_path)} 字节")
        
    except Exception as e:
        print(f"错误：无法保存图像到 {output_path}: {e}")
        return

if __name__ == '__main__':
    main() 