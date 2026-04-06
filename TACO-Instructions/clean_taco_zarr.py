#!/usr/bin/env python3
"""
Clean TACO Zarr Dataset - Remove Dirty Episodes

This script removes dirty episodes from the TACO zarr dataset based on the 
dirty episodes JSON file, creating a new clean zarr file.
"""

import os
import json
import zarr
import numpy as np
from tqdm import tqdm
import argparse


def load_dirty_episodes(json_path):
    """加载脏episodes的信息"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    dirty_episode_indices = set()
    for episode_info in data['episode_results']:
        if episode_info['is_dirty']:
            dirty_episode_indices.add(episode_info['episode_idx'])
    
    print(f"找到 {len(dirty_episode_indices)} 个脏episodes")
    print(f"总episodes: {data['total_episodes']}")
    print(f"脏episodes比例: {data['dirty_ratio']:.2%}")
    
    return dirty_episode_indices, data


def get_episode_starts(episode_ends):
    """根据episode_ends计算episode_starts"""
    episode_starts = np.zeros(len(episode_ends), dtype=episode_ends.dtype)
    episode_starts[0] = 0
    episode_starts[1:] = episode_ends[:-1]
    return episode_starts


def get_clean_frame_indices(episode_starts, episode_ends, dirty_episode_indices):
    """获取所有干净episodes的帧索引"""
    clean_frame_indices = []
    
    for episode_idx in range(len(episode_starts)):
        if episode_idx not in dirty_episode_indices:
            start = episode_starts[episode_idx]
            end = episode_ends[episode_idx]
            clean_frame_indices.extend(range(start, end))
    
    return np.array(clean_frame_indices, dtype=np.int64)


def copy_zarr_data_safe(src_zarr, dst_zarr, clean_frame_indices, clean_episode_indices, episode_ends):
    """安全地复制干净的数据到新的zarr文件，避免numpy数组索引问题"""
    
    # 创建新的episode信息
    clean_episode_starts = get_episode_starts(episode_ends)
    
    # 计算新的episode_ends（重新映射到连续的帧索引）
    new_episode_ends = []
    current_frame = 0
    
    for episode_idx in clean_episode_indices:
        start = clean_episode_starts[episode_idx]
        end = episode_ends[episode_idx]
        episode_length = end - start
        current_frame += episode_length
        new_episode_ends.append(current_frame)
    
    new_episode_ends = np.array(new_episode_ends, dtype=np.int64)
    
    # 创建meta组
    meta_group = dst_zarr.create_group('meta')
    
    # 复制干净的episode信息
    print("复制episode names...")
    episode_names_data = src_zarr['meta']['episode_names']
    clean_episode_names = []
    for idx in tqdm(clean_episode_indices, desc="收集episode names"):
        clean_episode_names.append(episode_names_data[idx])
    
    meta_group.create_dataset('episode_names', data=clean_episode_names, 
                             chunks=True, compression='gzip')
    meta_group.create_dataset('episode_ends', data=new_episode_ends, 
                             chunks=True, compression='gzip')
    
    print(f"Meta信息已创建: {len(clean_episode_indices)} 个干净episodes")
    
    # 创建data组
    data_group = dst_zarr.create_group('data')
    
    # 复制各种数据字段
    data_fields = ['extrinsic', 'image', 'instruction', 'instruction_num', 'intrinsic', 'presence']
    
    for field in data_fields:
        if field in src_zarr['data']:
            print(f"正在复制 data/{field}...")
            src_data = src_zarr['data'][field]
            
            # 根据字段选择合适的chunk size和压缩
            if field == 'image':
                # 图像数据使用较小的chunk以节省内存
                chunk_size = (500, 384, 384, 3)
                compression = 'blosc'
                batch_size = 100  # 图像数据用更小的batch
            else:
                chunk_size = True  # 自动选择
                compression = 'gzip'
                batch_size = 1000
            
            # 创建目标数据集
            if len(src_data.shape) == 1:
                dst_data = data_group.create_dataset(
                    field, 
                    shape=(len(clean_frame_indices),),
                    dtype=src_data.dtype,
                    chunks=chunk_size if chunk_size != True else True,
                    compression=compression
                )
            else:
                new_shape = (len(clean_frame_indices),) + src_data.shape[1:]
                dst_data = data_group.create_dataset(
                    field,
                    shape=new_shape,
                    dtype=src_data.dtype,
                    chunks=chunk_size if chunk_size != True else True,
                    compression=compression
                )
            
            # 逐个复制数据以避免numpy数组索引问题
            print(f"  复制 {len(clean_frame_indices)} 帧的 {field} 数据...")
            for i in tqdm(range(len(clean_frame_indices)), desc=f"复制 {field}"):
                frame_idx = clean_frame_indices[i]
                dst_data[i] = src_data[frame_idx]
    
    # 复制 state 和 action 数据（两层结构：main_field/sub_field）
    hierarchical_fields = ['state', 'action']
    
    for main_field in hierarchical_fields:
        if main_field in src_zarr['data']:
            print(f"正在复制 data/{main_field}...")
            
            # 创建主字段的组
            main_group = data_group.create_group(main_field)
            
            # 遍历子字段 (hand, wrist, shape)
            for sub_field in src_zarr['data'][main_field].keys():
                print(f"  正在复制 data/{main_field}/{sub_field}...")
                
                src_data = src_zarr['data'][main_field][sub_field]
                
                # 根据数据类型选择压缩方式
                compression = 'gzip'
                chunk_size = True
                
                # 创建目标数据集
                if len(src_data.shape) == 1:
                    dst_data = main_group.create_dataset(
                        sub_field, 
                        shape=(len(clean_frame_indices),),
                        dtype=src_data.dtype,
                        chunks=chunk_size,
                        compression=compression
                    )
                else:
                    new_shape = (len(clean_frame_indices),) + src_data.shape[1:]
                    dst_data = main_group.create_dataset(
                        sub_field,
                        shape=new_shape,
                        dtype=src_data.dtype,
                        chunks=chunk_size,
                        compression=compression
                    )
                
                # 逐个复制数据
                print(f"    复制 {len(clean_frame_indices)} 帧的 {main_field}/{sub_field} 数据...")
                for i in tqdm(range(len(clean_frame_indices)), desc=f"复制 {main_field}/{sub_field}"):
                    frame_idx = clean_frame_indices[i]
                    dst_data[i] = src_data[frame_idx]
    
    print("数据复制完成!")


def main():
    parser = argparse.ArgumentParser(description='Clean TACO zarr dataset by removing dirty episodes')
    parser.add_argument('--input_zarr', type=str, 
                       default='/share_data/datasets/taco/taco_45pca_newpresence.zarr',
                       help='Input zarr file path')
    parser.add_argument('--output_zarr', type=str,
                       default='/share_data/datasets/taco/taco_45pca_newpresence_clean2.zarr',
                       help='Output clean zarr file path')
    parser.add_argument('--dirty_episodes_json', type=str,
                       default='dirty_taco_episodes.json',
                       help='Path to dirty episodes JSON file')
    parser.add_argument('--dry_run', action='store_true',
                       help='Only show statistics without creating new zarr file')
    
    args = parser.parse_args()
    
    # 检查输入文件
    if not os.path.exists(args.input_zarr):
        print(f"错误: 输入zarr文件不存在: {args.input_zarr}")
        return 1
    
    if not os.path.exists(args.dirty_episodes_json):
        print(f"错误: 脏episodes JSON文件不存在: {args.dirty_episodes_json}")
        return 1
    
    # 加载脏episodes信息
    print("加载脏episodes信息...")
    dirty_episode_indices, dirty_data = load_dirty_episodes(args.dirty_episodes_json)
    
    # 打开源zarr文件
    print("打开源zarr文件...")
    src_zarr = zarr.open(args.input_zarr, mode='r')
    
    # 获取episode信息
    episode_ends = src_zarr['meta']['episode_ends'][:]
    episode_starts = get_episode_starts(episode_ends)
    total_episodes = len(episode_ends)
    total_frames = episode_ends[-1]
    
    print(f"源zarr信息:")
    print(f"  总episodes: {total_episodes}")
    print(f"  总帧数: {total_frames}")
    
    # 计算干净的episodes
    clean_episode_indices = []
    for i in range(total_episodes):
        if i not in dirty_episode_indices:
            clean_episode_indices.append(i)
    
    clean_episode_indices = np.array(clean_episode_indices)
    
    # 获取干净episodes的所有帧索引
    print("计算干净帧索引...")
    clean_frame_indices = get_clean_frame_indices(episode_starts, episode_ends, dirty_episode_indices)
    
    print(f"清理后信息:")
    print(f"  干净episodes: {len(clean_episode_indices)}")
    print(f"  干净帧数: {len(clean_frame_indices)}")
    print(f"  移除episodes: {len(dirty_episode_indices)}")
    print(f"  移除帧数: {total_frames - len(clean_frame_indices)}")
    print(f"  数据保留率: {len(clean_frame_indices) / total_frames:.2%}")
    
    if args.dry_run:
        print("Dry run模式，不创建新文件")
        return 0
    
    # 检查输出文件
    if os.path.exists(args.output_zarr):
        response = input(f"输出文件 {args.output_zarr} 已存在，是否覆盖? (y/N): ")
        if response.lower() != 'y':
            print("操作取消")
            return 0
        import shutil
        shutil.rmtree(args.output_zarr)
    
    # 创建新的zarr文件
    print("创建新的zarr文件...")
    dst_zarr = zarr.open(args.output_zarr, mode='w')
    
    # 复制数据
    copy_zarr_data_safe(src_zarr, dst_zarr, clean_frame_indices, clean_episode_indices, episode_ends)
    
    print(f"清理完成! 新文件保存到: {args.output_zarr}")
    print(f"原始大小: {total_frames} 帧, {total_episodes} episodes")
    print(f"清理后大小: {len(clean_frame_indices)} 帧, {len(clean_episode_indices)} episodes")
    
    return 0


if __name__ == '__main__':
    exit(main()) 