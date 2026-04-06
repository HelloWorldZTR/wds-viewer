#!/usr/bin/env python3
"""
收集HOI4D中有手部动作信息和RGB视频的episodes

扫描数据集，找到同时具备以下条件的episodes：
1. 有RGB视频文件 (HOI4D_release/<rel_key>/align_rgb/image.mp4)
2. 有MANO手部姿态数据 (mano_hand_pose/left_hand/<rel_key>/*_mano.npy 或 mano_hand_pose/right_hand/<rel_key>/*_mano.npy)
3. 将episode的rel_key保存到JSON文件中
"""

import os
import json
import glob
from typing import List, Set
from tqdm import tqdm


def collect_mano_rel_keys(data_root: str) -> Set[str]:
    """收集所有有MANO手部姿态数据的rel_keys"""
    rel_keys = set()
    
    # 检查左手和右手数据
    for hand_side in ['left_hand', 'right_hand']:
        mano_root = os.path.join(data_root, 'mano_hand_pose', hand_side)
        if not os.path.exists(mano_root):
            continue
            
        # 遍历寻找*_mano.npy文件
        for cur_root, dirs, files in os.walk(mano_root):
            # 检查是否有*_mano.npy文件
            mano_files = [f for f in files if f.endswith('_mano.npy')]
            if mano_files:
                # 获取相对于mano_root的路径
                rel = os.path.relpath(cur_root, mano_root).replace('\\', '/')
                rel_keys.add(rel)
    
    return rel_keys


def collect_video_rel_keys(release_root: str) -> Set[str]:
    """收集所有有RGB视频的rel_keys"""
    rel_keys = set()
    
    # 查找所有image.mp4文件
    pattern = os.path.join(release_root, '**', 'align_rgb', 'image.mp4')
    video_paths = glob.glob(pattern, recursive=True)
    
    for video_path in video_paths:
        # 获取相对路径：从release_root到align_rgb的父目录
        rel_path = os.path.relpath(os.path.dirname(os.path.dirname(video_path)), release_root)
        rel_key = rel_path.replace('\\', '/')
        rel_keys.add(rel_key)
    
    return rel_keys


def collect_episodes_with_mano_and_video(data_root: str) -> List[str]:
    """收集同时有MANO手部姿态数据和RGB视频的episodes
    
    Args:
        data_root: HOI4D数据集根目录
        
    Returns:
        episodes: episode rel_key列表
    """
    release_root = os.path.join(data_root, 'HOI4D_release')
    
    print(f"扫描MANO数据目录: {os.path.join(data_root, 'mano_hand_pose')}")
    print(f"扫描视频目录: {release_root}")
    
    # 收集有MANO数据的episodes
    mano_keys = collect_mano_rel_keys(data_root)
    print(f"找到 {len(mano_keys)} 个有MANO手部姿态数据的episodes")
    
    # 收集有视频的episodes
    if os.path.exists(release_root):
        video_keys = collect_video_rel_keys(release_root)
        print(f"找到 {len(video_keys)} 个有RGB视频的episodes")
    else:
        print(f"警告: 视频目录不存在 {release_root}")
        video_keys = set()
    
    # 找交集
    common_keys = mano_keys & video_keys
    episodes = sorted(list(common_keys))
    
    print(f"找到 {len(episodes)} 个同时有MANO手部姿态数据和RGB视频的episodes")
    
    return episodes


def save_episodes_to_json(episodes: List[str], output_path: str):
    """将episodes列表保存到JSON文件
    
    Args:
        episodes: episode rel_key列表
        output_path: 输出JSON文件路径
    """
    data = {
        "metadata": {
            "total_episodes": len(episodes),
            "description": "HOI4D episodes with both MANO hand pose data and RGB videos",
            "mano_path": "mano_hand_pose/{left_hand|right_hand}/<rel_key>/*_mano.npy",
            "video_path": "HOI4D_release/<rel_key>/align_rgb/image.mp4",
            "generated_by": "collect_annotated_episodes.py"
        },
        "episodes": episodes
    }
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"已保存 {len(episodes)} 个episodes到 {output_path}")


def analyze_episodes(episodes: List[str]):
    """分析episodes的分布情况"""
    if not episodes:
        return
    
    # 统计各个维度的分布
    h_stats = {}  # H维度
    c_stats = {}  # C维度 (类别)
    t_stats = {}  # T维度 (任务)
    
    for episode in episodes:
        parts = episode.split('/')
        for part in parts:
            if part.startswith('H') and len(part) > 1 and part[1:].isdigit():
                h_id = part[1:]
                h_stats[h_id] = h_stats.get(h_id, 0) + 1
            elif part.startswith('C') and len(part) > 1 and part[1:].isdigit():
                c_id = part[1:]
                c_stats[c_id] = c_stats.get(c_id, 0) + 1
            elif part.startswith('T') and len(part) > 1 and part[1:].isdigit():
                t_id = part[1:]
                t_stats[t_id] = t_stats.get(t_id, 0) + 1
    
    print("\n数据分布统计:")
    
    if h_stats:
        print(f"H维度 (人员): {len(h_stats)} 个不同的人员")
        top_h = sorted(h_stats.items(), key=lambda x: x[1], reverse=True)[:5]
        for h_id, count in top_h:
            print(f"  H{h_id}: {count} episodes")
    
    if c_stats:
        print(f"C维度 (物体类别): {len(c_stats)} 个不同的类别")
        top_c = sorted(c_stats.items(), key=lambda x: x[1], reverse=True)[:5]
        for c_id, count in top_c:
            print(f"  C{c_id}: {count} episodes")
    
    if t_stats:
        print(f"T维度 (任务): {len(t_stats)} 个不同的任务")
        top_t = sorted(t_stats.items(), key=lambda x: x[1], reverse=True)[:5]
        for t_id, count in top_t:
            print(f"  T{t_id}: {count} episodes")


def main():
    # 配置路径
    data_root = "/share_data/datasets/hoi4d"
    output_path = "/home/guantianrui/HOI4D/annotated_episodes.json"
    
    print(f"开始扫描HOI4D数据集: {data_root}")
    
    # 收集有MANO数据和视频的episodes
    episodes = collect_episodes_with_mano_and_video(data_root)
    
    # 分析数据分布
    analyze_episodes(episodes)
    
    # 保存到JSON文件
    save_episodes_to_json(episodes, output_path)
    
    # 显示前几个示例
    print(f"\n前10个episodes示例:")
    for i, episode in enumerate(episodes[:10]):
        print(f"  {i+1}. {episode}")
    
    if len(episodes) > 10:
        print(f"  ... 还有 {len(episodes) - 10} 个episodes")


if __name__ == "__main__":
    main() 