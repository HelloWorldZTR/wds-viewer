#!/usr/bin/env python3
"""
Filter Clean Episodes - Remove problematic and invalid task episodes

This script reads valid_episodes_3_15s.json and removes episodes that are:
1. Listed in problematic_episodes.json
2. Belong to tasks listed in invalid_tasks.json

Output: clean_episodes.json with filtered episodes
"""

import json
import os
from typing import Set, Dict, List, Any


def load_json(file_path: str) -> Dict[str, Any]:
    """加载JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(data: Dict[str, Any], file_path: str) -> None:
    """保存JSON文件"""
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def get_problematic_episode_keys(problematic_episodes_file: str) -> Set[str]:
    """从problematic_episodes.json中获取有问题的episode key集合 (part/task/episode_id)"""
    if not os.path.exists(problematic_episodes_file):
        print(f"警告: 找不到文件 {problematic_episodes_file}")
        return set()
    
    data = load_json(problematic_episodes_file)
    problematic_keys = set()
    
    for episode in data.get('problematic_episodes', []):
        episode_id = episode.get('episode_id')
        part = episode.get('part')
        task = episode.get('task')
        
        if episode_id and part and task:
            # 使用 part/task/episode_id 作为唯一标识
            episode_key = f"{part}/{task}/{episode_id}"
            problematic_keys.add(episode_key)
    
    print(f"找到 {len(problematic_keys)} 个有问题的episodes")
    return problematic_keys


def get_invalid_tasks(invalid_tasks_file: str) -> Set[str]:
    """从invalid_tasks.json中获取无效任务集合"""
    if not os.path.exists(invalid_tasks_file):
        print(f"警告: 找不到文件 {invalid_tasks_file}")
        return set()
    
    data = load_json(invalid_tasks_file)
    invalid_tasks = set()
    
    # 遍历所有类别的无效任务
    for category, tasks in data.items():
        if isinstance(tasks, list):
            for task in tasks:
                invalid_tasks.add(task)  # 格式: "part/task"
    
    print(f"找到 {len(invalid_tasks)} 个无效任务:")
    for task in sorted(invalid_tasks):
        print(f"  - {task}")
    
    return invalid_tasks


def filter_episodes(valid_episodes_file: str, 
                   problematic_episodes_file: str, 
                   invalid_tasks_file: str,
                   output_file: str) -> None:
    """过滤episodes，移除有问题的和属于无效任务的episodes"""
    
    print("=== 开始过滤Episodes ===")
    
    # 加载数据
    print("加载数据文件...")
    valid_data = load_json(valid_episodes_file)
    problematic_keys = get_problematic_episode_keys(problematic_episodes_file)
    invalid_tasks = get_invalid_tasks(invalid_tasks_file)
    
    # 获取原始episodes
    original_episodes = valid_data.get('episodes', [])
    original_count = len(original_episodes)
    print(f"原始episodes数量: {original_count}")
    
    # 过滤episodes
    clean_episodes = []
    removed_problematic = 0
    removed_invalid_task = 0
    
    for episode in original_episodes:
        episode_id = episode.get('episode_id')
        part = episode.get('part')
        task = episode.get('task')
        
        # 构造任务路径: "part/task"
        task_path = f"{part}/{task}"
        
        # 构造episode唯一标识: "part/task/episode_id"
        episode_key = f"{part}/{task}/{episode_id}"
        
        # 检查是否为有问题的episode
        if episode_key in problematic_keys:
            removed_problematic += 1
            continue
        
        # 检查是否属于无效任务
        if task_path in invalid_tasks:
            removed_invalid_task += 1
            continue
        
        # 保留这个episode
        clean_episodes.append(episode)
    
    # 更新统计信息
    clean_count = len(clean_episodes)
    total_removed = removed_problematic + removed_invalid_task
    
    print(f"\n=== 过滤结果 ===")
    print(f"原始episodes: {original_count}")
    print(f"移除有问题的episodes: {removed_problematic}")
    print(f"移除无效任务的episodes: {removed_invalid_task}")
    print(f"总共移除: {total_removed}")
    print(f"剩余clean episodes: {clean_count}")
    print(f"保留率: {clean_count/original_count:.2%}")
    
    # 计算新的总时长
    total_duration = sum(episode.get('duration', 0) for episode in clean_episodes)
    total_hours = total_duration / 3600
    
    # 构造输出数据
    output_data = {
        "metadata": {
            "dataset_root": valid_data.get('metadata', {}).get('dataset_root', ''),
            "min_duration": valid_data.get('metadata', {}).get('min_duration', 3.0),
            "max_duration": valid_data.get('metadata', {}).get('max_duration', 15.0),
            "original_episodes_count": original_count,
            "removed_problematic_episodes": removed_problematic,
            "removed_invalid_task_episodes": removed_invalid_task,
            "total_removed_episodes": total_removed,
            "clean_episodes_count": clean_count,
            "retention_rate": clean_count / original_count,
            "total_clean_duration_seconds": total_duration,
            "total_clean_duration_hours": total_hours,
            "source_files": {
                "valid_episodes": valid_episodes_file,
                "problematic_episodes": problematic_episodes_file,
                "invalid_tasks": invalid_tasks_file
            }
        },
        "episodes": clean_episodes
    }
    
    # 保存结果
    save_json(output_data, output_file)
    print(f"\n清理后的episodes已保存到: {output_file}")
    print(f"清理后总时长: {total_hours:.2f} 小时 ({total_duration:.2f} 秒)")


def main():
    # 文件路径
    valid_episodes_file = "/home/guantianrui/egodex/valid_episodes_3_15s.json"
    problematic_episodes_file = "/home/guantianrui/egodex/problematic_episodes.json"
    invalid_tasks_file = "/home/guantianrui/egodex/invalid_tasks.json"
    output_file = "/home/guantianrui/egodex/clean_episodes.json"
    
    print(f"输入文件:")
    print(f"  Valid episodes: {valid_episodes_file}")
    print(f"  Problematic episodes: {problematic_episodes_file}")
    print(f"  Invalid tasks: {invalid_tasks_file}")
    print(f"输出文件: {output_file}")
    
    # 检查输入文件是否存在
    for file_path in [valid_episodes_file, problematic_episodes_file, invalid_tasks_file]:
        if not os.path.exists(file_path):
            print(f"错误: 找不到文件 {file_path}")
            return 1
    
    # 执行过滤
    filter_episodes(valid_episodes_file, problematic_episodes_file, invalid_tasks_file, output_file)
    
    return 0


if __name__ == "__main__":
    exit(main()) 