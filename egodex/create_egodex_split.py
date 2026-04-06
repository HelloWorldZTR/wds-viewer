#!/usr/bin/env python3
"""
为 EgoDex 数据集创建 train/test 分割

策略：
1. 选择一个 episode 数量 <= 500 的完整 task 作为测试集
2. 从其他 task 中随机选择相同数量的 episode 加入测试集
3. 剩余的 episode 作为训练集
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
import argparse


def load_filtered_episodes(file_path: str) -> list:
    """加载过滤后的 episodes 数据"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['episodes']


def analyze_task_distribution(episodes: list) -> dict:
    """分析 task 分布"""
    task_counts = Counter(ep['task'] for ep in episodes)
    
    # 按 task 分组 episodes
    task_episodes = defaultdict(list)
    for ep in episodes:
        task_episodes[ep['task']].append(ep)
    
    return task_counts, task_episodes


def select_test_task(task_counts: Counter, max_episodes: int = 500) -> tuple:
    """选择适合作为测试集的 task"""
    # 找到 episode 数量 <= max_episodes 的 tasks
    valid_tasks = [(task, count) for task, count in task_counts.items() if count <= max_episodes]
    
    if not valid_tasks:
        raise ValueError(f"No tasks with <= {max_episodes} episodes found!")
    
    # 选择数量最多的 task（在限制范围内）
    valid_tasks.sort(key=lambda x: x[1], reverse=True)
    selected_task, selected_count = valid_tasks[0]
    
    print(f"Selected task for test set: '{selected_task}' ({selected_count} episodes)")
    return selected_task, selected_count


def create_train_test_split(episodes: list, max_test_task_episodes: int = 300, random_seed: int = 42) -> dict:
    """创建 train/test 分割"""
    random.seed(random_seed)
    
    # 分析 task 分布
    task_counts, task_episodes = analyze_task_distribution(episodes)
    
    print(f"Total tasks: {len(task_counts)}")
    print(f"Total episodes: {sum(task_counts.values())}")
    
    # 选择测试 task
    test_task, test_task_count = select_test_task(task_counts, max_test_task_episodes)
    
    # 获取测试 task 的所有 episodes
    test_episodes_from_task = task_episodes[test_task]
    
    # 从其他 task 中随机选择相同数量的 episodes
    other_episodes = []
    for task, eps in task_episodes.items():
        if task != test_task:
            other_episodes.extend(eps)
    
    print(f"Available episodes from other tasks: {len(other_episodes)}")
    
    # 随机选择相同数量的其他 episodes
    additional_test_count = test_task_count
    if len(other_episodes) < additional_test_count:
        print(f"Warning: Only {len(other_episodes)} episodes available from other tasks, using all of them")
        additional_test_episodes = other_episodes
        train_episodes = []
    else:
        additional_test_episodes = random.sample(other_episodes, additional_test_count)
        # 剩余的作为训练集 - 使用 (episode_id, task, part) 作为唯一标识
        additional_test_ids = set((ep['episode_id'], ep['task'], ep['part']) for ep in additional_test_episodes)
        train_episodes = [ep for ep in other_episodes if (ep['episode_id'], ep['task'], ep['part']) not in additional_test_ids]
    
    # 组合测试集
    test_episodes = test_episodes_from_task + additional_test_episodes
    
    print(f"\nFinal split:")
    print(f"  Test episodes: {len(test_episodes)} (from task '{test_task}': {len(test_episodes_from_task)}, random from others: {len(additional_test_episodes)})")
    print(f"  Train episodes: {len(train_episodes)}")
    print(f"  Total: {len(test_episodes) + len(train_episodes)}")
    
    # 验证没有重复 - 使用 (episode_id, task, part) 作为唯一标识
    test_ids = set((ep['episode_id'], ep['task'], ep['part']) for ep in test_episodes)
    train_ids = set((ep['episode_id'], ep['task'], ep['part']) for ep in train_episodes)
    
    if test_ids & train_ids:
        raise ValueError("Found overlapping episodes between train and test sets!")
    
    # 分析测试集中的 task 分布
    test_task_counts = Counter(ep['task'] for ep in test_episodes)
    print(f"\nTest set task distribution:")
    for task, count in test_task_counts.most_common():
        print(f"  {task}: {count} episodes")
    
    return {
        'train': [{'part': ep['part'], 'task': ep['task'], 'episode_id': ep['episode_id']} for ep in train_episodes],
        'test': [{'part': ep['part'], 'task': ep['task'], 'episode_id': ep['episode_id']} for ep in test_episodes],
        'metadata': {
            'total_episodes': len(episodes),
            'train_episodes': len(train_episodes),
            'test_episodes': len(test_episodes),
            'test_task': test_task,
            'test_task_episodes': len(test_episodes_from_task),
            'additional_test_episodes': len(additional_test_episodes),
            'random_seed': random_seed,
            'max_test_task_episodes': max_test_task_episodes,
            'test_task_distribution': dict(test_task_counts)
        }
    }


def main():
    parser = argparse.ArgumentParser(description='Create train/test split for EgoDex dataset')
    parser.add_argument('--input', type=str, default='/home/guantianrui/egodex/filtered_episodes.json',
                        help='Path to filtered_episodes.json')
    parser.add_argument('--output', type=str, default='/home/guantianrui/egodex/egodex_split.json',
                        help='Output split file path')
    parser.add_argument('--max_test_task_episodes', type=int, default=1000,
                        help='Maximum episodes for test task')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    print(f"Loading episodes from: {args.input}")
    episodes = load_filtered_episodes(args.input)
    
    print(f"Creating train/test split...")
    split_data = create_train_test_split(
        episodes, 
        max_test_task_episodes=args.max_test_task_episodes,
        random_seed=args.random_seed
    )
    
    print(f"\nSaving split to: {args.output}")
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(split_data, f, indent=2, ensure_ascii=False)
    
    print("Split creation completed!")
    
    # 显示一些统计信息
    metadata = split_data['metadata']
    print(f"\nSummary:")
    print(f"  Total episodes: {metadata['total_episodes']}")
    print(f"  Train episodes: {metadata['train_episodes']} ({metadata['train_episodes']/metadata['total_episodes']*100:.1f}%)")
    print(f"  Test episodes: {metadata['test_episodes']} ({metadata['test_episodes']/metadata['total_episodes']*100:.1f}%)")
    print(f"  Test task: '{metadata['test_task']}' ({metadata['test_task_episodes']} episodes)")
    print(f"  Additional random test episodes: {metadata['additional_test_episodes']}")


if __name__ == '__main__':
    main() 