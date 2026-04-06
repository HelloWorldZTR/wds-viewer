#!/usr/bin/env python3
"""
Script to generate train/test split for OakInk-v2 dataset
Test set includes:
1. Episodes with S10021 objects in obj_list
2. Episodes with Using/Operating tasks in seg_desc
"""

import pickle
import json
import os
from collections import defaultdict, Counter
import re

def check_obj_list_in_pickle(pickle_path):
    """Check obj_list content in a single pickle file"""
    try:
        # Try to load with custom unpickler that handles missing modules
        class SafeUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                # Handle torch tensors and other modules that might not be available
                if module.startswith('torch'):
                    # Return a dummy class for torch tensors
                    class DummyTensor:
                        def __init__(self, *args, **kwargs):
                            pass
                    return DummyTensor
                elif module == 'numpy':
                    return getattr(__import__('numpy'), name)
                else:
                    return super().find_class(module, name)
        
        with open(pickle_path, 'rb') as f:
            unpickler = SafeUnpickler(f)
            data = unpickler.load()
        
        if isinstance(data, dict) and 'obj_list' in data:
            return data['obj_list']
        else:
            return None
    except Exception as e:
        print(f"Error reading {pickle_path}: {e}")
        return None

def load_json_file(json_path):
    """Load and parse a JSON file"""
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error reading {json_path}: {e}")
        return None

def extract_seg_descriptions(data):
    """Extract all seg_desc values from the data structure"""
    seg_descs = []
    
    if isinstance(data, dict):
        for key, value in data.items():
            if isinstance(value, dict) and 'seg_desc' in value:
                seg_descs.append(value['seg_desc'])
    
    return seg_descs

def has_using_operating_tasks(seg_descs):
    """Check if any seg_desc contains Using/Operating tasks (very strict classification)"""
    # Based on the previous analysis, Using/Operating tasks include:
    # - "Use the mouse to control the laptop."
    # - "Use the gamecontroller to control the laptop."
    # - "Use the keyboard to control the laptop."
    
    for desc in seg_descs:
        desc_lower = desc.lower()
        # Very specific matching: must contain "use" AND "control" AND "laptop"
        if 'use' in desc_lower and 'control' in desc_lower and 'laptop' in desc_lower:
            return True
    return False

def extract_episode_name_from_filename(filename):
    """Extract episode name from filename"""
    # Remove .pkl or .json extension
    episode_name = filename.replace('.pkl', '').replace('.json', '')
    return episode_name

def main():
    base_dir = "/share_data/datasets/OakInk-v2"
    anno_dir = os.path.join(base_dir, "anno_preview")
    program_dir = os.path.join(base_dir, "program", "desc_info")
    
    if not os.path.exists(anno_dir):
        print(f"Directory {anno_dir} does not exist!")
        return
    
    if not os.path.exists(program_dir):
        print(f"Directory {program_dir} does not exist!")
        return
    
    # Get all episode names from anno_preview
    anno_files = [f for f in os.listdir(anno_dir) if f.endswith('.pkl')]
    all_episodes = set()
    
    for filename in anno_files:
        episode_name = extract_episode_name_from_filename(filename)
        all_episodes.add(episode_name)
    
    print(f"Found {len(all_episodes)} total episodes")
    
    # Part 1: Find episodes with S10021 objects
    print("Checking for S10021 objects...")
    episodes_with_s10021 = set()
    
    for filename in anno_files:
        pickle_path = os.path.join(anno_dir, filename)
        obj_list = check_obj_list_in_pickle(pickle_path)
        
        if obj_list is not None and 'S10021' in obj_list:
            episode_name = extract_episode_name_from_filename(filename)
            episodes_with_s10021.add(episode_name)
    
    print(f"Found {len(episodes_with_s10021)} episodes with S10021 objects")
    
    # Part 2: Find episodes with Using/Operating tasks
    print("Checking for Using/Operating tasks...")
    episodes_with_using_operating = set()
    
    program_files = [f for f in os.listdir(program_dir) if f.endswith('.json')]
    
    for filename in program_files:
        json_path = os.path.join(program_dir, filename)
        data = load_json_file(json_path)
        
        if data is not None:
            seg_descs = extract_seg_descriptions(data)
            if has_using_operating_tasks(seg_descs):
                episode_name = extract_episode_name_from_filename(filename)
                episodes_with_using_operating.add(episode_name)
    
    print(f"Found {len(episodes_with_using_operating)} episodes with Using/Operating tasks")
    
    # Combine test sets
    test_episodes = episodes_with_s10021.union(episodes_with_using_operating)
    print(f"Total test episodes: {len(test_episodes)}")
    
    # Check overlap
    overlap = episodes_with_s10021.intersection(episodes_with_using_operating)
    print(f"Episodes with both S10021 and Using/Operating: {len(overlap)}")
    
    # Create train set (all episodes not in test set)
    train_episodes = all_episodes - test_episodes
    print(f"Train episodes: {len(train_episodes)}")
    
    import random
    random_episodes = set(random.sample(list(train_episodes), 10))
    train_episodes = train_episodes - random_episodes
    
    # Create the split dictionary
    split_data = {
        "train": sorted(list(train_episodes)),
        "test_unseen_scene": sorted(list(episodes_with_s10021)),
        "test_unseen_task": sorted(list(episodes_with_using_operating)),
        "test_seen": sorted(list(random_episodes)),
    }
    
    # Save to JSON file
    output_file = "oakink2_split.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(split_data, f, indent=4, ensure_ascii=False)
    
    print(f"\nSplit saved to {output_file}")
    print(f"Train: {len(split_data['train'])} episodes")
    print(f"Test unseen task: {len(split_data['test_unseen_task'])} episodes")
    print(f"Test seen: {len(split_data['test_seen'])} episodes")
    
    # Show some examples
    print(f"\n=== Sample Train Episodes ===")
    for episode in sorted(list(train_episodes))[:5]:
        print(f"  {episode}")
    if len(train_episodes) > 5:
        print(f"  ... and {len(train_episodes) - 5} more")
    
    print(f"\n=== Sample Test Episodes ===")
    for episode in sorted(list(test_episodes))[:5]:
        print(f"  {episode}")
    if len(test_episodes) > 5:
        print(f"  ... and {len(test_episodes) - 5} more")
    
    # Show breakdown
    print(f"\n=== Test Set Breakdown ===")
    print(f"Episodes with S10021 only: {len(episodes_with_s10021 - episodes_with_using_operating)}")
    print(f"Episodes with Using/Operating only: {len(episodes_with_using_operating - episodes_with_s10021)}")
    print(f"Episodes with both: {len(overlap)}")

if __name__ == "__main__":
    main()
