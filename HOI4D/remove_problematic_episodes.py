#!/usr/bin/env python3
"""
Remove problematic episodes from HOI4D zarr dataset.
This script takes the union of episodes with large wrist coordinates and large camera ranges,
then creates a new zarr file excluding these problematic episodes.
"""

import numpy as np
import zarr
import argparse
import json
import os
from typing import Dict, List, Set, Tuple
import shutil


def load_problematic_episodes(wrist_json: str, camera_json: str) -> Set[str]:
    """Load and combine episode keys from both JSON files.
    
    Args:
        wrist_json: Path to large_wrist_coordinates_npy.json
        camera_json: Path to large_camera_range.json
    
    Returns:
        Set of episode keys to remove
    """
    problematic_episodes = set()
    
    # Load wrist coordinates results
    try:
        with open(wrist_json, 'r', encoding='utf-8') as f:
            wrist_data = json.load(f)
        
        for episode in wrist_data.get('episodes_with_large_coords', []):
            episode_key = episode.get('episode_key')
            if episode_key:
                problematic_episodes.add(episode_key)
        
        print(f"Found {len(problematic_episodes)} episodes with large wrist coordinates")
    
    except Exception as e:
        print(f"Warning: Could not load {wrist_json}: {e}")
    
    # Load camera range results
    try:
        with open(camera_json, 'r', encoding='utf-8') as f:
            camera_data = json.load(f)
        
        camera_episodes = set()
        for episode in camera_data.get('episodes_with_large_ranges', []):
            episode_key = episode.get('episode_key')
            if episode_key:
                camera_episodes.add(episode_key)
                problematic_episodes.add(episode_key)
        
        print(f"Found {len(camera_episodes)} episodes with large camera ranges")
    
    except Exception as e:
        print(f"Warning: Could not load {camera_json}: {e}")
    
    print(f"Total unique problematic episodes: {len(problematic_episodes)}")
    return problematic_episodes


def create_episode_mapping_from_build_order(data_root: str) -> Dict[str, int]:
    """Create episode key to index mapping by recreating the build order.
    
    Args:
        data_root: HOI4D data root directory
    
    Returns:
        Dictionary mapping episode keys to zarr indices
    """
    # Recreate the same logic used in build_hoi4d_zarr.py
    from collections import defaultdict
    import glob
    
    def collect_mano_episode_dirs(side_root: str) -> Dict[str, str]:
        mapping: Dict[str, str] = {}
        for cur_root, dirs, files in os.walk(side_root):
            npy_files = [f for f in files if f.endswith('_mano.npy')]
            if len(npy_files) > 0:
                rel = os.path.relpath(cur_root, side_root).replace('\\', '/')
                mapping[rel] = cur_root
        return mapping

    def collect_annotation_episode_dirs(ann_root: str) -> Dict[str, str]:
        mapping: Dict[str, str] = {}
        for cur_root, dirs, files in os.walk(ann_root):
            base = os.path.basename(cur_root)
            if len(base) > 1 and base[0] == 'T' and base[1:].isdigit():
                rel = os.path.relpath(cur_root, ann_root).replace('\\', '/')
                mapping[rel] = cur_root
        return mapping
    
    print(f"Recreating episode mapping from build order using data_root: {data_root}")
    
    right_root = os.path.join(data_root, 'mano_hand_pose', 'right_hand')
    left_root = os.path.join(data_root, 'mano_hand_pose', 'left_hand')
    ann_root = os.path.join(data_root, 'HOI4D_annotations')
    
    # Collect episodes (same logic as in build script)
    right_eps = collect_mano_episode_dirs(right_root) if os.path.isdir(right_root) else {}
    left_eps = collect_mano_episode_dirs(left_root) if os.path.isdir(left_root) else {}
    episode_eps = collect_annotation_episode_dirs(ann_root) if os.path.isdir(ann_root) else {}
    
    # Get intersection and sort (same as build script)
    left_right_keys = set(right_eps.keys()) | set(left_eps.keys())
    keys = sorted(left_right_keys & set(episode_eps.keys()))
    
    print(f"Found {len(keys)} episodes in build order")
    
    # Create mapping: episode_key -> zarr_index
    episode_mapping = {}
    for idx, rel_key in enumerate(keys):
        episode_mapping[rel_key] = idx
    
    return episode_mapping


def map_episode_keys_to_indices(zarr_path: str, problematic_keys: Set[str], data_root: str) -> List[int]:
    """Map episode keys to episode indices in the zarr file.
    
    Args:
        zarr_path: Path to the zarr dataset
        problematic_keys: Set of episode keys to find
        data_root: HOI4D data root directory for recreating build order
    
    Returns:
        List of episode indices to remove
    """
    print(f"Loading zarr dataset from: {zarr_path}")
    f = zarr.open(zarr_path, mode='r')
    
    if 'meta' not in f or 'episode_ends' not in f['meta']:
        raise ValueError("No episode_ends found in meta data")
    
    episode_ends = f['meta']['episode_ends'][:]
    total_episodes = len(episode_ends)
    
    print(f"Dataset contains {total_episodes} episodes")
    
    # Create mapping from episode keys to indices
    episode_mapping = create_episode_mapping_from_build_order(data_root)
    
    if len(episode_mapping) != total_episodes:
        print(f"Warning: Mapping has {len(episode_mapping)} episodes, zarr has {total_episodes}")
        print("This may indicate the zarr was built with different parameters")
    
    # Find indices of problematic episodes
    indices_to_remove = []
    found_episodes = set()
    
    for episode_key in problematic_keys:
        if episode_key in episode_mapping:
            index = episode_mapping[episode_key]
            indices_to_remove.append(index)
            found_episodes.add(episode_key)
    
    print(f"Found {len(indices_to_remove)} problematic episodes in zarr:")
    print(f"  Mapped successfully: {len(found_episodes)}")
    print(f"  Not found in mapping: {len(problematic_keys - found_episodes)}")
    
    if len(problematic_keys - found_episodes) > 0:
        print("Episodes not found in mapping:")
        for episode in sorted(problematic_keys - found_episodes):
            print(f"  {episode}")
    
    return sorted(indices_to_remove)


def create_cleaned_zarr(input_zarr: str, output_zarr: str, episodes_to_remove: List[int]) -> None:
    """Create a new zarr file excluding specified episodes.
    
    Args:
        input_zarr: Path to input zarr dataset
        output_zarr: Path to output zarr dataset
        episodes_to_remove: List of episode indices to exclude
    """
    print(f"Creating cleaned zarr: {output_zarr}")
    
    # Open input zarr
    input_root = zarr.open(input_zarr, mode='r')
    
    # Create output zarr
    os.makedirs(output_zarr, exist_ok=True)
    output_store = zarr.DirectoryStore(output_zarr)
    output_root = zarr.group(store=output_store, overwrite=True)
    
    # Get episode boundaries
    episode_ends = input_root['meta']['episode_ends'][:]
    total_episodes = len(episode_ends)
    
    # Calculate which episodes to keep
    episodes_to_keep = [i for i in range(total_episodes) if i not in episodes_to_remove]
    print(f"Keeping {len(episodes_to_keep)} out of {total_episodes} episodes")
    
    if len(episodes_to_keep) == 0:
        print("Error: No episodes to keep!")
        return
    
    # Calculate episode boundaries
    episode_boundaries = []
    start_frame = 0
    for end_frame in episode_ends:
        episode_boundaries.append((start_frame, end_frame))
        start_frame = end_frame
    
    # Collect frames from episodes to keep
    frames_to_keep = []
    for episode_idx in episodes_to_keep:
        start_frame, end_frame = episode_boundaries[episode_idx]
        frames_to_keep.extend(range(start_frame, end_frame))
    
    # Convert to numpy array for zarr indexing
    frames_to_keep = np.array(frames_to_keep, dtype=np.int64)
    total_frames_to_keep = len(frames_to_keep)
    print(f"Total frames to keep: {total_frames_to_keep}")
    
    # Create output groups
    data_grp = output_root.create_group('data')
    meta_grp = output_root.create_group('meta')
    state_grp = data_grp.create_group('state')
    action_grp = data_grp.create_group('action')
    
    # Copy data for kept frames
    print("Copying data...")
    
    # State data
    if 'state' in input_root['data']:
        for key in input_root['data']['state'].keys():
            input_data = input_root['data']['state'][key]
            print(f"Copying state/{key}: {input_data.shape} -> ", end="")
            
            if len(frames_to_keep) > 0:
                kept_data = input_data.oindex[frames_to_keep]
                output_ds = state_grp.create_dataset(
                    key, 
                    data=kept_data,
                    chunks=input_data.chunks,
                    dtype=input_data.dtype,
                    overwrite=True
                )
                print(f"{kept_data.shape}")
            else:
                # Create empty dataset with same structure
                output_ds = state_grp.create_dataset(
                    key,
                    shape=(0,) + input_data.shape[1:],
                    chunks=input_data.chunks,
                    dtype=input_data.dtype,
                    overwrite=True
                )
                print("(0, ...)")
    
    # Action data
    if 'action' in input_root['data']:
        for key in input_root['data']['action'].keys():
            input_data = input_root['data']['action'][key]
            print(f"Copying action/{key}: {input_data.shape} -> ", end="")
            
            if len(frames_to_keep) > 0:
                kept_data = input_data.oindex[frames_to_keep]
                output_ds = action_grp.create_dataset(
                    key,
                    data=kept_data,
                    chunks=input_data.chunks,
                    dtype=input_data.dtype,
                    overwrite=True
                )
                print(f"{kept_data.shape}")
            else:
                output_ds = action_grp.create_dataset(
                    key,
                    shape=(0,) + input_data.shape[1:],
                    chunks=input_data.chunks,
                    dtype=input_data.dtype,
                    overwrite=True
                )
                print("(0, ...)")
    
    # Other data (instruction, extrinsic, image, etc.)
    for key in input_root['data'].keys():
        if key not in ['state', 'action']:
            input_data = input_root['data'][key]
            print(f"Copying data/{key}: {input_data.shape} -> ", end="")
            
            if len(frames_to_keep) > 0:
                kept_data = input_data.oindex[frames_to_keep]
                output_ds = data_grp.create_dataset(
                    key,
                    data=kept_data,
                    chunks=input_data.chunks,
                    dtype=input_data.dtype,
                    overwrite=True
                )
                print(f"{kept_data.shape}")
            else:
                output_ds = data_grp.create_dataset(
                    key,
                    shape=(0,) + input_data.shape[1:],
                    chunks=input_data.chunks,
                    dtype=input_data.dtype,
                    overwrite=True
                )
                print("(0, ...)")
    
    # Calculate new episode ends
    new_episode_ends = []
    current_frame = 0
    
    for episode_idx in episodes_to_keep:
        start_frame, end_frame = episode_boundaries[episode_idx]
        episode_length = end_frame - start_frame
        current_frame += episode_length
        new_episode_ends.append(current_frame)
    
    # Create meta data
    meta_grp.create_dataset('episode_ends', data=np.array(new_episode_ends, dtype=np.int64), dtype=np.int64, overwrite=True)
    
    # Copy presence data if it exists
    if 'presence' in input_root['meta']:
        presence_data = input_root['meta']['presence'][:]
        kept_presence = presence_data[episodes_to_keep]
        meta_grp.create_dataset('presence', data=kept_presence, dtype=input_root['meta']['presence'].dtype, overwrite=True)
    
    # Update root attributes
    output_root.attrs['n_episodes'] = len(episodes_to_keep)
    output_root.attrs['n_frames'] = total_frames_to_keep
    output_root.attrs['removed_episodes'] = len(episodes_to_remove)
    
    print(f"Cleaned zarr created successfully!")
    print(f"Original: {total_episodes} episodes")
    print(f"Removed: {len(episodes_to_remove)} episodes")
    print(f"Final: {len(episodes_to_keep)} episodes")


def save_removal_report(problematic_episodes: Set[str], output_path: str) -> None:
    """Save a report of removed episodes.
    
    Args:
        problematic_episodes: Set of episode keys that were removed
        output_path: Path to save the report
    """
    report = {
        'removal_timestamp': str(np.datetime64('now')),
        'total_removed': len(problematic_episodes),
        'removed_episodes': sorted(list(problematic_episodes)),
        'removal_criteria': [
            'Large wrist coordinates (absolute values > threshold)',
            'Large camera translation ranges (max-min > threshold)'
        ]
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"Removal report saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Remove problematic episodes from HOI4D zarr dataset")
    parser.add_argument("--input_zarr", type=str, 
                       default="/share_data/datasets/hoi4d/hoi4d_new_center.zarr",
                       help="Path to input zarr dataset")
    parser.add_argument("--output_zarr", type=str,
                       default="/share_data/datasets/hoi4d/hoi4d_cleaned.zarr",
                       help="Path to output cleaned zarr dataset")
    parser.add_argument("--data_root", type=str,
                       default="/share_data/datasets/hoi4d",
                       help="Path to HOI4D data root directory (needed for episode mapping)")
    parser.add_argument("--wrist_json", type=str,
                       default="large_wrist_coordinates_npy.json",
                       help="Path to wrist coordinates JSON file")
    parser.add_argument("--camera_json", type=str,
                       default="large_camera_range.json", 
                       help="Path to camera range JSON file")
    parser.add_argument("--report_output", type=str,
                       default="episode_removal_report.json",
                       help="Path to save removal report")
    parser.add_argument("--dry_run", action="store_true",
                       help="Show what would be removed without actually doing it")
    
    args = parser.parse_args()
    
    try:
        # Load problematic episodes
        problematic_episodes = load_problematic_episodes(args.wrist_json, args.camera_json)
        
        if len(problematic_episodes) == 0:
            print("No problematic episodes found. Nothing to remove.")
            return 0
        
        print(f"\nProblematic episodes to remove:")
        for episode in sorted(problematic_episodes):
            print(f"  {episode}")
        
        # Map episode keys to zarr indices
        print(f"\nMapping episode keys to zarr indices...")
        episodes_to_remove = map_episode_keys_to_indices(args.input_zarr, problematic_episodes, args.data_root)
        
        if len(episodes_to_remove) == 0:
            print("No episodes found in zarr to remove. Check if episode keys match the zarr build order.")
            return 1
        
        print(f"\nFound {len(episodes_to_remove)} episodes to remove from zarr")
        
        if args.dry_run:
            print(f"\nDry run complete. Would remove {len(episodes_to_remove)} episodes from zarr.")
            print("Episode indices to remove:", episodes_to_remove[:10], "..." if len(episodes_to_remove) > 10 else "")
            return 0
        
        # Save removal report
        save_removal_report(problematic_episodes, args.report_output)
        
        # Create cleaned zarr
        print(f"\nCreating cleaned zarr dataset...")
        create_cleaned_zarr(args.input_zarr, args.output_zarr, episodes_to_remove)
        
        print(f"\n" + "="*80)
        print("SUCCESS!")
        print("="*80)
        print(f"Created cleaned zarr: {args.output_zarr}")
        print(f"Removed {len(episodes_to_remove)} problematic episodes")
        print(f"Removal report saved to: {args.report_output}")
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main()) 