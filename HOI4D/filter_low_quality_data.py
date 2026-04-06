#!/usr/bin/env python3
"""
Filter Low Quality HOI4D Data from Zarr

This script checks MANO pose data quality by:
1. Reading MANO pose data and camera extrinsics from zarr store
2. Converting MANO joints to image coordinates using camera intrinsics
3. Counting frames where >8 joints are outside image boundaries
4. Marking videos as "dirty" if >45 frames have poor joint visibility
5. Handling multiple episodes within a single zarr file using meta.episode_ends
"""

import os
import sys
import argparse
import json
import numpy as np
import zarr
from typing import Dict, List, Tuple, Optional
import glob
import re

# MANO related imports
try:
    from manopth.manolayer import ManoLayer
except ImportError:
    print("Warning: manopth not found. Please install it or add to PYTHONPATH")
    sys.exit(1)


def rot6_to_rotmat(r6: np.ndarray) -> np.ndarray:
    """Convert 6D rotation representation to rotation matrix."""
    a1 = r6[:3]
    a2 = r6[3:6]
    b1 = a1 / (np.linalg.norm(a1) + 1e-8)
    a2 = a2 - np.dot(b1, a2) * b1
    b2 = a2 / (np.linalg.norm(a2) + 1e-8)
    b3 = np.cross(b1, b2)
    R = np.stack([b1, b2, b3], axis=1)
    return R.astype(np.float32)


def rotmat_to_axisangle(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to axis-angle representation."""
    R = R.astype(np.float32)
    cos_theta = (np.trace(R) - 1.0) / 2.0
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    theta = np.arccos(cos_theta)
    if theta < 1e-8:
        return np.zeros((3,), dtype=np.float32)
    rx = R[2, 1] - R[1, 2]
    ry = R[0, 2] - R[2, 0]
    rz = R[1, 0] - R[0, 1]
    axis = np.array([rx, ry, rz], dtype=np.float32)
    axis = axis / (np.linalg.norm(axis) + 1e-8)
    return (axis * theta).astype(np.float32)


def project_points(pts_cam: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Project 3D camera points to 2D image coordinates."""
    zs = pts_cam[:, 2] + 1e-8
    us = fx * (pts_cam[:, 0] / zs) + cx
    vs = fy * (pts_cam[:, 1] / zs) + cy
    return np.stack([us, vs], axis=1)




def load_intrinsics_from_array(intrinsics_array: np.ndarray) -> Optional[tuple]:
    """Load camera intrinsics from a 3x3 or 4x1 numpy array."""
    if intrinsics_array.shape == (3, 3):
        return intrinsics_array[0, 0], intrinsics_array[1, 1], intrinsics_array[0, 2], intrinsics_array[1, 2]
    elif intrinsics_array.shape == (4, ):
        return intrinsics_array[0], intrinsics_array[1], intrinsics_array[2], intrinsics_array[3]
    else:
        print(f"Invalid intrinsics array shape: {intrinsics_array.shape}")
        return None


def get_mano_joints_in_camera_space(mano_layer, pose45: np.ndarray, global_r_aa: np.ndarray, 
                                   trans: np.ndarray, extrinsic: np.ndarray) -> np.ndarray:
    """Get MANO joints in camera space."""
    try:
        import torch
        
        theta = np.concatenate([global_r_aa.reshape(1, 3), pose45.reshape(1, 45)], axis=1)
        theta_t = torch.from_numpy(theta).float()
        beta_t = torch.zeros((1, 10), dtype=torch.float32)
        
        # Use MANO layer to get joints (this will run on CPU)
        with torch.no_grad():
            verts, joints = mano_layer(theta_t, beta_t)
        
        # Check if joints is valid
        if joints is None or joints.shape[0] == 0:
            raise ValueError(f"  Warning: MANO layer returned empty joints")
        
        # Convert to meters and add translation
        joints_np = joints.detach().cpu().numpy()[0] / 1000.0
        joints_world = joints_np + trans.reshape(1, 3)
        
        # Transform to camera space
        R_wc = extrinsic[:3, :3]
        t_wc = extrinsic[:3, 3]
        joints_cam = (R_wc @ joints_world.T).T + t_wc.reshape(1, 3)
        
        return joints_cam.astype(np.float32)
    except Exception as e:
        raise ValueError(f"  Error in get_mano_joints_in_camera_space: {e}")


def check_joints_visibility(joints_2d: np.ndarray, image_width: int, image_height: int, 
                           threshold: int = 8) -> bool:
    """Check if more than threshold joints are outside image boundaries."""
    # Count joints outside image
    outside_count = 0
    for joint in joints_2d:
        u, v = joint[0], joint[1]
        if u < 0 or u >= image_width or v < 0 or v >= image_height:
            outside_count += 1
    
    return outside_count > threshold


def collect_zarr_files(zarr_root: str) -> List[str]:
    """Collect all zarr store paths."""
    
    if os.path.isdir(zarr_root) and zarr_root.endswith('.zarr'):
        return [zarr_root]
    
    return []




def get_episode_ranges(meta_group) -> List[Tuple[int, int]]:
    """Extract episode start and end frame indices from meta.episode_ends."""
    try:
        if 'episode_ends' not in meta_group:
            print(f"  Warning: No episode_ends found in meta group")
            return []
        
        episode_ends = meta_group['episode_ends'][:]
        if len(episode_ends) == 0:
            print(f"  Warning: episode_ends is empty")
            return []
        
        # Convert to list of (start, end) tuples
        episode_ranges = []
        start_frame = 0
        
        for end_frame in episode_ends:
            episode_ranges.append((start_frame, int(end_frame)))
            start_frame = int(end_frame)
        
        print(f"  Found {len(episode_ranges)} episodes: {episode_ranges}")
        return episode_ranges
        
    except Exception as e:
        print(f"  Error extracting episode ranges: {e}")
        return []


def check_episode_quality(episode_start: int, episode_end: int, data_group, mano_left: ManoLayer, 
                         mano_right: ManoLayer, fx: float, fy: float, cx: float, cy: float,
                         image_width: int, image_height: int, joint_threshold: int = 8,
                         presence_code: int = 3) -> Tuple[int, int, str]:
    """Check quality of a single episode within a zarr file.
    
    Args:
        presence_code: 0=none, 1=left only, 2=right only, 3=both hands
    """
    
    episode_frames = episode_end - episode_start
    print(f"    Episode frames {episode_start}-{episode_end} ({episode_frames} total)")
    
    # Determine which hands to process based on presence code
    process_left = presence_code in [1, 3]   # Left hand present
    process_right = presence_code in [2, 3]  # Right hand present
    
    print(f"    Presence code {presence_code}: left={process_left}, right={process_right}")
    
    bad_frames = 0
    hand_info = []
    
    # Process each frame in this episode
    for frame_idx in range(episode_start, episode_end):
        try:
            # Get hand pose data
            hand_data = data_group['state']['hand'][frame_idx]
            wrist18 = data_group['state']['wrist'][frame_idx]
            extrinsic = data_group['extrinsic'][frame_idx].reshape(4, 4).astype(np.float32)
            
            frame_bad = False
            
            # Check the actual data dimensions and handle accordingly
            if len(hand_data) == 30:
                # Original 15D PCA format: 15 for left + 15 for right
                L_pose15 = hand_data[:15]
                R_pose15 = hand_data[15:30]
                # Pad to 45D with zeros for compatibility
                L_pose45 = np.pad(L_pose15, (0, 30), mode='constant', constant_values=0)
                R_pose45 = np.pad(R_pose15, (0, 30), mode='constant', constant_values=0)
            elif len(hand_data) == 90:
                # New 45D PCA format: 45 for left + 45 for right
                L_pose45 = hand_data[:45]
                R_pose45 = hand_data[45:90]
            else:
                print(f"      Warning: Unexpected hand data size {len(hand_data)}, skipping frame {frame_idx}")
                bad_frames += 1
                continue
            
            # Extract wrist data
            L_t3 = wrist18[0:3]
            L_rot6 = wrist18[6:12]
            L_R = rot6_to_rotmat(L_rot6)
            L_aa = rotmat_to_axisangle(L_R)
            
            # Extract right hand wrist data
            R_t3 = wrist18[3:6]
            R_rot6 = wrist18[12:18]
            R_R = rot6_to_rotmat(R_rot6)
            R_aa = rotmat_to_axisangle(R_R)
            
            # Process left hand if presence code indicates it should be present
            if process_left:
                try:
                    left_joints_cam = get_mano_joints_in_camera_space(
                        mano_left, L_pose45, L_aa, L_t3, extrinsic)
                    
                    # Project to image coordinates
                    left_joints_2d = project_points(left_joints_cam, fx, fy, cx, cy)
                    
                    # Check visibility for left hand
                    left_bad = check_joints_visibility(left_joints_2d, image_width, image_height, joint_threshold)
                    if left_bad:
                        frame_bad = True
                        print(f"      Frame {frame_idx}: Left hand joints outside image boundaries")
                except Exception as e:
                    print(f"      Error processing left hand frame {frame_idx}: {e}")
                    frame_bad = True
            
            # Process right hand if presence code indicates it should be present
            if process_right:
                try:
                    right_joints_cam = get_mano_joints_in_camera_space(
                        mano_right, R_pose45, R_aa, R_t3, extrinsic)
                    
                    # Project to image coordinates
                    right_joints_2d = project_points(right_joints_cam, fx, fy, cx, cy)
                    
                    # Check visibility for right hand
                    right_bad = check_joints_visibility(right_joints_2d, image_width, image_height, joint_threshold)
                    if right_bad:
                        frame_bad = True
                        print(f"      Frame {frame_idx}: Right hand joints outside image boundaries")
                except Exception as e:
                    print(f"      Error processing right hand frame {frame_idx}: {e}")
                    frame_bad = True
            
            if frame_bad:
                bad_frames += 1
                
        except Exception as e:
            print(f"      Error processing frame {frame_idx}: {e}")
            bad_frames += 1
            continue
    
    # Create hand info string based on presence code
    if process_left:
        hand_info.append("left")
    if process_right:
        hand_info.append("right")
    hand_str = "+".join(hand_info) if hand_info else "none"
    
    return bad_frames, episode_frames, hand_str


def check_zarr_quality(zarr_path: str, mano_left: ManoLayer, mano_right: ManoLayer, 
                      max_bad_frames: int = 45, joint_threshold: int = 8) -> List[Dict]:
    """Check quality of all episodes within a single zarr store."""
    
    print(f"  Loading zarr store: {zarr_path}")
    
    try:
        # Open zarr store
        store = zarr.DirectoryStore(zarr_path)
        root = zarr.group(store=store, overwrite=False)
        
        # Check if meta group exists
        if 'meta' not in root:
            print(f"  Warning: No meta group found in zarr")
            return []
        
        # Get episode ranges
        episode_ranges = get_episode_ranges(root['meta'])
        if not episode_ranges:
            print(f"  Warning: No valid episodes found")
            return []
        
        # Get data group
        if 'data' not in root:
            print(f"  Warning: No data group found in zarr")
            return []
        
        data_group = root['data']
        
        # Get data arrays
        img_arr = data_group['image']
        state_hand = data_group['state']['hand']
        state_wrist = data_group['state']['wrist']
        
        # Check if extrinsic data exists
        extrinsic_ds = data_group.get('extrinsic', None)
        if extrinsic_ds is None:
            print(f"  Warning: No extrinsic data found in zarr")
            return []
        
        # Get presence codes for episodes
        presence_ds = root['meta'].get('presence', None)
        if presence_ds is None:
            print(f"  Warning: No presence data found in meta, assuming both hands for all episodes")
            presence_codes = [3] * len(episode_ranges)  # Default to both hands
        else:
            presence_codes = presence_ds[:]
            print(f"  Loaded presence codes: {presence_codes.shape}, first few: {presence_codes[:5]}")
        
        total_frames = state_hand.shape[0]
        if total_frames == 0:
            print(f"  Empty dataset")
            return []
        
        print(f"  Total frames in zarr: {total_frames}")
        
        # Check hand data dimensions
        if total_frames > 0:
            sample_hand = state_hand[0]
            print(f"  Hand data dimensions: {sample_hand.shape} (expected 30 for 15D PCA or 90 for 45D PCA)")
        
        # Get image dimensions
        if total_frames > 0:
            img = img_arr[0]
            image_height, image_width = img.shape[0], img.shape[1]
        else:
            image_width, image_height = 384, 384  # Default fallback
        
        print(f"  Image dimensions: {image_width}x{image_height}")
        
        # Load camera intrinsics from zarr store
        fx, fy, cx, cy = None, None, None, None
        
        # Load intrinsics from zarr store
        intrinsics_ds = data_group.get('intrinsic', None)
        if intrinsics_ds is not None:
            try:
                intrinsics = data_group['intrinsic'][0] if intrinsics_ds.shape[0] > 0 else intrinsics_ds
                if intrinsics is not None:
                    intrinsics = load_intrinsics_from_array(intrinsics)
                    if intrinsics:
                        fx, fy, cx, cy = intrinsics
                        print(f"  Loaded intrinsics from zarr: fx={fx}, fy={fy}, cx={cx}, cy={cy}")
                    else:
                        print(f"  Warning: Failed to parse intrinsics from zarr")
                else:
                    print(f"  Warning: Intrinsics array is empty")
            except Exception as e:
                print(f"  Warning: Failed to load intrinsics from zarr: {e}")
        else:
            print(f"  Warning: No intrinsics found in zarr")
        
        if fx is None:
            # Use default intrinsics based on image size
            f = max(image_width, image_height)
            fx, fy = f, f
            cx, cy = image_width / 2.0, image_height / 2.0
            print(f"  Using default intrinsics: fx={fx}, fy={fy}, cx={cx}, cy={cy}")
        
        # Process each episode
        episode_results = []
        
        for episode_idx, (episode_start, episode_end) in enumerate(episode_ranges):
            print(f"    Processing episode {episode_idx + 1}/{len(episode_ranges)}")
                
            # Get presence code for this episode
            if episode_idx < len(presence_codes):
                presence_code = int(presence_codes[episode_idx])
            else:
                print(f"      Warning: No presence code for episode {episode_idx}, assuming both hands")
                presence_code = 3  # Default to both hands
            
            # Validate episode range
            if episode_end > total_frames:
                print(f"      Warning: Episode end {episode_end} exceeds total frames {total_frames}")
                episode_end = total_frames
            
            if episode_start >= episode_end:
                print(f"      Warning: Invalid episode range {episode_start}-{episode_end}")
                continue
            
            # Check episode quality with presence code
            bad_frames, episode_frames, hand_str = check_episode_quality(
                episode_start, episode_end, data_group, mano_left, mano_right,
                fx, fy, cx, cy, image_width, image_height, joint_threshold, presence_code
            )
            
            # Determine if episode is dirty
            is_dirty = bad_frames > max_bad_frames
            
            episode_result = {
                'episode_idx': episode_idx,
                'episode_start': episode_start,
                'episode_end': episode_end,
                'episode_frames': episode_frames,
                'bad_frames': bad_frames,
                'bad_ratio': bad_frames / episode_frames if episode_frames > 0 else 0,
                'is_dirty': is_dirty,
                'hands': hand_str,
                'presence_code': presence_code
            }
            
            episode_results.append(episode_result)
            
            if is_dirty:
                print(f"      ❌ DIRTY: {bad_frames}/{episode_frames} bad frames ({bad_frames/episode_frames*100:.1f}%) [{hand_str}] (presence={presence_code})")
            else:
                print(f"      ✅ CLEAN: {bad_frames}/{episode_frames} bad frames ({bad_frames/episode_frames*100:.1f}%) [{hand_str}] (presence={presence_code})")
        
        return episode_results
        
    except Exception as e:
        print(f"  Error loading zarr store {zarr_path}: {e}")
        return []


def main():
    parser = argparse.ArgumentParser(description='Filter low quality HOI4D data from zarr based on MANO joint visibility')
    parser.add_argument('--zarr_root', type=str, required=True,
                       help='Root directory containing zarr stores or path to single zarr file')
    parser.add_argument('--mano_root', type=str, default='/home/guantianrui/manopth/mano/models',
                       help='MANO model directory')
    parser.add_argument('--max_bad_frames', type=int, default=13,
                       help='Maximum number of bad frames before marking episode as dirty')
    parser.add_argument('--joint_threshold', type=int, default=6,
                       help='Number of joints outside image to consider frame as bad')
    parser.add_argument('--zarr_filter', type=str, default=None,
                       help='Filter zarr files by substring (optional)')
    parser.add_argument('--max_zarrs', type=int, default=None,
                       help='Maximum number of zarr files to process (for testing)')
    parser.add_argument('--output_file', type=str, default='dirty_episodes.json',
                       help='Output file to save dirty episode results')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.zarr_root):
        print(f"Error: Zarr root does not exist: {args.zarr_root}")
        return 1
    
    # Initialize MANO layers
    print("Initializing MANO layers...")
    try:
        # Use 45D PCA for better accuracy, but the code will handle both 15D and 45D data
        mano_left = ManoLayer(mano_root=args.mano_root, use_pca=True, ncomps=45, 
                             flat_hand_mean=True, side='left', center_idx=0)
        mano_right = ManoLayer(mano_root=args.mano_root, use_pca=True, ncomps=45, 
                              flat_hand_mean=True, side='right', center_idx=0)
        print("MANO layers initialized successfully with 45D PCA")
        print("Note: Script will automatically handle both 15D and 45D input data")
    except Exception as e:
        print(f"Error initializing MANO layers: {e}")
        return 1
    
    # Collect zarr files
    print("Collecting zarr files...")
    zarr_files = collect_zarr_files(args.zarr_root)
    
    if args.zarr_filter:
        zarr_files = [z for z in zarr_files if args.zarr_filter in z]
        print(f"Filtered to {len(zarr_files)} zarr files containing '{args.zarr_filter}'")
    
    if args.max_zarrs:
        zarr_files = zarr_files[:args.max_zarrs]
        print(f"Limited to first {len(zarr_files)} zarr files")
    
    if not zarr_files:
        print("No zarr files found to process")
        return 1
    
    print(f"Found {len(zarr_files)} zarr files to process")
    
    # Process zarr files
    all_episode_results = []
    total_zarrs_processed = 0
    total_episodes_processed = 0
    
    for i, zarr_path in enumerate(zarr_files):
        print(f"\n[{i+1}/{len(zarr_files)}] Checking quality: {zarr_path}")
        
        episode_results = check_zarr_quality(
            zarr_path, mano_left, mano_right, args.max_bad_frames, args.joint_threshold)
        
        if episode_results:
            total_zarrs_processed += 1
            total_episodes_processed += len(episode_results)
            
            # Add zarr path to each episode result
            for episode_result in episode_results:
                episode_result['zarr_path'] = zarr_path
                all_episode_results.append(episode_result)
    
    # Calculate statistics
    dirty_episodes = [ep for ep in all_episode_results if ep['is_dirty']]
    clean_episodes = [ep for ep in all_episode_results if not ep['is_dirty']]
    
    # Save results
    results = {
        'total_zarrs': len(zarr_files),
        'zarrs_processed': total_zarrs_processed,
        'total_episodes': total_episodes_processed,
        'dirty_episodes': len(dirty_episodes),
        'clean_episodes': len(clean_episodes),
        'dirty_ratio': len(dirty_episodes) / total_episodes_processed if total_episodes_processed > 0 else 0,
        'max_bad_frames_threshold': args.max_bad_frames,
        'joint_threshold': args.joint_threshold,
        'episode_results': all_episode_results
    }
    
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n=== Summary ===")
    print(f"Total zarr files: {len(zarr_files)}")
    print(f"Zarr files processed: {total_zarrs_processed}")
    print(f"Total episodes: {total_episodes_processed}")
    print(f"Dirty episodes: {len(dirty_episodes)}")
    print(f"Clean episodes: {len(clean_episodes)}")
    print(f"Dirty ratio: {len(dirty_episodes)/total_episodes_processed*100:.1f}%")
    print(f"Results saved to: {args.output_file}")
    
    # Show some statistics about dirty episodes
    if dirty_episodes:
        print(f"\n=== Dirty Episodes Statistics ===")
        bad_frame_counts = [ep['bad_frames'] for ep in dirty_episodes]
        bad_ratios = [ep['bad_ratio'] for ep in dirty_episodes]
        
        print(f"Average bad frames per dirty episode: {np.mean(bad_frame_counts):.1f}")
        print(f"Average bad frame ratio: {np.mean(bad_ratios)*100:.1f}%")
        worst_episode = max(dirty_episodes, key=lambda x: x['bad_frames'])
        print(f"Worst episode: {worst_episode['zarr_path']} (episode {worst_episode['episode_idx']})")
        print(f"  - Bad frames: {worst_episode['bad_frames']}")
        print(f"  - Bad ratio: {worst_episode['bad_ratio']*100:.1f}%")
    
    # Show presence code statistics
    if all_episode_results:
        print(f"\n=== Presence Code Statistics ===")
        presence_counts = {}
        for ep in all_episode_results:
            presence = ep.get('presence_code', 3)
            if presence not in presence_counts:
                presence_counts[presence] = {'total': 0, 'dirty': 0}
            presence_counts[presence]['total'] += 1
            if ep['is_dirty']:
                presence_counts[presence]['dirty'] += 1
        
        presence_names = {0: 'none', 1: 'left_only', 2: 'right_only', 3: 'both_hands'}
        for presence_code, counts in sorted(presence_counts.items()):
            name = presence_names.get(presence_code, f'unknown_{presence_code}')
            dirty_ratio = counts['dirty'] / counts['total'] * 100 if counts['total'] > 0 else 0
            print(f"  {name} (code {presence_code}): {counts['total']} episodes, {counts['dirty']} dirty ({dirty_ratio:.1f}%)")
    
    return 0


if __name__ == '__main__':
    sys.exit(main()) 