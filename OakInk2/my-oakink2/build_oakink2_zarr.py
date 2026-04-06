#!/usr/bin/env python3
"""
构建 OakInk2 Zarr 数据集
整合转换后的 MANO 参数、相机参数和图像数据
"""

import os
import pickle
import tarfile
import numpy as np
import zarr
from PIL import Image
from pathlib import Path
from typing import List, Tuple
import cv2
import io
import argparse
import json
import re

INSTRUCTION_MAX_CHARS = 512

def extract_images_from_tar(tar_path: str, episode_name: str, T: int, img_size: int = 384) -> np.ndarray:
    """Extract RGB frames from OakInk2 tar file and align to length T.
    Uses camera serial 2 (104422070088) by default.
    
    Args:
        tar_path: Path to tar file
        episode_name: Episode name for filtering
        T: Target number of frames
        img_size: Target image size
        
    Returns:
        images: [T, H, W, 3] RGB images
    """
    images = np.zeros((T, img_size, img_size, 3), dtype=np.uint8)
    
    try:
        with tarfile.open(tar_path, 'r') as tar:
            members = [m for m in tar.getmembers() if m.isfile()]
            
            # 按 episode 提取候选帧，并解析相机 serial 目录名
            serial_to_members = {}
            for member in members:
                name = member.name
                if episode_name not in name:
                    continue
                filename = os.path.basename(name)
                ext = os.path.splitext(filename)[1].lower()
                if ext not in ('.png', '.jpg', '.jpeg'):
                    continue
                # 解析 episode_name 之后的第一段目录作为 serial id
                try:
                    rel = name.split(episode_name, 1)[1].lstrip('/')
                    serial_id = rel.split('/', 1)[0] if '/' in rel else None
                except Exception:
                    serial_id = None
                if not serial_id:
                    continue
                serial_to_members.setdefault(serial_id, []).append(member)

            if not serial_to_members:
                print(f"Found 0 images for episode {episode_name} (no serial dirs detected)")
                return images

            '''
            Serial 0: 104422070088
            Serial 1: 104422070904
            Serial 2: 104422070969
            Serial 3: 104422071041
            '''
            selected_serial = "104422070969" 
            if selected_serial not in serial_to_members:
                print(f"Camera serial {selected_serial} not found for episode {episode_name}. Available: {sorted(serial_to_members.keys())}")
                return images
            episode_members = serial_to_members[selected_serial]

            # 将 (frame_id, member) 组成列表并按帧排序
            pairs = []
            for member in episode_members:
                filename = os.path.basename(member.name)
                try:
                    frame_id = int(os.path.splitext(filename)[0])
                    pairs.append((frame_id, member))
                except ValueError:
                    continue
            pairs.sort(key=lambda x: x[0])

            print(f"Found {len(pairs)} images for episode {episode_name} with serial {selected_serial}")

            for i, (frame_id, member) in enumerate(pairs[:T]):
                try:
                    f = tar.extractfile(member)
                    if f is not None:
                        img_data = f.read()
                        img = Image.open(io.BytesIO(img_data)).convert('RGB')
                        img = img.resize((img_size, img_size), Image.LANCZOS)
                        images[i] = np.array(img)
                except Exception as e:
                    print(f"Error loading image {member.name}: {e}")
                    continue
                    
            # 如果图像数量不足 T，用最后一帧填充
            if len(pairs) < T:
                last_valid_idx = min(len(pairs) - 1, T - 1)
                if last_valid_idx >= 0:
                    for i in range(len(pairs), T):
                        images[i] = images[last_valid_idx]
                    
    except Exception as e:
        print(f"Error processing tar file {tar_path}: {e}")

    return images


def scale_intrinsics(intrinsics: np.ndarray, original_size: tuple, target_size: int) -> np.ndarray:
    """Scale camera intrinsics based on image resizing.
    
    Args:
        intrinsics: [T, 4] array of (fx, fy, cx, cy)
        original_size: (width, height) of original images
        target_size: target square image size
        
    Returns:
        scaled_intrinsics: [T, 4] scaled intrinsics
    """
    original_width, original_height = original_size
    scale_x = target_size / original_width
    scale_y = target_size / original_height
    
    scaled_intrinsics = intrinsics.copy()
    scaled_intrinsics[:, 0] *= scale_x  # fx
    scaled_intrinsics[:, 1] *= scale_y  # fy
    scaled_intrinsics[:, 2] *= scale_x  # cx
    scaled_intrinsics[:, 3] *= scale_y  # cy
    
    return scaled_intrinsics

def load_mano_data(mano_file: str) -> dict:
    """Load converted MANO data from npz file"""
    data = np.load(mano_file)
    return {
        'global_rots': data['global_rots'],      # [T, 3]
        'pose_coeffs': data['pose_coeffs'],      # [T, 15] or [T, 45]
        'trans': data['trans'],                  # [T, 3]
        'betas': data['betas'],                  # [T, 10]
        'extrinsics': data['extrinsics'],        # [T, 16]
        'intrinsics': data['intrinsics'],        # [T, 4]
        'frame_ids': data['frame_ids']           # [T]
    }

def load_episode_instructions(dataset_root: str, episode_name: str) -> List[Tuple[str, Tuple[int, int]]]:
    """Load instruction segments for the episode from program.tar.
    Returns list of (instruction_text, (start_frame, end_frame)) tuples.
    """
    instruction_segments = []
    
    # 检查是否有 program.tar 文件
    program_tar_path = os.path.join(dataset_root, 'program.tar')
    if not os.path.isfile(program_tar_path):
        print(f"Warning: program.tar not found at {program_tar_path}")
        return [("finish the task", (0, -1))]  # 整个 episode 用占位符
    
    try:
        # 从 tar 文件中读取对应的 JSON 文件
        import tarfile
        with tarfile.open(program_tar_path, 'r') as tar:
            json_path_in_tar = f"program/desc_info/{episode_name}.json"
            try:
                member = tar.getmember(json_path_in_tar)
                f = tar.extractfile(member)
                if f is not None:
                    desc = json.load(f)
                    # 解析每个时间段的指令
                    for k, v in desc.items():
                        if isinstance(v, dict) and 'seg_desc' in v and isinstance(v['seg_desc'], str):
                            txt = v['seg_desc'].strip()
                            if txt:
                                # 解析时间范围，格式如 "(None, (966, 5954))"
                                try:
                                    # 简单解析：提取数字对
                                    numbers = re.findall(r'\d+', k)
                                    if len(numbers) >= 2:
                                        start_frame = int(numbers[0])
                                        end_frame = int(numbers[1])
                                        instruction_segments.append((txt[:INSTRUCTION_MAX_CHARS], (start_frame, end_frame)))
                                        print(start_frame, end_frame, txt)
                                except:
                                    # 如果解析失败，使用整个 episode
                                    instruction_segments.append((txt[:INSTRUCTION_MAX_CHARS], (0, -1)))
            except KeyError:
                print(f"Warning: {json_path_in_tar} not found in program.tar")
            except Exception as e:
                print(f"Warning: failed to read {json_path_in_tar} from program.tar: {e}")
    except Exception as e:
        print(f"Warning: failed to open program.tar: {e}")
    
    if not instruction_segments:
        instruction_segments = [("finish the task", (0, -1))]
    
    # 去重和处理重叠的指令段
    instruction_segments = remove_overlapping_segments(instruction_segments)
    
    return instruction_segments

def remove_overlapping_segments(segments: List[Tuple[str, Tuple[int, int]]]) -> List[Tuple[str, Tuple[int, int]]]:
    """Remove overlapping instruction segments, keeping longer ones."""
    if not segments:
        return segments
    
    # 按开始时间排序
    segments = sorted(segments, key=lambda x: x[1][0])
    
    filtered_segments = []
    
    for i, (text, (start, end)) in enumerate(segments):
        should_keep = True
        
        # 检查是否与已保留的段重叠
        for j, (kept_text, (kept_start, kept_end)) in enumerate(filtered_segments):
            # 检查重叠情况
            overlap_start = max(start, kept_start)
            overlap_end = min(end, kept_end)
            
            if overlap_start < overlap_end:  # 有重叠
                # 计算重叠比例
                current_length = end - start
                kept_length = kept_end - kept_start
                overlap_length = overlap_end - overlap_start
                
                current_overlap_ratio = overlap_length / current_length if current_length > 0 else 0
                kept_overlap_ratio = overlap_length / kept_length if kept_length > 0 else 0
                
                # 如果重叠超过50%，则进行取舍
                if current_overlap_ratio > 0.9 or kept_overlap_ratio > 0.9:
                    if current_length > kept_length:
                        # 当前段更长，替换已保留的段
                        print(f"  Replacing overlapping segment: '{kept_text}' ({kept_start}-{kept_end}) with '{text}' ({start}-{end})")
                        filtered_segments[j] = (text, (start, end))
                        should_keep = False
                        break
                    else:
                        # 已保留的段更长或相等，跳过当前段
                        print(f"  Skipping overlapping segment: '{text}' ({start}-{end}) overlaps with '{kept_text}' ({kept_start}-{kept_end})")
                        should_keep = False
                        break
        
        if should_keep:
            filtered_segments.append((text, (start, end)))
    
    # 重新按开始时间排序
    filtered_segments = sorted(filtered_segments, key=lambda x: x[1][0])
    
    print(f"  Filtered {len(segments)} -> {len(filtered_segments)} instruction segments after removing overlaps")
    return filtered_segments

def parse_hand_presence_from_program_info(dataset_root: str, episode_name: str, start_frame: int, end_frame: int) -> int:
    """从程序信息中解析手部存在性
    
    Args:
        dataset_root: 数据集根目录
        episode_name: episode名称
        start_frame: 开始帧
        end_frame: 结束帧
        
    Returns:
        presence_code: 0=none, 1=left only, 2=right only, 3=both hands
    """
    program_tar_path = os.path.join(dataset_root, 'program.tar')
    if not os.path.isfile(program_tar_path):
        print(f"Warning: program.tar not found, defaulting to both hands")
        return 3
    
    try:
        import tarfile
        with tarfile.open(program_tar_path, 'r') as tar:
            program_info_path = f"program/program_info/{episode_name}.json"
            try:
                member = tar.getmember(program_info_path)
                f = tar.extractfile(member)
                if f is not None:
                    program_info = json.load(f)
                    
                    # 查找与当前时间段重叠的程序段
                    left_present = False
                    right_present = False
                    
                    for key_str, info in program_info.items():
                        # 解析键：(str(lh_interval), str(rh_interval))
                        try:
                            # 使用 ast.literal_eval 安全解析键
                            import ast
                            key_tuple = ast.literal_eval(key_str)
                            
                            # key_tuple 应该是 (lh_interval, rh_interval) 的格式
                            lh_interval = key_tuple[0]  # 可能是 None 或 (start, end)
                            rh_interval = key_tuple[1]  # 可能是 None 或 (start, end)
                            
                            # 检查左手间隔
                            if lh_interval is not None:
                                # 检查是否与当前段重叠
                                if lh_interval[1] > start_frame and lh_interval[0] < end_frame:
                                    left_present = True
                            
                            # 检查右手间隔
                            if rh_interval is not None:
                                # 检查是否与当前段重叠
                                if rh_interval[1] > start_frame and rh_interval[0] < end_frame:
                                    right_present = True
                                    
                        except Exception as e:
                            print(f"Warning: failed to parse program key '{key_str}': {e}")
                            continue
                    
                    # 计算 presence code
                    if left_present and right_present:
                        return 3  # both hands
                    elif left_present:
                        return 1  # left only
                    elif right_present:
                        return 2  # right only
                    else:
                        return 0  # none
                        
            except KeyError:
                print(f"Warning: {program_info_path} not found in program.tar")
            except Exception as e:
                print(f"Warning: failed to read {program_info_path}: {e}")
    except Exception as e:
        print(f"Warning: failed to open program.tar: {e}")
    
    # 默认返回双手
    return 3

def load_split_file(split_file_path: str) -> dict:
    """加载数据集分割文件
    
    Args:
        split_file_path: 分割文件路径 (JSON格式)
        
    Returns:
        split_dict: 包含 'train' 和 'test_unseen_scene' 和 'test_unseen_task' 和 'test_seen' 键的字典，值为 episode 名称列表
    """
    if not os.path.isfile(split_file_path):
        raise FileNotFoundError(f"Split file not found: {split_file_path}")
    
    with open(split_file_path, 'r', encoding='utf-8') as f:
        split_dict = json.load(f)
    
    if 'train' not in split_dict or 'test_unseen_scene' not in split_dict or 'test_unseen_task' not in split_dict or 'test_seen' not in split_dict:
        raise ValueError("Split file must contain 'train' and 'test_unseen_scene' and 'test_unseen_task' and 'test_seen' keys")
    
    print(f"Loaded split file: {len(split_dict['train'])} train episodes, {len(split_dict['test_unseen_scene'])} test unseen scene episodes, {len(split_dict['test_unseen_task'])} test unseen task episodes, {len(split_dict['test_seen'])} test seen episodes")
    return split_dict

def build_oakink2_zarr(
    dataset_root: str,
    mano_dir: str,
    output_path: str,
    use_pca: bool = True,
    img_size: int = 384,
    split_file: str = None,
    split_type: str = None
):
    """
    构建 OakInk2 Zarr 数据集（按指令分割子 episode）
    
    Args:
        dataset_root: OakInk2 数据集根目录
        mano_dir: 转换后的 MANO 数据目录
        output_path: 输出 Zarr 文件路径
        use_pca: 是否使用 15维 PCA (True) 或 45维 PCA (False)
        img_size: 图像尺寸
        split_file: 分割文件路径（可选）
        split_type: 分割类型 ('train' 或 'test_unseen_scene' 或 'test_unseen_task' 或 'test_seen'，当提供 split_file 时必须指定）
    """
    print(f"Building OakInk2 Zarr dataset (split by instructions)...")
    print(f"Dataset root: {dataset_root}")
    print(f"MANO data dir: {mano_dir}")
    print(f"Output path: {output_path}")
    print(f"Use PCA: {use_pca}")
    
    # 加载分割文件（如果提供）
    split_episodes = None
    if split_file:
        if not split_type:
            raise ValueError("split_type must be specified when split_file is provided")
        if split_type not in ['train', 'test_unseen_scene', 'test_unseen_task', 'test_seen']:
            raise ValueError("split_type must be either 'train' or 'test_unseen_scene' or 'test_unseen_task' or 'test_seen'")
        
        split_dict = load_split_file(split_file)
        split_episodes = set(split_dict[split_type])
        print(f"Using {split_type} split with {len(split_episodes)} episodes")

    # 数据目录
    data_dir = os.path.join(dataset_root, "data")

    # 获取所有 MANO 数据文件（按 use_pca/full 匹配）
    suffix = 'pca' if use_pca else 'full'
    left_files = list(Path(mano_dir).glob(f"*_left_{suffix}.npz"))
    right_files = list(Path(mano_dir).glob(f"*_right_{suffix}.npz"))

    print(f"Found {len(left_files)} left hand files and {len(right_files)} right hand files")

    # 匹配左右手文件
    episodes = []
    for left_file in left_files:
        episode_name = left_file.stem.replace(f'_left_{suffix}', '')
        right_file = Path(mano_dir) / f"{episode_name}_right_{suffix}.npz"

        # 调试信息：显示 episode 名称和分割检查
        print(f"Checking episode: {episode_name}")
        if split_episodes is not None:
            if episode_name in split_episodes:
                print(f"  -> Found in {split_type} split")
            else:
                print(f"  -> NOT in {split_type} split")
                # 显示前几个分割中的名称作为参考
                if len(episodes) < 3:  # 只在前几个 episode 显示
                    sample_names = list(split_episodes)[:3]
                    print(f"  -> Sample names in split: {sample_names}")

        if right_file.exists():
            # 查找对应的 tar 文件
            tar_file = None
            for tar_path in Path(data_dir).glob("*.tar"):
                if episode_name in tar_path.stem:
                    tar_file = tar_path
                    break

            if tar_file and tar_file.exists():
                # 应用分割过滤（如果指定）
                if split_episodes is None or episode_name in split_episodes:
                    episodes.append({
                        'name': episode_name,
                        'left_mano': left_file,
                        'right_mano': right_file,
                        'tar_file': tar_file
                    })
                else:
                    print(f"Skipping episode {episode_name} (not in {split_type} split)")
            else:
                print(f"Warning: No tar file found for episode {episode_name}")
        else:
            print(f"Warning: No right hand file for episode {episode_name}")

    print(f"Processing {len(episodes)} complete episodes")
    if not episodes:
        print("No complete episodes found!")
        return

    # 如输出路径存在则重建
    if os.path.exists(output_path):
        print(f"Output path {output_path} already exists. Removing...")
        import shutil
        shutil.rmtree(output_path)
    
    print(f"Creating Zarr store at: {output_path}")
    store = zarr.DirectoryStore(output_path)
    root = zarr.group(store=store, overwrite=True)
    
    # 创建 groups 和可扩展 datasets
    data_grp = root.create_group("data")
    meta_grp = root.create_group("meta")
    state_grp = data_grp.create_group("state")
    action_grp = data_grp.create_group("action")

    # 现在 use_pca=True 表示15维PCA，use_pca=False 表示45维PCA
    pose_dim = 15 if use_pca else 45
    hand_dim = pose_dim * 2

    state_hand_ds = state_grp.create_dataset(
        "hand", shape=(0, hand_dim), chunks=(65536, hand_dim), dtype=np.float32, overwrite=True, maxshape=(None, hand_dim)
    )
    state_wrist_ds = state_grp.create_dataset(
        "wrist", shape=(0, 18), chunks=(65536, 18), dtype=np.float32, overwrite=True, maxshape=(None, 18)
    )
    state_shape_ds = state_grp.create_dataset(
        "shape", shape=(0, 20), chunks=(65536, 20), dtype=np.float32, overwrite=True, maxshape=(None, 20)
    )

    action_hand_ds = action_grp.create_dataset(
        "hand", shape=(0, hand_dim), chunks=(65536, hand_dim), dtype=np.float32, overwrite=True, maxshape=(None, hand_dim)
    )
    action_wrist_ds = action_grp.create_dataset(
        "wrist", shape=(0, 18), chunks=(65536, 18), dtype=np.float32, overwrite=True, maxshape=(None, 18)
    )
    action_shape_ds = action_grp.create_dataset(
        "shape", shape=(0, 20), chunks=(65536, 20), dtype=np.float32, overwrite=True, maxshape=(None, 20)
    )

    instruction_ds = data_grp.create_dataset(
        "instruction", shape=(0, 5), chunks=(65536, 5), dtype=f"U{INSTRUCTION_MAX_CHARS}", overwrite=True, maxshape=(None, 5)
    )
    instruction_num_ds = data_grp.create_dataset(
        "instruction_num", shape=(0,), chunks=(65536,), dtype=np.int8, overwrite=True, maxshape=(None,)
    )
    camera_extrinsic_ds = data_grp.create_dataset(
        "extrinsic", shape=(0, 16), chunks=(65536, 16), dtype=np.float32, overwrite=True, maxshape=(None, 16)
    )
    camera_intrinsic_ds = data_grp.create_dataset(
        "intrinsic", shape=(0, 4), chunks=(65536, 4), dtype=np.float32, overwrite=True, maxshape=(None, 4)
    )
    image_ds = data_grp.create_dataset(
        "image", shape=(0, img_size, img_size, 3), chunks=(64, img_size, img_size, 3), dtype=np.uint8, overwrite=True, maxshape=(None, img_size, img_size, 3)
    )
    presence_ds = data_grp.create_dataset(
        "presence", shape=(0,), chunks=(65536,), dtype=np.int8, overwrite=True, maxshape=(None,)
    )

    episode_ends: List[int] = []
    episode_names: List[str] = []
    total_frames = 0
    total_episodes = 0

    def rotation_matrix_to_6d(rot_matrix: np.ndarray) -> np.ndarray:
        R = np.asarray(rot_matrix, dtype=np.float32)
        return np.concatenate([R[:, 0], R[:, 1]], axis=0).astype(np.float32)

    for i, ep in enumerate(episodes):
        ep_name = ep['name']
        print(f"Processing episode {i+1}/{len(episodes)}: {ep_name}")

        left_data = load_mano_data(str(ep['left_mano']))
        right_data = load_mano_data(str(ep['right_mano']))
        T = int(len(left_data['frame_ids']))
        if T <= 1:
            print(f"  Skip {ep_name}: insufficient frames (T={T})")
            continue

        # 检查 frame_ids 的范围
        frame_ids = left_data['frame_ids']
        print(f"  MANO frame_ids range: {frame_ids[0]} - {frame_ids[-1]} (total: {T} frames)")

        # 获取指令分段
        instruction_segments = load_episode_instructions(dataset_root, ep_name)
        print(f"  Found {len(instruction_segments)} instruction segments")

        # 加载完整数据
        state_hand = np.concatenate([left_data['pose_coeffs'], right_data['pose_coeffs']], axis=1).astype(np.float32)
        
        def axis_angle_to_rotmat(axis_angle: np.ndarray) -> np.ndarray:
            aa = np.asarray(axis_angle, dtype=np.float32)
            angle = float(np.linalg.norm(aa))
            if angle < 1e-8:
                return np.eye(3, dtype=np.float32)
            axis = aa / angle
            x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
            c = np.cos(angle)
            s = np.sin(angle)
            C = 1.0 - c
            R = np.array([
                [c + x * x * C,     x * y * C - z * s, x * z * C + y * s],
                [y * x * C + z * s, c + y * y * C,     y * z * C - x * s],
                [z * x * C - y * s, z * y * C + x * s, c + z * z * C    ],
            ], dtype=np.float32)
            return R
        
        # 手腕：trans + rot6
        left_wrist = np.zeros((T, 9), dtype=np.float32)
        right_wrist = np.zeros((T, 9), dtype=np.float32)
        for t in range(T):
            left_wrist[t, :3] = left_data['trans'][t].astype(np.float32)
            lR = axis_angle_to_rotmat(left_data['global_rots'][t])
            left_wrist[t, 3:] = rotation_matrix_to_6d(lR)

            right_wrist[t, :3] = right_data['trans'][t].astype(np.float32)
            rR = axis_angle_to_rotmat(right_data['global_rots'][t])
            right_wrist[t, 3:] = rotation_matrix_to_6d(rR)
        state_wrist = np.concatenate([left_wrist[:, :3], right_wrist[:, :3], left_wrist[:, 3:], right_wrist[:, 3:]], axis=1)

        # 形状参数
        state_shape = np.concatenate([left_data['betas'], right_data['betas']], axis=1).astype(np.float32)

        # 相机参数（左右手相同）
        cam_extr_flat = left_data['extrinsics'].astype(np.float32)
        # cam_extr_flat = cam_extr_flat.reshape(-1, 4, 4)
        # cam_extr_flat = np.linalg.inv(cam_extr_flat)  # camera2world -> world2camera
        # cam_extr_flat = cam_extr_flat.reshape(-1, 16)
        
        # 相机内参需要根据图像缩放进行调整
        cam_intr_flat = left_data['intrinsics'].astype(np.float32)
        # 原始图像尺寸 848×480，缩放到 384×384
        cam_intr_flat = scale_intrinsics(cam_intr_flat, original_size=(848, 480), target_size=img_size)

        # 图像
        images = extract_images_from_tar(str(ep['tar_file']), ep_name, T, img_size)

        # 按指令分段处理
        for seg_idx, (instruction_text, (start_frame, end_frame)) in enumerate(instruction_segments):
            # 确定帧范围 - 需要将指令帧索引映射到 MANO 数据索引
            if end_frame == -1:  # 整个 episode
                seg_start_idx, seg_end_idx = 0, T
            else:
                # 找到指令帧范围在 frame_ids 中的对应索引
                seg_start_idx = 0
                seg_end_idx = T
                
                # 找到 start_frame 对应的索引
                for i, fid in enumerate(frame_ids):
                    if fid >= start_frame:
                        seg_start_idx = i
                        break
                
                # 找到 end_frame 对应的索引
                for i, fid in enumerate(frame_ids):
                    if fid > end_frame:
                        seg_end_idx = i
                        break
                
                # 确保索引在有效范围内
                seg_start_idx = max(0, seg_start_idx)
                seg_end_idx = min(T, seg_end_idx)
            
            seg_T = seg_end_idx - seg_start_idx
            print(f"    Segment {seg_idx}: instruction frames {start_frame}-{end_frame} -> MANO indices {seg_start_idx}-{seg_end_idx} ({seg_T} frames)")
            
            if seg_T <= 1:
                print(f"    Skip segment {seg_idx}: insufficient frames ({seg_T})")
                continue

            # 提取分段数据
            seg_state_hand = state_hand[seg_start_idx:seg_end_idx]
            seg_state_wrist = state_wrist[seg_start_idx:seg_end_idx]
            seg_state_shape = state_shape[seg_start_idx:seg_end_idx]
            seg_cam_extr = cam_extr_flat[seg_start_idx:seg_end_idx]
            seg_cam_intr = cam_intr_flat[seg_start_idx:seg_end_idx]
            seg_images = images[seg_start_idx:seg_end_idx]

            # time-shift（丢弃最后一帧作为 action 的对齐）
            eff_T = seg_T - 1
            if eff_T <= 0:
                continue

            state_hand_eff = seg_state_hand[:-1]
            state_wrist_eff = seg_state_wrist[:-1]
            state_shape_eff = seg_state_shape[:-1]
            action_hand_eff = seg_state_hand[1:]
            action_wrist_eff = seg_state_wrist[1:]
            action_shape_eff = seg_state_shape[1:]
            cam_extr_eff = seg_cam_extr[:-1]
            cam_intr_eff = seg_cam_intr[:-1]
            image_eff = seg_images[:-1]

            # 追加写入帧数据（包括instruction）
            n = state_hand_ds.shape[0]
            state_hand_ds.resize((n + eff_T, hand_dim))
            state_wrist_ds.resize((n + eff_T, 18))
            state_shape_ds.resize((n + eff_T, 20))
            action_hand_ds.resize((n + eff_T, hand_dim))
            action_wrist_ds.resize((n + eff_T, 18))
            action_shape_ds.resize((n + eff_T, 20))
            instruction_ds.resize((n + eff_T, 5))
            instruction_num_ds.resize((n + eff_T,))
            presence_ds.resize((n + eff_T,))
            camera_extrinsic_ds.resize((n + eff_T, 16))
            camera_intrinsic_ds.resize((n + eff_T, 4))
            image_ds.resize((n + eff_T, img_size, img_size, 3))

            state_hand_ds[n:n+eff_T] = state_hand_eff
            state_wrist_ds[n:n+eff_T] = state_wrist_eff
            state_shape_ds[n:n+eff_T] = state_shape_eff
            action_hand_ds[n:n+eff_T] = action_hand_eff
            action_wrist_ds[n:n+eff_T] = action_wrist_eff
            action_shape_ds[n:n+eff_T] = action_shape_eff
            camera_extrinsic_ds[n:n+eff_T] = cam_extr_eff
            camera_intrinsic_ds[n:n+eff_T] = cam_intr_eff
            image_ds[n:n+eff_T] = image_eff
            
            # 解析手部存在性
            presence_code = parse_hand_presence_from_program_info(dataset_root, ep_name, start_frame, end_frame)
            
            # 为每一帧重复instruction和presence
            padded_instructions = [instruction_text] + [""] * 4  # 每个segment只有一条instruction
            for i in range(eff_T):
                instruction_ds[n + i] = padded_instructions
                instruction_num_ds[n + i] = 1
                presence_ds[n + i] = presence_code

            # meta：每个指令分段作为一个子 episode
            end_index = n + eff_T
            episode_ends.append(int(end_index))
            
            sub_episode_name = f"{ep_name}_seg{seg_idx:02d}"
            episode_names.append(sub_episode_name)
            
            # 显示 presence code 信息
            presence_names = {0: 'none', 1: 'left_only', 2: 'right_only', 3: 'both_hands'}
            presence_name = presence_names.get(presence_code, f'unknown_{presence_code}')
            print(f"    Presence: {presence_name} (code {presence_code})")
            
            # instruction数据已经在处理每个segment时写入，无需额外存储
            
            total_frames += int(eff_T)
            total_episodes += 1
            print(f"    Sub-episode {total_episodes}: {sub_episode_name} ({eff_T} frames) - {instruction_text}")

    # instruction数据已经在处理每个segment时写入，无需额外处理

    # 写 meta
    meta_grp.create_dataset("episode_ends", data=np.array(episode_ends, dtype=np.int64), dtype=np.int64, overwrite=True)
    meta_grp.create_dataset("episode_names", data=np.array(episode_names, dtype=f"U{max(len(name) for name in episode_names) if episode_names else 64}"), overwrite=True)
    root.attrs["n_episodes"] = int(total_episodes)
    root.attrs["n_frames"] = int(total_frames)

    # presence现在是frame级别的，无需episode级别的统计

    print(f"\nDone. Sub-episodes: {total_episodes}, Total frames: {total_frames}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Build OakInk2 Zarr dataset')
    parser.add_argument('--data_root', type=str, required=True,
                        help='OakInk2 dataset root directory')
    parser.add_argument('--mano_dir', type=str, required=True,
                        help='Directory containing processed MANO data (.npz files)')
    parser.add_argument('--output', type=str, required=True,
                        help='Output Zarr dataset path')
    parser.add_argument('--use_pca', action='store_true',
                        help='Use 15-dim PCA MANO data')
    parser.add_argument('--use_full_pose', action='store_true',
                        help='Use 45-dim PCA MANO data')
    parser.add_argument('--img_size', type=int, default=384,
                        help='Target image size (default: 384)')
    parser.add_argument('--split_file', type=str, default="/home/guantianrui/OakInk2/my-oakink2/oakink2_split.json",
                        help='Path to dataset split JSON file (optional)')
    parser.add_argument('--split_type', type=str, choices=['train', 'test_unseen_scene', 'test_unseen_task', 'test_seen'], default=None,
                        help='Split type to use (train or test, required if split_file is provided)')
    
    args = parser.parse_args()

    # 处理参数冲突
    if args.use_pca and args.use_full_pose:
        print("Error: Cannot use both --use_pca and --use_full_pose")
        return
    
    # 验证分割参数
    if args.split_file and not args.split_type:
        print("Error: --split_type must be specified when --split_file is provided")
        return
    if args.split_type and not args.split_file:
        print("Error: --split_file must be specified when --split_type is provided")
        return
    
    # 默认使用 PCA
    use_pca = True
    if args.use_full_pose:
        use_pca = False
    elif args.use_pca:
        use_pca = True
    
    print(f"Data root: {args.data_root}")
    print(f"MANO data directory: {args.mano_dir}")
    print(f"Output path: {args.output}")
    print(f"Use PCA: {use_pca}")
    print(f"Image size: {args.img_size}")
    if args.split_file:
        print(f"Split file: {args.split_file}")
        print(f"Split type: {args.split_type}")
    
    # 构建 Zarr 数据集
    build_oakink2_zarr(
        dataset_root=args.data_root,
        mano_dir=args.mano_dir,
        output_path=args.output,
        use_pca=use_pca,
        img_size=args.img_size,
        split_file=args.split_file,
        split_type=args.split_type
    )

if __name__ == "__main__":
    main() 