#!/usr/bin/env python3
"""
构建 EgoDex Zarr 数据集

数据格式:
- data/state/hand: [S,30/90] - 当前帧手部姿态参数 (PCA 15*2 或 full 45*2)
- data/state/wrist: [S,18] - 当前帧手腕姿态 (位移3*2 + 旋转6*2)
- data/state/shape: [S,20] - 当前帧手部形状参数 (10*2, 全零)
- data/action/hand: [S,30/90] - 下一帧手部姿态参数
- data/action/wrist: [S,18] - 下一帧手腕姿态
- data/action/shape: [S,20] - 下一帧手部形状参数 (全零)
- data/instruction: [S,5] - 每帧最多5条指令 (从episode重复)
- data/instruction_num: [S] - 每帧实际指令数量
- data/extrinsic: [S,16] - 相机外参矩阵 (world->camera)
- data/intrinsic: [S,4] - 相机内参 (fx, fy, cx, cy)
- data/image: [S,384,384,3] - RGB帧
- data/presence: [S] - 手部存在编码 (0=无, 1=左, 2=右, 3=双手)
- meta/episode_ends: [E] - 每个episode的累积帧数
- meta/episode_names: [E] - episode名称

其中 S = 所有episodes的总帧数, E = 总episode数
"""
import os
import sys
import json
import argparse
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import zarr
import cv2
import h5py

FPS = 30
IMG_SIZE = 384
INSTRUCTION_MAX_CHARS = 512

def axis_angle_to_rotmat(axis_angle: np.ndarray) -> np.ndarray:
    """将轴角表示转换为旋转矩阵"""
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


def rotmat_to_rot6(R: np.ndarray) -> np.ndarray:
    """将旋转矩阵转换为6D旋转表示"""
    R = np.asarray(R, dtype=np.float32)
    return np.concatenate([R[:, 0], R[:, 1]], axis=0).astype(np.float32)


def forward_fill_rows(a: np.ndarray) -> np.ndarray:
    """前向填充零值行"""
    if a is None or a.size == 0:
        return a
    out = a.copy()
    last = out[0]
    for i in range(out.shape[0]):
        if i > 0 and np.allclose(out[i], 0):
            out[i] = last
        else:
            last = out[i]
    return out


def list_task_dirs(data_root: str) -> List[Tuple[str, str]]:
    """列出所有任务目录"""
    task_dirs = []
    
    # 遍历part1-part5和extra目录
    for part_name in ['part1', 'part2', 'part3', 'part4', 'part5', 'extra']:
        part_dir = os.path.join(data_root, part_name)
        if not os.path.isdir(part_dir):
            continue
            
        for task_name in sorted(os.listdir(part_dir)):
            task_path = os.path.join(part_dir, task_name)
            if os.path.isdir(task_path):
                task_dirs.append((part_name, task_name))
                
    return task_dirs


def load_egodex_split_file(split_file_path: str) -> dict:
    """加载 egodex 数据集分割文件
    
    Args:
        split_file_path: 分割文件路径 (JSON格式)
        
    Returns:
        split_dict: 包含 'train' 和 'test_unseen_task' 和 'test_seen' 键的字典，值为包含 part/task/episode_id 的字典列表
    """
    if not os.path.isfile(split_file_path):
        raise FileNotFoundError(f"Split file not found: {split_file_path}")
    
    with open(split_file_path, 'r', encoding='utf-8') as f:
        split_dict = json.load(f)
    
    if 'train' not in split_dict or 'test_unseen_task' not in split_dict or 'test_seen' not in split_dict:
        raise ValueError("Split file must contain 'train' and 'test_unseen_task' and 'test_seen' keys")
    
    print(f"加载 egodex 分割文件: {len(split_dict['train'])} 个训练 episodes, {len(split_dict['test_unseen_task'])} 个测试 unseen task episodes, {len(split_dict['test_seen'])} 个测试 seen task episodes")
    return split_dict


def load_clean_episodes(clean_episodes_json: str) -> List[Dict[str, Any]]:
    """从JSON文件加载干净的episodes列表"""
    import json
    
    if not os.path.exists(clean_episodes_json):
        raise FileNotFoundError(f"找不到干净episodes文件: {clean_episodes_json}")
    
    with open(clean_episodes_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    episodes = data.get('episodes', [])
    metadata = data.get('metadata', {})
    
    print(f"从 {clean_episodes_json} 加载了 {len(episodes)} 个干净episodes")
    
    return episodes


def load_video_files(task_dir: str) -> List[str]:
    """加载任务目录下的所有视频文件"""
    video_files = []
    for fname in sorted(os.listdir(task_dir)):
        if fname.endswith('.mp4') and os.path.isfile(os.path.join(task_dir, fname)):
            video_files.append(fname[:-4])  # 去掉.mp4后缀
    return video_files


def _scale_intrinsics(intrinsics: np.ndarray, original_size: Tuple[int, int], target_size: Tuple[int, int]) -> np.ndarray:
    """缩放相机内参以匹配图像尺寸变化
    
    Args:
        intrinsics: [T, 9] 内参矩阵 (fx, 0, cx, 0, fy, cy, 0, 0, 1)
        original_size: (width, height) 原始图像尺寸
        target_size: (width, height) 目标图像尺寸
    
    Returns:
        scaled_intrinsics: [T, 9] 缩放后的内参矩阵
    """
    if intrinsics.size == 0:
        return intrinsics
    
    original_width, original_height = original_size
    target_width, target_height = target_size
    
    # 计算缩放比例
    scale_x = target_width / original_width
    scale_y = target_height / original_height
    
    scaled_intrinsics = intrinsics.copy()
    
    # 缩放内参: fx, fy, cx, cy
    scaled_intrinsics[:, 0] *= scale_x  # fx
    scaled_intrinsics[:, 2] *= scale_x  # cx  
    scaled_intrinsics[:, 4] *= scale_y  # fy
    scaled_intrinsics[:, 5] *= scale_y  # cy
    
    return scaled_intrinsics


def _read_intrinsics_from_hdf5(f: h5py.File, T: int, original_size: Tuple[int, int] = None) -> np.ndarray:
    def to_flat9(K: np.ndarray) -> np.ndarray:
        K = np.asarray(K, dtype=np.float32)
        if K.shape == (3, 3):
            return K.reshape(9)
        raise ValueError(f"K must be 3x3, got {K.shape}")

    def build_K_from_fx_fy_cx_cy(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
        K = np.array([[fx, 0.0, cx],
                      [0.0, fy, cy],
                      [0.0, 0.0, 1.0]], dtype=np.float32)
        return K.reshape(9)

    # Try matrix forms
    candidate_paths = [
        ('camera', 'intrinsic'),
    ]
    for grp, key in candidate_paths:
        if grp in f and key in f[grp]:
            arr = f[grp][key][:]
            # print(f[grp][key])
            if arr.ndim == 2 and arr.shape == (3, 3):
                flat = np.tile(arr.reshape(1, 9), (T, 1))
                if original_size is not None:
                    flat = _scale_intrinsics(flat, original_size, (IMG_SIZE, IMG_SIZE))
                return flat.astype(np.float32)
            if arr.ndim == 3 and arr.shape[1:] == (3, 3):
                # If length mismatches T, align by tiling/clipping
                t_src = arr.shape[0]
                if t_src == T:
                    flat = arr.reshape(T, 9).astype(np.float32)
                    if original_size is not None:
                        flat = _scale_intrinsics(flat, original_size, (IMG_SIZE, IMG_SIZE))
                    return flat
                if t_src > 0:
                    out = np.zeros((T, 9), dtype=np.float32)
                    if t_src >= T:
                        out[:] = arr[:T].reshape(T, 9)
                    else:
                        reps = int(np.ceil(T / t_src))
                        tmp = np.tile(arr, (reps, 1, 1))[:T]
                        out[:] = tmp.reshape(T, 9)
                    if original_size is not None:
                        out = _scale_intrinsics(out, original_size, (IMG_SIZE, IMG_SIZE))
                    return out
    # Try scalar params
    def get_scalar(path: str) -> Optional[float]:
        parts = path.split('/')
        try:
            if len(parts) == 2:
                g, k = parts
                if g in f and k in f[g]:
                    v = f[g][k][()]
                    return float(np.asarray(v).reshape(()))
            elif len(parts) == 1:
                if parts[0] in f:
                    v = f[parts[0]][()]
                    return float(np.asarray(v).reshape(()))
        except Exception:
            return None
        return None
    for prefixes in [("intrinsics/", ''), ('', '')]:
        fx = get_scalar(prefixes[0] + 'fx')
        fy = get_scalar(prefixes[0] + 'fy')
        cx = get_scalar(prefixes[0] + 'cx')
        cy = get_scalar(prefixes[0] + 'cy')
        if fx is not None and fy is not None and cx is not None and cy is not None:
            flat = np.tile(build_K_from_fx_fy_cx_cy(fx, fy, cx, cy).reshape(1, 9), (T, 1))
            if original_size is not None:
                flat = _scale_intrinsics(flat, original_size, (IMG_SIZE, IMG_SIZE))
            return flat.astype(np.float32)
    # Fallback zeros
    fallback_intrinsics = None
    
    # 如果有原始尺寸信息，应用缩放调整
    if original_size is not None and fallback_intrinsics is not None:
        return _scale_intrinsics(fallback_intrinsics, original_size, (IMG_SIZE, IMG_SIZE))
    return fallback_intrinsics


def get_hand_confidence(hdf5_path: str, hand_name: str, T: int) -> Optional[np.ndarray]:
    """从HDF5文件中读取手部关节置信度数据
    
    Args:
        hdf5_path: HDF5文件路径
        hand_name: 'leftHand' 或 'rightHand'
        T: 时间步数
        
    Returns:
        confidence: [T, num_joints] 置信度数组，如果没有数据则返回None
    """
    if not os.path.isfile(hdf5_path):
        return None
        
    try:
        with h5py.File(hdf5_path, 'r') as f:
            if 'confidences' not in f:
                return None
            
            confidences_group = f['confidences']
            
            # 定义手部关节名称映射（与MANO关节顺序对应）
            if hand_name == 'leftHand':
                joint_names = [
                    'leftHand',  # 0: Wrist
                    # Thumb (1-4)
                    'leftThumbKnuckle',           # 1: Thumb CMC
                    'leftThumbIntermediateBase',  # 2: Thumb MCP
                    'leftThumbIntermediateTip',   # 3: Thumb IP
                    'leftThumbTip',               # 4: Thumb Tip
                    # Index (5-8)
                    'leftIndexFingerKnuckle',           # 5: Index MCP
                    'leftIndexFingerIntermediateBase',  # 6: Index PIP
                    'leftIndexFingerIntermediateTip',   # 7: Index DIP
                    'leftIndexFingerTip',               # 8: Index Tip
                    # Middle (9-12)
                    'leftMiddleFingerKnuckle',          # 9: Middle MCP
                    'leftMiddleFingerIntermediateBase', # 10: Middle PIP
                    'leftMiddleFingerIntermediateTip',  # 11: Middle DIP
                    'leftMiddleFingerTip',              # 12: Middle Tip
                    # Ring (13-16)
                    'leftRingFingerKnuckle',           # 13: Ring MCP
                    'leftRingFingerIntermediateBase',  # 14: Ring PIP
                    'leftRingFingerIntermediateTip',   # 15: Ring DIP
                    'leftRingFingerTip',               # 16: Ring Tip
                    # Little (17-20)
                    'leftLittleFingerKnuckle',         # 17: Little MCP
                    'leftLittleFingerIntermediateBase', # 18: Little PIP
                    'leftLittleFingerIntermediateTip',  # 19: Little DIP
                    'leftLittleFingerTip',              # 20: Little Tip
                ]
            elif hand_name == 'rightHand':
                joint_names = [
                    'rightHand',  # 0: Wrist
                    # Thumb (1-4)
                    'rightThumbKnuckle',           # 1: Thumb CMC
                    'rightThumbIntermediateBase',  # 2: Thumb MCP
                    'rightThumbIntermediateTip',   # 3: Thumb IP
                    'rightThumbTip',               # 4: Thumb Tip
                    # Index (5-8)
                    'rightIndexFingerKnuckle',           # 5: Index MCP
                    'rightIndexFingerIntermediateBase',  # 6: Index PIP
                    'rightIndexFingerIntermediateTip',   # 7: Index DIP
                    'rightIndexFingerTip',               # 8: Index Tip
                    # Middle (9-12)
                    'rightMiddleFingerKnuckle',          # 9: Middle MCP
                    'rightMiddleFingerIntermediateBase', # 10: Middle PIP
                    'rightMiddleFingerIntermediateTip',  # 11: Middle DIP
                    'rightMiddleFingerTip',              # 12: Middle Tip
                    # Ring (13-16)
                    'rightRingFingerKnuckle',           # 13: Ring MCP
                    'rightRingFingerIntermediateBase',  # 14: Ring PIP
                    'rightRingFingerIntermediateTip',   # 15: Ring DIP
                    'rightRingFingerTip',               # 16: Ring Tip
                    # Little (17-20)
                    'rightLittleFingerKnuckle',         # 17: Little MCP
                    'rightLittleFingerIntermediateBase', # 18: Little PIP
                    'rightLittleFingerIntermediateTip',  # 19: Little DIP
                    'rightLittleFingerTip',              # 20: Little Tip
                ]
            else:
                return None
            
            # 收集所有关节的置信度数据
            joint_confidences = []
            for joint_name in joint_names:
                if joint_name in confidences_group:
                    confidence_data = confidences_group[joint_name][:]  # [T]
                    
                    # 确保数据长度匹配
                    if confidence_data.shape[0] != T:
                        if confidence_data.shape[0] > T:
                            confidence_data = confidence_data[:T]
                        else:
                            # 如果数据不够长，用最后一帧填充
                            pad_length = T - confidence_data.shape[0]
                            if confidence_data.shape[0] > 0:
                                last_value = confidence_data[-1]
                                confidence_data = np.concatenate([
                                    confidence_data, 
                                    np.full(pad_length, last_value)
                                ])
                            else:
                                confidence_data = np.zeros(T)
                    
                    joint_confidences.append(confidence_data)
                else:
                    # 如果某个关节没有置信度数据，用0填充
                    joint_confidences.append(np.zeros(T))
            
            if len(joint_confidences) == 0:
                return None
            
            # 转换为 [T, num_joints] 格式
            confidence_matrix = np.stack(joint_confidences, axis=1).astype(np.float32)
            return confidence_matrix
                
    except Exception as e:
        print(f"    读取置信度数据时出错 {hdf5_path}: {e}")
        return None


def load_hdf5_data(hdf5_path: str, original_size: Tuple[int, int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从HDF5文件加载手部变换、相机外参及内参数据
    返回: hand_transforms [T,32], camera_extr [T,16], camera_intr [T,9]
    
    注意：相机外参从world2cam转换为cam2world格式
    """
    if not os.path.isfile(hdf5_path):
        return (
            np.zeros((0, 32), dtype=np.float32),
            np.zeros((0, 16), dtype=np.float32),
            np.zeros((0, 9), dtype=np.float32),
        )
    try:
        with h5py.File(hdf5_path, 'r') as f:
            left_hand_transforms = f['transforms/leftHand'][:] if 'transforms' in f and 'leftHand' in f['transforms'] else None
            right_hand_transforms = f['transforms/rightHand'][:] if 'transforms' in f and 'rightHand' in f['transforms'] else None
            camera_transforms = f['transforms/camera'][:] if 'transforms' in f and 'camera' in f['transforms'] else None
            if left_hand_transforms is None or right_hand_transforms is None or camera_transforms is None:
                return (
                    np.zeros((0, 32), dtype=np.float32),
                    np.zeros((0, 16), dtype=np.float32),
                    np.zeros((0, 9), dtype=np.float32),
                )
            T = left_hand_transforms.shape[0]
            left_hand_flat = left_hand_transforms.reshape(T, 16)
            right_hand_flat = right_hand_transforms.reshape(T, 16)
            
            camera_flat = np.zeros_like(camera_transforms.reshape(T, 16))
            for i in range(T):
                world2cam = camera_transforms[i].reshape(4, 4)  # [4, 4] world2cam matrix
                try:
                    cam2world = np.linalg.inv(world2cam)  # Convert to cam2world
                    camera_flat[i] = cam2world.flatten()
                except np.linalg.LinAlgError:
                    raise ValueError(f"相机外参转换失败: {world2cam}")
            
            hand_transforms = np.concatenate([left_hand_flat, right_hand_flat], axis=1).astype(np.float32)

            # Intrinsics
            camera_intr = _read_intrinsics_from_hdf5(f, T, original_size)  # [T,9]
            return hand_transforms, camera_flat.astype(np.float32), camera_intr.astype(np.float32)
    except Exception as e:
        print(f"加载HDF5文件时出错 {hdf5_path}: {e}")
        return (
            np.zeros((0, 32), dtype=np.float32),
            np.zeros((0, 16), dtype=np.float32),
            np.zeros((0, 9), dtype=np.float32),
        )


def load_mano_data(mano_path: str, use_full_pose: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从MANO .npy文件加载手部姿态数据，全局旋转转换为6D表示
    
    Args:
        mano_path: MANO数据文件路径
        use_full_pose: 如果为True，加载45维full pose；否则加载15维PCA系数
        
    Returns:
        pose: 15维PCA系数或45维full pose
        rot6: 6维全局旋转表示
        t3: 3维平移向量
    """
    if not os.path.isfile(mano_path):
        pose_dim = 45 if use_full_pose else 15
        return np.zeros((0, pose_dim), dtype=np.float32), np.zeros((0, 6), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)
    
    try:
        data = np.load(mano_path, allow_pickle=True).item()
        
        # 根据use_full_pose选择加载的数据
        if use_full_pose:
            # 尝试加载full_pose，如果不存在则回退到pose_coeff
            if 'full_pose' in data:
                pose = np.asarray(data['full_pose'], dtype=np.float32)
            else:
                # 如果没有full_pose，使用pose_coeff并填充零
                pose_coeff = np.asarray(data.get('pose_coeff', np.zeros((0, 15), dtype=np.float32)), dtype=np.float32)
                if pose_coeff.shape[0] > 0:
                    # 将15维扩展到45维（填充零）
                    pose = np.zeros((pose_coeff.shape[0], 45), dtype=np.float32)
                    pose[:, :15] = pose_coeff
                else:
                    pose = np.zeros((0, 45), dtype=np.float32)
        else:
            pose = np.asarray(data.get('pose_coeff', np.zeros((0, 15), dtype=np.float32)), dtype=np.float32)
            
        aa3 = np.asarray(data.get('global_rot', np.zeros((0, 3), dtype=np.float32)), dtype=np.float32)
        t3 = np.asarray(data.get('trans', np.zeros((0, 3), dtype=np.float32)), dtype=np.float32)
        
        # Convert axis-angle to 6D rotation representation
        if aa3.size > 0:
            T = aa3.shape[0]
            rot6 = np.zeros((T, 6), dtype=np.float32)
            for i in range(T):
                rotmat = axis_angle_to_rotmat(aa3[i])
                rot6[i] = rotmat_to_rot6(rotmat)
        else:
            rot6 = np.zeros((0, 6), dtype=np.float32)
            
        return pose, rot6, t3
    except Exception as e:
        print(f"加载MANO文件时出错 {mano_path}: {e}")
        return np.zeros((0, 15), dtype=np.float32), np.zeros((0, 6), dtype=np.float32), np.zeros((0, 3), dtype=np.float32)


def decode_video_frames(video_path: str, start_idx: int, end_idx: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    """解码视频帧，返回帧数据和原始视频尺寸"""
    if not os.path.isfile(video_path):
        target_len = max(0, end_idx - start_idx)
        return np.zeros((target_len, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8), (IMG_SIZE, IMG_SIZE)

    target_len = max(0, end_idx - start_idx)
    if target_len == 0:
        return np.zeros((0, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8), (IMG_SIZE, IMG_SIZE)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return np.zeros((target_len, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8), (IMG_SIZE, IMG_SIZE)
    
    # 获取原始视频尺寸
    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    original_size = (original_width, original_height)
    
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_idx))
    except Exception:
        pass
    
    frames: List[np.ndarray] = []
    for _ in range(target_len):
        ret, frame = cap.read()
        if not ret or frame is None:
            frames.append(np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8))
            continue
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        frames.append(np.clip(img, 0, 255).astype(np.uint8))
    
    cap.release()
    return np.stack(frames, axis=0), original_size



def extract_wrist_from_mano(left_rot6: np.ndarray, left_t3: np.ndarray, right_rot6: np.ndarray, right_t3: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """从MANO数据直接构建手腕旋转和位移数据"""
    # 获取最大长度
    T = max(left_rot6.shape[0] if left_rot6.size > 0 else 0,
            right_rot6.shape[0] if right_rot6.size > 0 else 0,
            left_t3.shape[0] if left_t3.size > 0 else 0,
            right_t3.shape[0] if right_t3.size > 0 else 0)
    
    if T == 0:
        return np.zeros((0, 12), dtype=np.float32), np.zeros((0, 6), dtype=np.float32)
    
    # 对齐数据长度
    def pad_to_length(arr: np.ndarray, target_len: int, dim: int) -> np.ndarray:
        if arr.size == 0:
            return np.zeros((target_len, dim), dtype=np.float32)
        arr = arr.astype(np.float32)
        if arr.shape[0] < target_len:
            pad = np.zeros((target_len - arr.shape[0], arr.shape[1]), dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=0)
        elif arr.shape[0] > target_len:
            arr = arr[:target_len]
        return arr
    
    left_rot6_aligned = pad_to_length(left_rot6, T, 6)
    left_t3_aligned = pad_to_length(left_t3, T, 3)
    right_rot6_aligned = pad_to_length(right_rot6, T, 6)
    right_t3_aligned = pad_to_length(right_t3, T, 3)
    
    # 合并左右手数据: [T, 12] 旋转, [T, 6] 位移
    rot6_combined = np.concatenate([left_rot6_aligned, right_rot6_aligned], axis=1)
    t3_combined = np.concatenate([left_t3_aligned, right_t3_aligned], axis=1)
    
    return rot6_combined, t3_combined


def generate_instruction_for_task(task_name: str, T: int, hdf5_path: str = None) -> Tuple[np.ndarray, np.ndarray]:
    """为任务生成指令序列
    
    Returns:
        Tuple[np.ndarray, np.ndarray]: (instructions, instruction_nums)
        - instructions: [T, 5] array of instructions (up to 5 per frame)
        - instruction_nums: [T] array of actual instruction counts per frame
    """
    instruction = task_name.replace('_', ' ')  # 默认回退指令
    
    # 尝试从HDF5文件属性中读取语言描述
    if hdf5_path and os.path.isfile(hdf5_path):
        try:
            with h5py.File(hdf5_path, 'r') as f:
                
                llm_description = ""
                 # First check which_llm_description to decide which field to use
                which_llm_description = None
                if 'which_llm_description' in f.attrs:
                    which_data = f.attrs['which_llm_description']
                    if isinstance(which_data, bytes):
                        which_llm_description = which_data.decode('utf-8')
                    else:
                        which_llm_description = str(which_data)
                
                # Use the appropriate description field based on which_llm_description
                if which_llm_description == "2" and 'llm_description2' in f.attrs:
                    desc_data = f.attrs['llm_description2']
                    if isinstance(desc_data, bytes):
                        llm_description = desc_data.decode('utf-8')
                    else:
                        llm_description = str(desc_data)
                        
                elif 'llm_description' in f.attrs:
                    desc_data = f.attrs['llm_description']
                    if isinstance(desc_data, bytes):
                        llm_description = desc_data.decode('utf-8')
                    else:
                        llm_description = str(desc_data)
                
                # Check for alternative description fields
                if not llm_description and 'llm_description2' in f.attrs:
                    desc_data = f.attrs['llm_description2']
                    if isinstance(desc_data, bytes):
                        llm_description = desc_data.decode('utf-8')
                    else:
                        llm_description = str(desc_data)
                
                # 如果成功获取到描述，使用它作为指令
                if llm_description and llm_description.strip():
                    instruction = llm_description.strip()
                    print(f"    使用LLM描述: {instruction[:50]}...")
                else:
                    print(f"    未找到LLM描述，使用任务名: {instruction}")
                    
        except Exception as e:
            print(f"    读取LLM描述时出错 {hdf5_path}: {e}，使用任务名作为回退")
    
    # 截断到最大字符数
    instruction = instruction[:INSTRUCTION_MAX_CHARS]
    
    # 创建新格式的instruction数组 [T, 5]
    instructions = np.empty((T, 5), dtype=f'<U{INSTRUCTION_MAX_CHARS}')
    instructions[:, 0] = instruction  # 第一列填入主要指令
    instructions[:, 1:] = ""  # 其余列填空字符串
    
    # 创建instruction_num数组 [T]，每帧都有1条指令
    instruction_nums = np.ones(T, dtype=np.int8)
    
    return instructions, instruction_nums


def build_egodex_zarr(data_root: str, output_zarr: str, use_full_pose: bool = False, clean_episodes_json: str = None, split_file: str = None, split_type: str = None):
    """构建EgoDex Zarr数据集
    
    Args:
        data_root: EgoDex数据根目录
        output_zarr: 输出Zarr文件路径
        use_full_pose: 如果为True，使用45维full pose；否则使用15维PCA系数
        clean_episodes_json: 干净episodes的JSON文件路径，如果提供则只处理这些episodes
        split_file: 分割文件路径（可选）
        split_type: 分割类型 ('train' 或 'test_unseen_task' 或 'test_seen'，当提供 split_file 时必须指定）
    """
    print(f"开始构建egodex Zarr数据集")
    print(f"数据根目录: {data_root}")
    print(f"输出路径: {output_zarr}")
    print(f"使用full pose: {use_full_pose}")
    if clean_episodes_json:
        print(f"使用干净episodes文件: {clean_episodes_json}")
    
    # 加载分割文件（如果提供）
    split_episodes = None
    if split_file:
        if not split_type:
            raise ValueError("split_type must be specified when split_file is provided")
        if split_type not in ['train', 'test_unseen_task', 'test_seen']:
            raise ValueError("split_type must be either 'train' or 'test_unseen_task' or 'test_seen'")
        
        split_dict = load_egodex_split_file(split_file)
        split_episodes = split_dict[split_type]
        print(f"使用 {split_type} 分割，包含 {len(split_episodes)} 个 episodes")
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_zarr), exist_ok=True)
    store = zarr.DirectoryStore(output_zarr)
    root = zarr.group(store=store, overwrite=True)

    data_grp = root.create_group('data')
    meta_grp = root.create_group('meta')

    state_grp = data_grp.create_group('state')
    action_grp = data_grp.create_group('action')

    # 创建数据集 - 根据use_full_pose调整hand数据集的维度
    hand_dim = 90 if use_full_pose else 30  # 45*2 for full pose, 15*2 for PCA
    state_hand_ds = state_grp.create_dataset('hand', shape=(0, hand_dim), chunks=(65536, hand_dim), dtype=np.float32, overwrite=True, maxshape=(None, hand_dim))
    state_wrist_ds = state_grp.create_dataset('wrist', shape=(0, 18), chunks=(65536, 18), dtype=np.float32, overwrite=True, maxshape=(None, 18))
    state_shape_ds = state_grp.create_dataset('shape', shape=(0, 20), chunks=(65536, 20), dtype=np.float32, overwrite=True, maxshape=(None, 20))
    action_hand_ds = action_grp.create_dataset('hand', shape=(0, hand_dim), chunks=(65536, hand_dim), dtype=np.float32, overwrite=True, maxshape=(None, hand_dim))
    action_wrist_ds = action_grp.create_dataset('wrist', shape=(0, 18), chunks=(65536, 18), dtype=np.float32, overwrite=True, maxshape=(None, 18))
    action_shape_ds = action_grp.create_dataset('shape', shape=(0, 20), chunks=(65536, 20), dtype=np.float32, overwrite=True, maxshape=(None, 20))
    instruction_ds = data_grp.create_dataset('instruction', shape=(0, 5), chunks=(65536, 5), dtype=f"U{INSTRUCTION_MAX_CHARS}", overwrite=True, maxshape=(None, 5))
    instruction_num_ds = data_grp.create_dataset('instruction_num', shape=(0,), chunks=(65536,), dtype=np.int8, overwrite=True, maxshape=(None,))
    presence_ds = data_grp.create_dataset('presence', shape=(0,), chunks=(65536,), dtype=np.int8, overwrite=True, maxshape=(None,))
    image_ds = data_grp.create_dataset('image', shape=(0, IMG_SIZE, IMG_SIZE, 3), chunks=(64, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8, overwrite=True, maxshape=(None, IMG_SIZE, IMG_SIZE, 3))
    extrinsic_ds = data_grp.create_dataset('extrinsic', shape=(0, 16), chunks=(65536, 16), dtype=np.float32, overwrite=True, maxshape=(None, 16))
    intrinsic_ds = data_grp.create_dataset('intrinsic', shape=(0, 4), chunks=(65536, 4), dtype=np.float32, overwrite=True, maxshape=(None, 4))

    episode_ends: List[int] = []
    episode_names: List[str] = []
    total_frames = 0
    total_episodes = 0
    tot = 0

    # 根据是否提供clean_episodes_json来决定处理方式
    if clean_episodes_json:
        # 从JSON文件加载干净的episodes
        episodes_to_process = load_clean_episodes(clean_episodes_json)
        print(f"将处理 {len(episodes_to_process)} 个干净episodes")
    else:
        # 原有的扫描目录方式
        task_dirs = list_task_dirs(data_root)
        print(f"找到 {len(task_dirs)} 个任务目录")
        episodes_to_process = []
        
        for part_name, task_name in task_dirs:
            print(f"处理任务: {part_name}/{task_name}")
            
            task_dir = os.path.join(data_root, part_name, task_name)
            video_files = load_video_files(task_dir)
            print(f"  找到 {len(video_files)} 个视频文件")
            
            for video_id in video_files:
                episodes_to_process.append({
                    'episode_id': video_id,
                    'part': part_name,
                    'task': task_name
                })
    
    # 处理所有episodes
    for i, episode_info in enumerate(episodes_to_process):
        episode_id = episode_info['episode_id']
        part_name = episode_info['part']  
        task_name = episode_info['task']
        video_id = episode_id
        
        # 应用分割过滤（如果指定）
        if split_episodes is not None:
            # 创建当前 episode 的唯一标识符
            current_episode = {
                'part': part_name,
                'task': task_name,
                'episode_id': str(episode_id)
            }
            
            # 检查当前 episode 是否在分割列表中
            found_in_split = False
            for split_ep in split_episodes:
                if (split_ep['part'] == current_episode['part'] and 
                    split_ep['task'] == current_episode['task'] and 
                    str(split_ep['episode_id']) == current_episode['episode_id']):
                    found_in_split = True
                    break
            
            if not found_in_split:
                continue  # 跳过不在当前分割中的 episode
        
        if clean_episodes_json:
            print(f"处理episode [{i+1}/{len(episodes_to_process)}]: {part_name}/{task_name}/{episode_id}")
        
        # 构造文件路径
        task_dir = os.path.join(data_root, part_name, task_name)
        mano_left_dir = os.path.join(data_root, 'mano', 'left_hand', part_name, task_name)
        mano_right_dir = os.path.join(data_root, 'mano', 'right_hand', part_name, task_name)
        
        # 加载数据
        hdf5_path = os.path.join(task_dir, f"{video_id}.hdf5")
        video_path = os.path.join(task_dir, f"{video_id}.mp4")
        mano_left_path = os.path.join(mano_left_dir, f"{video_id}.npy")
        mano_right_path = os.path.join(mano_right_dir, f"{video_id}.npy")
        
        # 先加载HDF5数据获取时间长度
        hand_transforms, camera_extr, camera_intr_temp = load_hdf5_data(hdf5_path)
        if hand_transforms.shape[0] == 0:
            print(f"    跳过 {video_id}: 无HDF5数据")
            continue
            
        T = hand_transforms.shape[0]
        
        # 解码视频帧以获取原始尺寸
        temp_frames, original_size = decode_video_frames(video_path, 0, min(1, T))
        
        # 重新加载内参数据，应用图像缩放
        _, _, camera_intr = load_hdf5_data(hdf5_path, original_size)
        
        # 加载MANO数据
        L_pose, L_rot6, L_t3 = load_mano_data(mano_left_path, use_full_pose)
        R_pose, R_rot6, R_t3 = load_mano_data(mano_right_path, use_full_pose)
        
        # 对齐数据长度
        max_T = max(hand_transforms.shape[0], camera_extr.shape[0])
        
        # 对齐辅助函数
        def align(a: np.ndarray, c: int) -> np.ndarray:
            if a.shape[0] == max_T:
                return a
            z = np.zeros((max_T, c), dtype=a.dtype)
            z[:a.shape[0]] = a
            return z
        
        pose_dim = 45 if use_full_pose else 15
        Lp_full = align(L_pose, pose_dim)
        Rp_full = align(R_pose, pose_dim)
        
        # 前向填充
        Lp_full = forward_fill_rows(Lp_full)
        Rp_full = forward_fill_rows(Rp_full)
        
        # 从MANO数据直接构建手腕数据
        wrist_rot6, wrist_t3 = extract_wrist_from_mano(L_rot6, L_t3, R_rot6, R_t3)
        
        # 对齐手腕数据长度并前向填充
        wrist_rot6_aligned = align(wrist_rot6, 12)
        wrist_t3_aligned = align(wrist_t3, 6)
        wrist_rot6_aligned = forward_fill_rows(wrist_rot6_aligned)
        wrist_t3_aligned = forward_fill_rows(wrist_t3_aligned)
        
        # 构建状态和动作数据
        state_hand_full = np.concatenate([Lp_full, Rp_full], axis=1)  # [T,30]
        state_wrist_full = np.concatenate([wrist_t3_aligned, wrist_rot6_aligned], axis=1)  # [T,18]
        
        # 生成指令
        instr_series_full, instr_num_series_full = generate_instruction_for_task(task_name, T, hdf5_path)
        
        # 对于EgoDex，我们使用整个序列作为一个episode
        if T <= 1:
            continue
            
        # 解码视频帧
        images_full, _ = decode_video_frames(video_path, 0, T)  # 忽略尺寸，已经获取过了
        
        # 构建状态-动作对（除了最后一帧）
        valid_T = T - 1
        if valid_T <= 0:
            continue
            
        state_hand_eff = state_hand_full[:-1]  # 状态: t=0 到 t=T-2
        state_wrist_eff = state_wrist_full[:-1]
        action_hand_eff = state_hand_full[1:]   # 动作: t=1 到 t=T-1
        action_wrist_eff = state_wrist_full[1:]
        images_eff = images_full[:-1]
        instr_eff = instr_series_full[:-1]
        instr_num_eff = instr_num_series_full[:-1]
        extr_eff = camera_extr[:-1] if camera_extr.shape[0] >= T else np.tile(np.eye(4, dtype=np.float32).flatten(), (valid_T, 1))
        
        # 添加到数据集
        n = state_hand_ds.shape[0]
        state_hand_ds.resize((n + valid_T, hand_dim))
        state_wrist_ds.resize((n + valid_T, 18))
        state_shape_ds.resize((n + valid_T, 20))
        action_hand_ds.resize((n + valid_T, hand_dim))
        action_wrist_ds.resize((n + valid_T, 18))
        action_shape_ds.resize((n + valid_T, 20))
        instruction_ds.resize((n + valid_T, 5))
        instruction_num_ds.resize((n + valid_T,))
        presence_ds.resize((n + valid_T,))
        image_ds.resize((n + valid_T, IMG_SIZE, IMG_SIZE, 3))
        extrinsic_ds.resize((n + valid_T, 16))
        intrinsic_ds.resize((n + valid_T, 4))

        state_hand_ds[n:n+valid_T] = state_hand_eff
        state_wrist_ds[n:n+valid_T] = state_wrist_eff
        state_shape_ds[n:n+valid_T] = np.zeros((valid_T, 20), dtype=np.float32)  # 全零 shape 参数
        action_hand_ds[n:n+valid_T] = action_hand_eff
        action_wrist_ds[n:n+valid_T] = action_wrist_eff
        action_shape_ds[n:n+valid_T] = np.zeros((valid_T, 20), dtype=np.float32)  # 全零 shape 参数
        instruction_ds[n:n+valid_T] = instr_eff
        instruction_num_ds[n:n+valid_T] = instr_num_eff
        image_ds[n:n+valid_T] = images_eff
        extrinsic_ds[n:n+valid_T] = extr_eff.astype(np.float32)
        
        # 准备内参数据 - 转换从9维矩阵格式到4维(fx,fy,cx,cy)格式
        intr_eff = camera_intr[:-1] if camera_intr.shape[0] >= T else np.tile(np.zeros(9, dtype=np.float32), (valid_T, 1))
        # 转换9维内参矩阵 [fx, 0, cx, 0, fy, cy, 0, 0, 1] 到 [fx, fy, cx, cy]
        intr_4d_eff = np.zeros((valid_T, 4), dtype=np.float32)
        for i in range(valid_T):
            if intr_eff[i, 0] != 0 or intr_eff[i, 4] != 0:  # 检查是否有有效的内参数据
                intr_4d_eff[i, 0] = intr_eff[i, 0]  # fx
                intr_4d_eff[i, 1] = intr_eff[i, 4]  # fy
                intr_4d_eff[i, 2] = intr_eff[i, 2]  # cx
                intr_4d_eff[i, 3] = intr_eff[i, 5]  # cy
            else:
                # 使用默认内参（适合384x384图像）
                intr_4d_eff[i, 0] = 384.0  # fx
                intr_4d_eff[i, 1] = 384.0  # fy
                intr_4d_eff[i, 2] = 192.0  # cx
                intr_4d_eff[i, 3] = 192.0  # cy
        
        intrinsic_ds[n:n+valid_T] = intr_4d_eff
        
        # 计算每帧的presence code (1=左手存在, 2=右手存在)
        # 基于置信度按帧判断手部是否真正可见
        presence_per_frame = np.zeros(valid_T, dtype=np.int8)
        
        # 获取左手和右手的置信度数据
        left_confidence = get_hand_confidence(hdf5_path, 'leftHand', T)
        right_confidence = get_hand_confidence(hdf5_path, 'rightHand', T)
        
        # 按帧计算presence
        for frame_idx in range(valid_T):
            left_present = 0
            right_present = 0
            
            # 检查左手置信度
            if Lp_full.size > 0 and left_confidence is not None:
                # 计算该帧有多少个关键点的置信度 < 0.1
                frame_left_conf = left_confidence[frame_idx]  # [21] 关键点置信度
                low_conf_count = np.sum(frame_left_conf < 0.1)
                if low_conf_count < 8:  # 如果低置信度关键点 < 8个，认为手存在
                    left_present = 1
            elif Lp_full.size > 0:
                # 如果没有置信度数据，默认存在
                left_present = 1
            
            # 检查右手置信度
            if Rp_full.size > 0 and right_confidence is not None:
                # 计算该帧有多少个关键点的置信度 < 0.1
                frame_right_conf = right_confidence[frame_idx]  # [21] 关键点置信度
                low_conf_count = np.sum(frame_right_conf < 0.1)
                if low_conf_count < 8:  # 如果低置信度关键点 < 8个，认为手存在
                    right_present = 2
            elif Rp_full.size > 0:
                # 如果没有置信度数据，默认存在
                right_present = 2
            
            presence_per_frame[frame_idx] = left_present + right_present
        
        # 写入每帧的presence数据
        presence_ds[n:n+valid_T] = presence_per_frame

        end_index = n + valid_T
        episode_ends.append(int(end_index))
        
        # 构造 episode 名称，格式: part_task_episodeid
        episode_name = f"{part_name}_{task_name}_{episode_id}"
        episode_names.append(episode_name)
        
        # 输出统计信息
        left_frames = np.sum((presence_per_frame & 1) > 0)  # 左手存在的帧数
        right_frames = np.sum((presence_per_frame & 2) > 0)  # 右手存在的帧数
        print(f"    左手可见帧数: {left_frames}/{valid_T} ({left_frames/valid_T:.1%})")
        print(f"    右手可见帧数: {right_frames}/{valid_T} ({right_frames/valid_T:.1%})")
        # print(f"    presence_per_frame: {presence_per_frame}")
        
        total_frames += int(valid_T)
        total_episodes += 1
        
        print(f"    处理视频 {video_id}: {valid_T} 帧，原始尺寸 {original_size} → {IMG_SIZE}x{IMG_SIZE}")
        print(f"name: {task_name}")

    # 保存元数据
    meta_grp.create_dataset('episode_ends', data=np.array(episode_ends, dtype=np.int64), dtype=np.int64, overwrite=True)
    meta_grp.create_dataset('episode_names', data=episode_names, dtype=f"U{max(len(name) for name in episode_names) if episode_names else 256}", overwrite=True)
    root.attrs['n_episodes'] = int(total_episodes)
    root.attrs['n_frames'] = int(total_frames)

    print(f"完成! Episodes: {total_episodes}, 总帧数: {total_frames}")


def main():
    parser = argparse.ArgumentParser(description='构建Egodex Zarr数据集')
    parser.add_argument('--data_root', type=str, default='/share_data/datasets/EgoDex', help='egodex根目录')
    parser.add_argument('--output', type=str, default='/share_data/datasets/EgoDex/egodex_new.zarr', help='输出Zarr路径')
    parser.add_argument('--use_full_pose', action='store_true', help='使用45维full pose而不是15维PCA系数')
    parser.add_argument('--clean_episodes_json', type=str, default="/home/guantianrui/data_processing/egodex/filtered_episodes.json", help='干净episodes的JSON文件路径，如果提供则只处理这些episodes')
    parser.add_argument('--split_file', type=str, default='/home/guantianrui/data_processing/egodex/egodex_split.json', help='数据集分割文件路径（可选）')
    parser.add_argument('--split_type', type=str, choices=['train', 'test_unseen_task', 'test_seen'], default=None, help='分割类型 (train 或 test，当提供 split_file 时必须指定)')
    
    args = parser.parse_args()
    args.use_full_pose = True
    # 验证分割参数
    if args.split_file and not args.split_type:
        print("错误: 当提供 --split_file 时必须指定 --split_type")
        return
    if args.split_type and not args.split_file:
        print("错误: 当提供 --split_type 时必须指定 --split_file")
        return

    build_egodex_zarr(
        data_root=args.data_root, 
        output_zarr=args.output, 
        use_full_pose=args.use_full_pose, 
        clean_episodes_json=args.clean_episodes_json,
        split_file=args.split_file,
        split_type=args.split_type
    )


if __name__ == '__main__':
    main()
