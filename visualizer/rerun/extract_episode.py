#!/usr/bin/env python3
"""
在manopth环境下提取MANO关节位置并保存为numpy文件
用于后续在rerun环境下可视化

使用示例：
python extract_mano_joints.py --zarr "/share_data/datasets/taco/taco_train.zarr/" --episode_idx 0 --output_dir ./mano_joints/
"""

import os
import sys
import argparse
import numpy as np
import zarr
import torch
import cv2
from tqdm import tqdm

# 尝试导入MANO相关模块
def try_import_manolayer(candidates):
    """Try importing ManoLayer from different paths"""
    for path in candidates:
        if not path or not os.path.exists(path):
            continue
        try:
            if path not in sys.path:
                sys.path.insert(0, path)
            from manopth.manolayer import ManoLayer
            return path, ManoLayer
        except ImportError:
            continue
    raise ImportError("Could not import ManoLayer from any candidate path")

def load_mano_layer(mano_root, side, use_pca=True, ManoLayer=None):
    """加载MANO layer"""
    if ManoLayer is None:
        raise ValueError("ManoLayer class not provided")
    return ManoLayer(
        mano_root=mano_root,
        use_pca=True,
        ncomps=15 if use_pca else 45,
        flat_hand_mean=True,
        side=side,
        center_idx=0
    )

def mano_to_joints(mano_layer, pose_params, trans_params, beta_params=None):
    """
    将MANO参数转换为关节位置
    
    Args:
        mano_layer: MANO layer
        pose_params: [T, 15] PCA pose parameters or [T, 48] full pose parameters
        trans_params: [T, 3] translation parameters
        beta_params: [T, 10] shape parameters (可选)
    
    Returns:
        joints: [T, 21, 3] 关节位置
    """
    T = pose_params.shape[0]
    
    if beta_params is None:
        beta_params = torch.zeros(T, 10)
    
    # 转换为torch tensor
    pose_tensor = torch.FloatTensor(pose_params)
    trans_tensor = torch.FloatTensor(trans_params)
    beta_tensor = torch.FloatTensor(beta_params)
    
    # 前向传播获取关节位置
    with torch.no_grad():
        vertices, joints = mano_layer(pose_tensor, beta_tensor, trans_tensor)
    
    return joints.numpy()  # [T, 21, 3]

def rot6_to_rotmat(r6: np.ndarray) -> np.ndarray:
    """Convert 6D rotation representation to rotation matrix"""
    a1 = r6[:3]
    a2 = r6[3:6]
    b1 = a1 / (np.linalg.norm(a1) + 1e-8)
    a2 = a2 - np.dot(b1, a2) * b1
    b2 = a2 / (np.linalg.norm(a2) + 1e-8)
    b3 = np.cross(b1, b2)
    R = np.stack([b1, b2, b3], axis=1)
    return R.astype(np.float32)

def rotmat_to_axisangle(R: np.ndarray) -> np.ndarray:
    """Convert rotation matrix to axis-angle representation"""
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

def mano_to_joints_and_vertices(mano_layer, pose_params, global_r_aa, trans, shape_params=None):
    """
    将MANO参数转换为关节位置和顶点
    
    Args:
        mano_layer: MANO layer
        pose_params: [15] or [45] hand pose parameters
        global_r_aa: [3] global rotation (axis-angle)
        trans: [3] translation
        shape_params: [10] shape parameters (可选)
    
    Returns:
        joints: [21, 3] 关节位置 (单位：米)
        vertices: [778, 3] 顶点位置 (单位：米)
    """
    # Prepare pose parameters
    if pose_params.shape[-1] == 15:
        theta = np.concatenate([global_r_aa.reshape(1, 3), pose_params.reshape(1, 15)], axis=1)
    else:
        theta = np.concatenate([global_r_aa.reshape(1, 3), pose_params.reshape(1, 45)], axis=1)
    theta_t = torch.from_numpy(theta).float()
    
    # Prepare shape parameters
    if shape_params is not None:
        beta_t = torch.from_numpy(shape_params.reshape(1, 10)).float()
    else:
        beta_t = torch.zeros((1, 10), dtype=torch.float32)
    
    # Forward pass through MANO
    with torch.no_grad():
        verts, joints = mano_layer(theta_t, beta_t)
    
    # Convert to numpy and scale from mm to m
    verts_np = verts.detach().cpu().numpy()[0] / 1000.0
    joints_np = joints.detach().cpu().numpy()[0] / 1000.0
    
    # Apply translation
    joints_np += trans.reshape(1, 3)
    verts_np += trans.reshape(1, 3)
    
    return joints_np, verts_np  # [21, 3], [778, 3]

def process_episode(zarr_root, episode_idx, mano_root, output_dir, max_frames=-1, ManoLayer=None):
    """处理单个episode的MANO数据"""
    
    # 打开zarr数据集
    store = zarr.DirectoryStore(zarr_root)
    root = zarr.group(store=store)
    
    # 获取episode信息
    episode_names = root['meta']['episode_names'][:]
    episode_ends = root['meta']['episode_ends'][:]
    
    if episode_idx >= len(episode_names):
        raise ValueError(f"Episode index {episode_idx} out of range (0-{len(episode_names)-1})")
    
    episode_name = episode_names[episode_idx]
    
    # 计算episode的起始和结束帧
    start_idx = episode_ends[episode_idx - 1] if episode_idx > 0 else 0
    end_idx = episode_ends[episode_idx]
    
    print(f"Processing episode {episode_idx}: {episode_name}")
    print(f"Frame range: {start_idx} to {end_idx} ({end_idx - start_idx} frames)")
    
    # 获取帧数
    total_frames = end_idx - start_idx
    if max_frames > 0:
        total_frames = min(total_frames, max_frames)
        end_idx = start_idx + total_frames
    
    print(f"Total frames: {total_frames}")
    
    # 加载MANO layers
    mano_layers = {}
    for side in ['left', 'right']:
        mano_layers[side] = load_mano_layer(mano_root, side, use_pca=False, ManoLayer=ManoLayer)  # 使用full pose
    
    # 获取数据
    state_hand = root['data']['state']['hand']
    state_wrist = root['data']['state']['wrist'] 
    state_shape = root['data']['state']['shape'] if 'shape' in root['data']['state'] else None
    
    # 获取相机数据
    intrinsics = root['data']['intrinsic']
    extrinsics = root['data']['extrinsic']
    
    # 获取图像数据
    images = root['data']['image']
    
    # 存储结果
    results = {
        'episode_name': episode_name.decode() if hasattr(episode_name, 'decode') else str(episode_name),
        'episode_idx': episode_idx,
        'total_frames': total_frames,
        'start_idx': start_idx,
        'end_idx': end_idx,
        'left_joints': [],
        'right_joints': [],
        'left_vertices': [],
        'right_vertices': [],
        'frame_indices': [],
        'camera_intrinsics': [],
        'camera_extrinsics': [],
        'images': []
    }
    
    # 创建临时图像目录
    temp_img_dir = os.path.join(output_dir, 'temp_images')
    os.makedirs(temp_img_dir, exist_ok=True)
    
    # 处理每一帧
    for i in tqdm(range(total_frames), desc="Processing frames"):
        frame_idx = start_idx + i
        results['frame_indices'].append(frame_idx)
        
        # 获取相机参数
        results['camera_intrinsics'].append(intrinsics[frame_idx])
        results['camera_extrinsics'].append(extrinsics[frame_idx])
        
        # 获取并保存图像
        img = images[frame_idx]  # [H, W, 3]
        img_path = os.path.join(temp_img_dir, f'frame_{i:06d}.jpg')
        cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        results['images'].append(img_path)
        
        # 获取手部数据
        state_hand_frame = state_hand[frame_idx]
        state_wrist_frame = state_wrist[frame_idx]
        
        # 分离左右手数据
        pose_dim = state_hand_frame.shape[0] // 2  # 应该是45
        L_pose = state_hand_frame[:pose_dim]  # [45] 完整的手部姿态参数
        R_pose = state_hand_frame[pose_dim:]  # [45] 完整的手部姿态参数
        
        # 分离腕部数据 (wrist: [t3_left, t3_right, rot6_left, rot6_right])
        Lt3 = state_wrist_frame[:3]
        Rt3 = state_wrist_frame[3:6]
        L_rot6 = state_wrist_frame[6:12]
        R_rot6 = state_wrist_frame[12:18]
        
        # 转换旋转
        L_rotmat = rot6_to_rotmat(L_rot6)
        R_rotmat = rot6_to_rotmat(R_rot6)
        L_aa = rotmat_to_axisangle(L_rotmat)
        R_aa = rotmat_to_axisangle(R_rotmat)
        
        # 获取形状参数
        if state_shape is not None and frame_idx < state_shape.shape[0]:
            shape_frame = state_shape[frame_idx]
            L_shape = shape_frame[:10]
            R_shape = shape_frame[10:]
        else:
            L_shape = None
            R_shape = None
        
        # 生成MANO关节位置和顶点
        try:
            L_joints, L_verts = mano_to_joints_and_vertices(mano_layers['left'], L_pose, L_aa, Lt3, L_shape)
            R_joints, R_verts = mano_to_joints_and_vertices(mano_layers['right'], R_pose, R_aa, Rt3, R_shape)
            
            results['left_joints'].append(L_joints)
            results['right_joints'].append(R_joints)
            results['left_vertices'].append(L_verts)
            results['right_vertices'].append(R_verts)
            
        except Exception as e:
            print(f"Error processing frame {frame_idx}: {e}")
            # 添加零数据作为占位符
            results['left_joints'].append(np.zeros((21, 3)))
            results['right_joints'].append(np.zeros((21, 3)))
            results['left_vertices'].append(np.zeros((778, 3)))
            results['right_vertices'].append(np.zeros((778, 3)))
    
    # 转换为numpy数组
    for side in ['left', 'right']:
        if results[f'{side}_joints']:
            results[f'{side}_joints'] = np.array(results[f'{side}_joints'])  # [T, 21, 3]
            results[f'{side}_vertices'] = np.array(results[f'{side}_vertices'])  # [T, 778, 3]
        else:
            results[f'{side}_joints'] = np.zeros((total_frames, 21, 3))
            results[f'{side}_vertices'] = np.zeros((total_frames, 778, 3))
    
    results['camera_intrinsics'] = np.array(results['camera_intrinsics']) if results['camera_intrinsics'] else None
    results['camera_extrinsics'] = np.array(results['camera_extrinsics']) if results['camera_extrinsics'] else None
    results['frame_indices'] = np.array(results['frame_indices'])
    
    # 创建视频
    print("Creating video from extracted frames...")
    episode_name_clean = results['episode_name'].replace('/', '_').replace('(', '').replace(')', '').replace(',', '_')
    video_path = os.path.join(output_dir, f"episode_{episode_idx:03d}_{episode_name_clean}.mp4")
    
    if results['images']:
        # 读取第一帧获取视频尺寸
        first_img = cv2.imread(results['images'][0])
        height, width, _ = first_img.shape
        
        # 创建视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = 10.0  # 设置帧率
        video_writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
        
        # 写入所有帧
        for img_path in tqdm(results['images'], desc="Creating video"):
            img = cv2.imread(img_path)
            video_writer.write(img)
        
        video_writer.release()
        print(f"Video saved to: {video_path}")
        
        # 清理临时图像文件
        import shutil
        shutil.rmtree(temp_img_dir)
        print("Temporary image files cleaned up")
    
    # 更新结果中的视频路径
    results['video_path'] = video_path
    del results['images']  # 不保存图像路径列表，只保存视频路径
    
    # 保存结果
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, f"episode_{episode_idx:03d}_{episode_name_clean}.npz")
    
    np.savez_compressed(output_file, **results)
    
    print(f"Results saved to: {output_file}")
    return output_file

def main():
    parser = argparse.ArgumentParser(description='Extract MANO joint positions from TACO dataset')
    parser.add_argument('--zarr', type=str, required=True, help='Path to zarr dataset')
    parser.add_argument('--episode_idx', type=int, default=0, help='Episode index to process')
    parser.add_argument('--mano_root', type=str, default='/home/guantianrui/manopth/mano/models', 
                       help='Path to MANO model files')
    parser.add_argument('--manopth_path', type=str, default='/home/guantianrui/manopth', 
                       help='Path to manopth repository')
    parser.add_argument('--output_dir', type=str, default='./mano_joints/', 
                       help='Output directory for joint data')
    parser.add_argument('--max_frames', type=int, default=-1, 
                       help='Maximum frames to process (-1 for all)')
    
    args = parser.parse_args()
    
    # 尝试导入MANO
    candidates = [
        args.manopth_path,
        os.path.dirname(args.manopth_path),
        os.path.join(args.manopth_path, 'manopth'),
        '/home/guantianrui'
    ]
    
    try:
        modname, ManoLayer = try_import_manolayer(candidates)
        print(f"Successfully imported ManoLayer from {modname}")
    except ImportError as e:
        print(f"Failed to import ManoLayer: {e}")
        return
    
    # 处理episode
    try:
        output_file = process_episode(
            args.zarr, 
            args.episode_idx, 
            args.mano_root, 
            args.output_dir,
            args.max_frames,
            ManoLayer
        )
        print(f"Successfully processed episode {args.episode_idx}")
        print(f"Output saved to: {output_file}")
        
    except Exception as e:
        print(f"Error processing episode: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
