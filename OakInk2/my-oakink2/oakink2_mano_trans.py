#!/usr/bin/env python3
"""
OakInk2 MANO 转换脚本
将 OakInk2 数据集的手部姿态从四元数转换为 MANO 轴角表示
"""

import os
import pickle
import numpy as np
import torch
from pathlib import Path
from manopth.manolayer import ManoLayer
import argparse

def quaternion_to_axis_angle(quat):
    """
    将四元数转换为轴角表示
    Args:
        quat: [N, 4] 四元数 (w, x, y, z)
    Returns:
        axis_angle: [N, 3] 轴角表示
    """
    norms = torch.norm(quat[..., 1:], p=2, dim=-1, keepdim=True)
    half_angles = torch.atan2(norms, quat[..., :1])
    angles = 2 * half_angles
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.empty_like(angles)
    sin_half_angles_over_angles[~small_angles] = torch.sin(half_angles[~small_angles]) / angles[~small_angles]
    # for x small, sin(x/2) is about x/2 - (x/2)^3/6
    # so sin(x/2)/x is about 1/2 - (x*x)/48
    sin_half_angles_over_angles[small_angles] = 0.5 - (angles[small_angles] * angles[small_angles]) / 48
    return quat[..., 1:] / sin_half_angles_over_angles

def process_oakink2_episode(pkl_file: str, output_dir: str, use_pca: bool = True, mano_root: str = '/home/guantianrui/manopth/mano/models'):
    """
    处理单个 OakInk2 episode
    
    Args:
        pkl_file: pkl 文件路径
        output_dir: 输出目录
        use_pca: 是否使用 15维 PCA，否则使用 45维 PCA
        mano_root: MANO 模型路径
    """
    print(f"Processing {pkl_file}")
    
    # 加载数据
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    
    # 获取基本信息
    frame_id_list = data['frame_id_list']
    raw_mano = data['raw_mano']
    cam_extr = data['cam_extr']
    cam_intr = data['cam_intr']
    
    # 使用 egocentric 视角的相机参数
    egocentric_extr = cam_extr['egocentric']
    egocentric_intr = cam_intr['egocentric']
    
    print(f"Episode has {len(frame_id_list)} frames")
    print(f"Available camera views: {list(cam_extr.keys())}")
    print(f"Using egocentric view with {len(egocentric_extr)} extrinsic matrices")
    
    # 初始化 MANO 层
    # 注意：现在 full pose 模式使用 45 维 PCA，而不是原始关节角
    
    # 处理左右手
    for hand_side in ['left', 'right']:
        mano_layer = ManoLayer(mano_root=mano_root, use_pca=True, ncomps=15 if use_pca else 45, flat_hand_mean=True, center_idx=0, side=hand_side)
        hand_prefix = 'lh_' if hand_side == 'left' else 'rh_'
        
        print(f"Processing {hand_side} hand...")
        
        num_frames = len(frame_id_list)
        all_global_rots = np.zeros((num_frames, 3))   # [num_frames, 3] - 全局旋转
        all_pose_coeffs = np.zeros((num_frames, 15 if use_pca else 45))  # [num_frames, 15/45] - 姿态参数
        all_trans = np.zeros((num_frames, 3))         # [num_frames, 3]
        all_betas = np.zeros((num_frames, 10))        # [num_frames, 10]
        all_extrinsics = np.zeros((num_frames, 16))   # [num_frames, 16] - 相机外参 (4x4 展平)
        all_intrinsics = np.zeros((num_frames, 4))    # [num_frames, 4] - 相机内参 (fx, fy, cx, cy)
        
        for i, frame_id in enumerate(frame_id_list):
            if frame_id in raw_mano:
                frame_data = raw_mano[frame_id]
                
                                # 处理姿态参数 (四元数 -> 轴角)
                if f'{hand_prefix}_pose_coeffs' in frame_data:
                    pose_quat = frame_data[f'{hand_prefix}_pose_coeffs'].squeeze(0)  # [16, 4]
                    pose_aa = quaternion_to_axis_angle(pose_quat)  # [16, 3]
                    pose_aa_flat = pose_aa.reshape(-1).detach().cpu().numpy()  # [48]
                    
                    # 正确分离：第0个关节作为全局旋转，剩余15个关节作为关节参数
                    all_global_rots[i] = pose_aa_flat[:3]   # 第0个关节(根关节)作为全局旋转
                    joint_params = pose_aa_flat[3:]         # 剩余15个关节的45维参数
                    
                    # 现在总是使用 PCA 投影，只是维度不同
                    joint_params_tensor = torch.tensor(joint_params, dtype=torch.float32).unsqueeze(0)
                    with torch.no_grad():
                        pca_coeffs = joint_params_tensor.mm(torch.inverse(mano_layer.th_comps))
                    if use_pca:
                        pca_coeffs = pca_coeffs[:, :15]
                    all_pose_coeffs[i] = pca_coeffs.squeeze(0).numpy()
                    # if frame_id == 1456:
                    #     print(joint_params_tensor)
                    #     print(pca_coeffs.mm(mano_layer.th_selected_comps))
                
                # 处理平移
                if f'{hand_prefix}_tsl' in frame_data:
                    all_trans[i] = frame_data[f'{hand_prefix}_tsl'].squeeze(0).numpy()
                
                # 处理形状参数
                if f'{hand_prefix}_betas' in frame_data:
                    all_betas[i] = frame_data[f'{hand_prefix}_betas'].squeeze(0).numpy()
            
            # 处理相机外参 (使用 egocentric 视角)
            if frame_id in egocentric_extr:
                extr_matrix = egocentric_extr[frame_id]  # [4, 4]
                all_extrinsics[i] = extr_matrix.flatten()  # [16]
            else:
                print(f"Warning: No extrinsic matrix for frame {frame_id}")
            
            # 处理相机内参 (使用 egocentric 视角)
            if frame_id in egocentric_intr:
                intr_matrix = egocentric_intr[frame_id]  # [3, 3] 或其他格式
                if hasattr(intr_matrix, 'shape') and intr_matrix.shape == (3, 3):
                    # 提取 fx, fy, cx, cy
                    fx, fy = intr_matrix[0, 0], intr_matrix[1, 1]
                    cx, cy = intr_matrix[0, 2], intr_matrix[1, 2]
                    all_intrinsics[i] = [fx, fy, cx, cy]
                else:
                    print(f"Warning: Unexpected intrinsic format for frame {frame_id}: {type(intr_matrix)}")
            else:
                print(f"Warning: No intrinsic matrix for frame {frame_id}")
        
        # 保存结果
        episode_name = Path(pkl_file).stem
        output_file = os.path.join(output_dir, f"{episode_name}_{hand_side}_{'pca' if use_pca else 'full'}.npz")
        
        np.savez_compressed(
            output_file,
            global_rots=all_global_rots,      # [T, 3]
            pose_coeffs=all_pose_coeffs,      # [T, 15] or [T, 45]
            trans=all_trans,                  # [T, 3]
            betas=all_betas,                  # [T, 10]
            extrinsics=all_extrinsics,        # [T, 16]
            intrinsics=all_intrinsics,        # [T, 4]
            frame_ids=np.array(frame_id_list) # [T]
        )
        
        print(f"Saved {hand_side} hand data to {output_file}")
        print(f"  Global rotations shape: {all_global_rots.shape}")
        print(f"  Pose coefficients shape: {all_pose_coeffs.shape}")
        print(f"  Translations shape: {all_trans.shape}")
        print(f"  Shape parameters shape: {all_betas.shape}")
        print(f"  Extrinsics shape: {all_extrinsics.shape}")
        print(f"  Intrinsics shape: {all_intrinsics.shape}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Convert OakInk2 hand poses to MANO parameters')
    parser.add_argument('--data_root', type=str, required=True,
                        help='OakInk2 dataset root directory')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Output directory for processed MANO data')
    parser.add_argument('--use_pca', action='store_true',
                        help='Use 15-dim PCA representation')
    parser.add_argument('--use_full_pose', action='store_true',
                        help='Use 45-dim PCA representation (not raw joint angles)')
    parser.add_argument('--mano_root', type=str, default='/home/guantianrui/manopth/mano/models',
                        help='MANO model root directory')
    
    args = parser.parse_args()
    
    # 处理参数冲突
    if args.use_pca and args.use_full_pose:
        print("Error: Cannot use both --use_pca and --use_full_pose")
        return
    
    # 默认使用 PCA
    use_pca = False
    if args.use_full_pose:
        use_pca = False
    elif args.use_pca:
        use_pca = True
    
    # 路径设置
    anno_dir = os.path.join(args.data_root, "anno_preview")
    output_dir = args.output_dir
    
    print(f"Data root: {args.data_root}")
    print(f"Annotation directory: {anno_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Use PCA: {use_pca}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有 pkl 文件
    pkl_files = list(Path(anno_dir).glob("*.pkl"))
    print(f"Found {len(pkl_files)} pkl files")
    
    # 处理每个文件
    for pkl_file in pkl_files:
        try:
            # 处理指定版本
            process_oakink2_episode(str(pkl_file), output_dir, use_pca=use_pca, mano_root=args.mano_root)
            
        except Exception as e:
            print(f"Error processing {pkl_file}: {e}")
            continue
    
    print("Processing completed!")

if __name__ == "__main__":
    main() 