#!/usr/bin/env python3
"""
将TACO数据集中的手部pose数据转换为MANO参数（15维PCA或45维完整参数）
支持多帧数据处理，格式类似mano_trans.py
python taco_mano_trans.py --data_root /share_data/datasets/taco/Hand_Poses --output_root /share_data/datasets/taco/Mano_Poses --mano_root /home/guantianrui/manopth/mano/models --multi_level
使用 --use_full_pose 输出45维完整参数
"""

import os
import pickle
import torch
import torch.nn as nn
import numpy as np
import glob
from pathlib import Path
import argparse
from tqdm import tqdm
from manopth.manolayer import ManoLayer

# 初始化PCA模式的MANO层（用于计算PCA分量）
manolayer_pca_15d_right = None
manolayer_pca_15d_left = None
manolayer_pca_45d_right = None
manolayer_pca_45d_left = None

def init_mano_layers(mano_root=None):
    """初始化MANO层"""
    global manolayer_pca_15d_right, manolayer_pca_15d_left, manolayer_pca_45d_right, manolayer_pca_45d_left
    
    if mano_root is None:
        mano_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'manopth/mano/models')
    
    # 15维PCA层
    manolayer_pca_15d_right = ManoLayer(
        mano_root=mano_root, 
        use_pca=True,  # 需要设置为True来加载PCA组件
        ncomps=15,     # PCA组件数量
        flat_hand_mean=True, 
        side='right',
        center_idx=0
    )
    
    manolayer_pca_15d_left = ManoLayer(
        mano_root=mano_root, 
        use_pca=True,  # 需要设置为True来加载PCA组件
        ncomps=15,     # PCA组件数量
        flat_hand_mean=True, 
        side='left',
        center_idx=0
    )
    
    # 45维PCA层
    manolayer_pca_45d_right = ManoLayer(
        mano_root=mano_root, 
        use_pca=True,  # 需要设置为True来加载PCA组件
        ncomps=45,     # PCA组件数量
        flat_hand_mean=True, 
        side='right',
        center_idx=0
    )
    
    manolayer_pca_45d_left = ManoLayer(
        mano_root=mano_root, 
        use_pca=True,  # 需要设置为True来加载PCA组件
        ncomps=45,     # PCA组件数量
        flat_hand_mean=True, 
        side='left',
        center_idx=0
    )

# 加载TACO手部pose数据
def load_taco_hand_pose(pkl_path):
    """
    加载TACO格式的手部pose数据
    
    Args:
        pkl_path: TACO手部pose文件路径
        
    Returns:
        hand_info: 包含多帧手部数据的字典
    """
    with open(pkl_path, 'rb') as f:
        hand_info = pickle.load(f)
    return hand_info

# 加载TACO手部形状数据
def load_taco_hand_shape(shape_path):
    """
    加载TACO格式的手部形状数据
    
    Args:
        shape_path: TACO手部形状文件路径
        
    Returns:
        hand_shape: 10维形状参数
    """
    with open(shape_path, 'rb') as f:
        shape_data = pickle.load(f)
    return shape_data["hand_shape"].reshape(10).detach().cpu().numpy()

# 转换为MANO手模（支持左右手和多帧）
def convert_taco_to_mano(hand_info, hand_shape, hand_side='right', use_full_pose=False):
    """
    将TACO手部pose数据转换为MANO格式
    
    Args:
        hand_info: TACO格式的手部数据字典
        hand_shape: 10维形状参数
        hand_side: 'left' 或 'right'
        use_full_pose: 如果为True，使用45维PCA；否则使用15维PCA
        
    Returns:
        result: 包含多帧MANO参数的字典
    """
    # 选择对应的MANO层
    if use_full_pose:
        manolayer_pca = manolayer_pca_45d_right if hand_side == 'right' else manolayer_pca_45d_left
    else:
        manolayer_pca = manolayer_pca_15d_right if hand_side == 'right' else manolayer_pca_15d_left
    
    # 获取所有帧的键并排序
    keys = list(hand_info.keys())
    keys.sort()
    
    # 批量提取所有帧的数据
    num_frames = len(keys)
    
    # 预分配数组
    all_pose_coeffs = np.zeros((num_frames, 48))  # [num_frames, 48]
    all_trans = np.zeros((num_frames, 3))         # [num_frames, 3]
    
    # 批量提取数据
    for i, frame_key in enumerate(keys):
        frame_data = hand_info[frame_key]
        all_pose_coeffs[i] = frame_data['hand_pose'].detach().cpu().numpy()  # [48]
        all_trans[i] = frame_data['hand_trans'].detach().cpu().numpy()        # [3]
    
    # 分离全局旋转和关节参数
    global_rots = all_pose_coeffs[:, 0:3].copy()  # [num_frames, 3]
    joint_params = all_pose_coeffs[:, 3:]          # [num_frames, 45]
    
    # 转换为tensor进行批量处理
    joint_params_tensor = torch.FloatTensor(joint_params)  # [num_frames, 45]
    
    # 批量计算PCA分量
    pca_components = manolayer_pca.th_comps  # [45, 45] - 完整PCA基矩阵
    pca_components_tensor = torch.inverse(pca_components)  # [45, 45]
    if use_full_pose:
        target_dim = 45
    else:
        target_dim = 15
    
    pca_coeffs = joint_params_tensor.mm(pca_components_tensor)  # [num_frames, 45]
    pca_coeffs = pca_coeffs[:, :target_dim]
    
    # 创建时间序列格式的结果
    result = {
        'pose_coeff': pca_coeffs.detach().numpy(),      # [time, target_dim]
        'global_rot': global_rots,                      # [time, 3]
        'trans': all_trans,                             # [time, 3]
        'beta': hand_shape,                             # [10] - 形状参数
        'num_frames': num_frames,
        'hand_side': hand_side,
        'is_full_pose': use_full_pose,
        'pca_dim': target_dim
    }
    
    return result

def process_multi_level_dataset(data_root, output_root, which_hand='right', use_full_pose=False):
    """
    处理多级文件夹结构的TACO数据集
    
    Args:
        data_root: 数据集根目录
        output_root: 输出目录
        which_hand: 'left' 或 'right'
        use_full_pose: 如果为True，使用45维PCA；否则使用15维PCA
    """
    # 创建输出目录
    os.makedirs(output_root, exist_ok=True)
    
    processed_count = 0
    error_count = 0
    
    # 递归查找所有包含4个.pkl文件的目录
    def find_sequence_dirs(root_dir):
        """递归查找包含手部数据的序列目录"""
        sequence_dirs = []
        
        for root, dirs, files in os.walk(root_dir):
            # 检查当前目录是否包含所需的4个文件
            required_files = [
                f"{which_hand}_hand.pkl",
                f"{which_hand}_hand_shape.pkl"
            ]
            
            if all(os.path.exists(os.path.join(root, f)) for f in required_files):
                sequence_dirs.append(root)
        
        return sequence_dirs
    
    # 查找所有序列目录
    print(f"正在搜索包含{which_hand}手数据的目录...")
    sequence_dirs = find_sequence_dirs(data_root)
    print(f"找到 {len(sequence_dirs)} 个序列目录")
    
    if len(sequence_dirs) == 0:
        print(f"警告: 在 {data_root} 中没有找到包含{which_hand}手数据的目录")
        return
    
    # 处理每个序列目录
    for sequence_dir in tqdm(sequence_dirs, desc=f"处理{which_hand}手数据"):
        try:
            # 构建文件路径
            hand_pose_file = os.path.join(sequence_dir, f"{which_hand}_hand.pkl")
            hand_shape_file = os.path.join(sequence_dir, f"{which_hand}_hand_shape.pkl")
            
            # 加载数据
            hand_info = load_taco_hand_pose(hand_pose_file)
            hand_shape = load_taco_hand_shape(hand_shape_file)
            
            # 转换为MANO格式
            result = convert_taco_to_mano(hand_info, hand_shape, which_hand, use_full_pose)
            
            # 生成输出文件路径
            # 使用相对路径来保持目录结构
            rel_path = os.path.relpath(sequence_dir, data_root)
            safe_path = rel_path.replace('/', '_').replace('\\', '_')
            output_path = os.path.join(output_root, f"{safe_path}_{which_hand}_mano.npy")
            
            # 保存结果
            np.save(output_path, result)
            processed_count += 1
            
            if processed_count % 100 == 0:
                print(f"已处理 {processed_count} 个文件")
            
        except Exception as e:
            error_count += 1
            print(f"处理目录 {sequence_dir} 时出错: {e}")
            continue
    
    print(f"处理完成！")
    print(f"  - 成功处理: {processed_count} 个文件")
    print(f"  - 处理失败: {error_count} 个文件")

def process_taco_dataset(data_root, output_root, which_hand='right', use_full_pose=False):
    """
    处理TACO数据集，将手部数据转换为MANO格式
    
    Args:
        data_root: TACO数据集根目录
        output_root: 输出目录
        which_hand: 'left' 或 'right'
        use_full_pose: 如果为True，使用45维PCA；否则使用15维PCA
    """
    # 创建输出目录
    os.makedirs(output_root, exist_ok=True)
    
    # 查找所有triplet目录
    hand_poses_dir = os.path.join(data_root, "Hand_Poses")
    if not os.path.exists(hand_poses_dir):
        print(f"错误: 找不到Hand_Poses目录: {hand_poses_dir}")
        return
    
    triplets = [d for d in os.listdir(hand_poses_dir) if os.path.isdir(os.path.join(hand_poses_dir, d))]
    print(f"找到 {len(triplets)} 个triplet目录")
    
    processed_count = 0
    
    for triplet in tqdm(triplets, desc=f"处理{which_hand}手数据"):
        triplet_dir = os.path.join(hand_poses_dir, triplet)
        sequences = [d for d in os.listdir(triplet_dir) if os.path.isdir(os.path.join(triplet_dir, d))]
        
        for sequence in sequences:
            sequence_dir = os.path.join(triplet_dir, sequence)
            
            # 构建文件路径 - TACO格式有4个文件
            hand_pose_file = os.path.join(sequence_dir, f"{which_hand}_hand.pkl")
            hand_shape_file = os.path.join(sequence_dir, f"{which_hand}_hand_shape.pkl")
            
            if os.path.exists(hand_pose_file) and os.path.exists(hand_shape_file):
                try:
                    # 加载手部pose数据
                    hand_info = load_taco_hand_pose(hand_pose_file)
                    
                    # 加载手部形状数据
                    hand_shape = load_taco_hand_shape(hand_shape_file)
                    
                    # 转换为MANO格式
                    result = convert_taco_to_mano(hand_info, hand_shape, which_hand, use_full_pose)
                    
                    # 生成输出文件路径
                    output_path = os.path.join(output_root, f"{triplet}_{sequence}_{which_hand}_mano.npy")
                    
                    # 保存结果
                    np.save(output_path, result)
                    processed_count += 1
                    
                    if processed_count % 100 == 0:
                        print(f"已处理 {processed_count} 个文件")
                    
                except Exception as e:
                    print(f"处理文件 {hand_pose_file} 时出错: {e}")
                    continue
    
    print(f"处理完成！共处理 {processed_count} 个{which_hand}手文件")

def process_single_sequence(sequence_dir, which_hand='right', use_full_pose=False):
    """
    处理单个TACO序列目录
    
    Args:
        sequence_dir: 序列目录路径
        which_hand: 'left' 或 'right'
        use_full_pose: 如果为True，使用45维PCA；否则使用15维PCA
        
    Returns:
        result: 转换后的MANO格式数据
    """
    # 构建文件路径
    hand_pose_file = os.path.join(sequence_dir, f"{which_hand}_hand.pkl")
    hand_shape_file = os.path.join(sequence_dir, f"{which_hand}_hand_shape.pkl")
    
    if not os.path.exists(hand_pose_file):
        raise FileNotFoundError(f"找不到手部pose文件: {hand_pose_file}")
    
    if not os.path.exists(hand_shape_file):
        raise FileNotFoundError(f"找不到手部形状文件: {hand_shape_file}")
    
    # 加载数据
    hand_info = load_taco_hand_pose(hand_pose_file)
    hand_shape = load_taco_hand_shape(hand_shape_file)
    
    # 转换为MANO格式
    result = convert_taco_to_mano(hand_info, hand_shape, which_hand, use_full_pose)
    
    return result

def process_single_file(hand_pose_file, hand_side='right', use_full_pose=False):
    """
    处理单个TACO手部pose文件（兼容旧接口）
    
    Args:
        hand_pose_file: 手部pose文件路径
        hand_side: 'left' 或 'right'
        use_full_pose: 如果为True，使用45维PCA；否则使用15维PCA
        
    Returns:
        result: 转换后的MANO格式数据
    """
    # 从pose文件路径推断shape文件路径
    hand_shape_file = hand_pose_file.replace('_hand.pkl', '_hand_shape.pkl')
    
    if not os.path.exists(hand_shape_file):
        raise FileNotFoundError(f"找不到对应的形状文件: {hand_shape_file}")
    
    # 加载数据
    hand_info = load_taco_hand_pose(hand_pose_file)
    hand_shape = load_taco_hand_shape(hand_shape_file)
    
    # 转换为MANO格式
    result = convert_taco_to_mano(hand_info, hand_shape, hand_side, use_full_pose)
    
    return result

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='将TACO手部pose转换为MANO参数')
    parser.add_argument('--data_root', type=str, required=True,
                       help='TACO数据集根目录')
    parser.add_argument('--output_root', type=str, required=True,
                       help='输出目录')
    parser.add_argument('--mano_root', type=str, default="/home/guantianrui/manopth/mano/models",
                       help='MANO模型路径')
    parser.add_argument('--hand_side', type=str, default='both',
                       choices=['left', 'right', 'both'],
                       help='处理的手部: left, right, 或 both')
    parser.add_argument('--multi_level', action='store_true',
                       help='使用多级文件夹处理模式（适用于任意深度的文件夹结构）')
    parser.add_argument('--use_full_pose', action='store_true',
                       help='使用45维PCA而不是15维PCA')
    
    args = parser.parse_args()
    
    # 初始化MANO层
    try:
        init_mano_layers(args.mano_root)
        
    except Exception as e:
        print(f"初始化MANO层时出错: {e}")
        exit(1)
    
    # 处理数据集
    print(f"开始处理TACO数据集: {args.data_root}")
    print(f"输出目录: {args.output_root}")
    print(f"处理手部: {args.hand_side}")
    print(f"处理模式: {'多级文件夹' if args.multi_level else '标准TACO格式'}")
    param_mode = "45维PCA参数" if args.use_full_pose else "15维PCA参数"
    print(f"参数模式: {param_mode}")
    
    if args.hand_side in ['left', 'right']:
        if args.multi_level:
            process_multi_level_dataset(args.data_root, args.output_root, args.hand_side, args.use_full_pose)
        else:
            process_taco_dataset(args.data_root, args.output_root, args.hand_side, args.use_full_pose)
    elif args.hand_side == 'both':
        if args.multi_level:
            # 处理左手
            left_output_dir = os.path.join(args.output_root, 'left_hand')
            process_multi_level_dataset(args.data_root, left_output_dir, 'left', args.use_full_pose)
            
            # 处理右手
            right_output_dir = os.path.join(args.output_root, 'right_hand')
            process_multi_level_dataset(args.data_root, right_output_dir, 'right', args.use_full_pose)
        else:
            # 处理左手
            left_output_dir = os.path.join(args.output_root, 'left_hand')
            process_taco_dataset(args.data_root, left_output_dir, 'left', args.use_full_pose)
            
            # 处理右手
            right_output_dir = os.path.join(args.output_root, 'right_hand')
            process_taco_dataset(args.data_root, right_output_dir, 'right', args.use_full_pose)
    
    print("数据集处理完成！")

if __name__ == '__main__':
    main() 