#!/usr/bin/env python3
import os
import h5py
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

def find_all_hdf5_files(data_root: str) -> List[str]:
    """递归查找所有HDF5文件"""
    hdf5_files = []
    
    for root, dirs, files in os.walk(data_root):
        for file in files:
            if file.endswith('.hdf5'):
                full_path = os.path.join(root, file)
                hdf5_files.append(full_path)
    
    return sorted(hdf5_files)

def get_relative_path(full_path: str, data_root: str) -> str:
    """获取相对于数据根目录的路径"""
    try:
        return os.path.relpath(full_path, data_root)
    except ValueError:
        return full_path

def check_camera_intrinsic(hdf5_path: str) -> Dict:
    """检查单个HDF5文件中的camera/intrinsic数据"""
    result = {
        'file_path': hdf5_path,
        'exists': False,
        'shape': None,
        'has_zero_in_shape': False,
        'data': None,
        'error': None
    }
    
    if not os.path.isfile(hdf5_path):
        result['error'] = 'File not found'
        return result
    
    try:
        with h5py.File(hdf5_path, 'r') as f:
            # 检查camera/intrinsic是否存在
            if 'camera' in f and 'intrinsic' in f['camera']:
                result['exists'] = True
                intrinsic_data = f['camera']['intrinsic']
                result['shape'] = intrinsic_data.shape
                
                # 检查shape中是否有0
                result['has_zero_in_shape'] = any(dim == 0 for dim in intrinsic_data.shape)
                
                # 如果shape不为空，读取数据
                if not result['has_zero_in_shape']:
                    result['data'] = intrinsic_data[:]
                else:
                    result['data'] = None
            else:
                result['exists'] = False
                
    except Exception as e:
        result['error'] = str(e)
    
    return result

def analyze_intrinsics(data_root: str):
    """分析所有HDF5文件中的camera/intrinsic数据"""
    print(f"开始递归检查 {data_root} 中的所有HDF5文件...")
    
    # 统计信息
    total_files = 0
    files_with_intrinsic = 0
    files_with_zero_shape = 0
    files_with_errors = 0
    
    # 收集所有非零形状的内参数据
    all_intrinsics = []
    shape_counts = defaultdict(int)
    
    # 递归查找所有HDF5文件
    hdf5_files = find_all_hdf5_files(data_root)
    print(f"找到 {len(hdf5_files)} 个HDF5文件")
    
    for hdf5_path in hdf5_files:
        relative_path = get_relative_path(hdf5_path, data_root)
        total_files += 1
        
        result = check_camera_intrinsic(hdf5_path)
        
        if result['error']:
            files_with_errors += 1
            print(f"  错误 {relative_path}: {result['error']}")
            continue
        
        if not result['exists']:
            print(f"  无内参 {relative_path}: camera/intrinsic 不存在")
            continue
        
        files_with_intrinsic += 1
        shape_counts[result['shape']] += 1
        
        if result['has_zero_in_shape']:
            files_with_zero_shape += 1
            print(f"  零形状 {relative_path}: shape = {result['shape']}")
        else:
            # 收集非零形状的数据
            if result['data'] is not None:
                all_intrinsics.append({
                    'file': relative_path,
                    'shape': result['shape'],
                    'data': result['data']
                })
                print(f"  正常 {relative_path}: shape = {result['shape']}")
    
    # 检查内参一致性 - 只关注有内参的文件
    if all_intrinsics:
        print(f"\n=== 内参一致性检查 ===")
        print(f"检查 {len(all_intrinsics)} 个有内参的文件...")
        
        # 收集所有唯一的内参数据
        unique_intrinsics = []
        
        for item in all_intrinsics:
            # 检查是否已经存在相同的内参
            is_duplicate = False
            for existing in unique_intrinsics:
                if (item['shape'] == existing['shape'] and 
                    np.allclose(item['data'], existing['data'], rtol=1e-6, atol=1e-8)):
                    existing['files'].append(item['file'])
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_intrinsics.append({
                    'data': item['data'],
                    'shape': item['shape'],
                    'files': [item['file']]
                })
        
        print(f"\n发现 {len(unique_intrinsics)} 种不同的内参:")
        
        if len(unique_intrinsics) == 1:
            print("✓ 所有有内参的文件数据相同")
            intrinsic = unique_intrinsics[0]
            print(f"  形状: {intrinsic['shape']}")
            print(f"  数据: {intrinsic['data']}")
            print(f"  文件数量: {len(intrinsic['files'])}")
        else:
            print("✗ 发现多种不同的内参数据:")
            for i, intrinsic in enumerate(unique_intrinsics, 1):
                print(f"\n  内参类型 {i}:")
                print(f"    形状: {intrinsic['shape']}")
                print(f"    数据: {intrinsic['data']}")
                print(f"    文件数量: {len(intrinsic['files'])}")
                print(f"    示例文件: {intrinsic['files'][0]}")
                if len(intrinsic['files']) > 1:
                    print(f"    (还有 {len(intrinsic['files'])-1} 个相同的文件)")
    else:
        print(f"\n没有找到有效的内参数据")
    
    # 简要统计
    print(f"\n=== 简要统计 ===")
    print(f"总HDF5文件: {total_files}")
    print(f"有内参文件: {files_with_intrinsic}")
    print(f"零形状文件: {files_with_zero_shape}")
    print(f"错误文件: {files_with_errors}")
    print(f"无内参文件: {total_files - files_with_intrinsic - files_with_errors}")

def main():
    import argparse
    parser = argparse.ArgumentParser(description='检查EgoDex数据集中的camera/intrinsic数据')
    parser.add_argument('--data_root', type=str, default='/share_data/datasets/EgoDex', 
                       help='EgoDex数据根目录')
    args = parser.parse_args()
    
    analyze_intrinsics(args.data_root)

if __name__ == '__main__':
    main() 