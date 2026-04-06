from manopth.manolayer import ManoLayer
import pickle
import torch
import torch.nn as nn
import numpy as np
import os
import glob
import argparse
from tqdm import tqdm

# Initialize PCA mode MANO layer (for computing PCA components)
manolayer_pca_right = ManoLayer(
    mano_root='/home/guantianrui/manopth/mano/models', 
    use_pca=True, 
    ncomps=15, 
    flat_hand_mean=True, 
    side='right',
    center_idx=0
)

# Initialize left hand PCA mode MANO layer
manolayer_pca_left = ManoLayer(
    mano_root='/home/guantianrui/manopth/mano/models', 
    use_pca=True, 
    ncomps=15, 
    flat_hand_mean=True, 
    side='left',
    center_idx=0
)

# Initialize 45D PCA mode MANO layer (for computing PCA components)
manolayer_pca_45d_right = ManoLayer(
    mano_root='/home/guantianrui/manopth/mano/models', 
    use_pca=True, 
    ncomps=45, 
    flat_hand_mean=True, 
    side='right',
    center_idx=0
)

manolayer_pca_45d_left = ManoLayer(
    mano_root='/home/guantianrui/manopth/mano/models', 
    use_pca=True, 
    ncomps=45, 
    flat_hand_mean=True, 
    side='left',
    center_idx=0
)

# Load hand_pose data
def load_hand_pose(pkl_path):
    with open(pkl_path, 'rb') as f:
        hand_info = pickle.load(f, encoding='latin1')
    return hand_info

# Convert to MANO hand model (supports left/right hands and 15D/45D PCA)
def convert_to_mano(hand_info, hand_side='right', use_full_pose=False):
    """
    Convert hand pose to MANO format
    
    Args:
        hand_info: Hand pose data dictionary
        hand_side: 'right' or 'left'
        use_full_pose: If True, use 45D PCA; if False, use 15D PCA
    """
    # Select the corresponding MANO layer
    if use_full_pose:
        manolayer_pca = manolayer_pca_45d_right if hand_side == 'right' else manolayer_pca_45d_left
        target_dim = 45
    else:
        manolayer_pca = manolayer_pca_right if hand_side == 'right' else manolayer_pca_left
        target_dim = 15
    
    # Extract parameters
    pose_coeff = hand_info['poseCoeff']  
    beta = hand_info['beta']             
    trans = hand_info['trans']           
    
    rot = pose_coeff[0:3].copy()
    pose_coeff[0:3] = 0
    # Convert to tensor
    theta = nn.Parameter(torch.FloatTensor(pose_coeff).unsqueeze(0))  # [1, 48]
    # Do not apply global rotation, set the first 3 global rotation parameters to 0
    beta = nn.Parameter(torch.FloatTensor(beta).unsqueeze(0))         # [1, 10]
    trans = nn.Parameter(torch.FloatTensor(trans).unsqueeze(0))       # [1, 3]
    global_rot = nn.Parameter(torch.FloatTensor(rot).unsqueeze(0))       # [1, 3]
    
    # Compute PCA components
    # Extract the joint parameters from 45-dimensional original axis-angle parameters
    joint_params = theta[:, 3:]  # [1, 45] - 45-dimensional original axis-angle parameters
    
    # 批量计算PCA分量
    pca_components = manolayer_pca.th_comps  # [45, 45] - 完整PCA基矩阵
    pca_components_tensor = torch.inverse(pca_components)  # [45, 45]
    if use_full_pose:
        target_dim = 45
    else:
        target_dim = 15
    
    pca_coeffs = joint_params.mm(pca_components_tensor)  # [1, 45]
    pca_coeffs = pca_coeffs[:, :target_dim]
    
    # Create a temporary MANO layer without center_idx to get auto-center joint positions
    manolayer_auto_center = ManoLayer(
        mano_root='/home/guantianrui/manopth/mano/models', 
        use_pca=True, 
        ncomps=target_dim, 
        flat_hand_mean=True, 
        side=hand_side
    )
    
    # Calculate center offset correction for global translation
    with torch.no_grad():
        coeffs = torch.cat([global_rot, pca_coeffs], dim=1)
        # Get joint[0] position from auto-center MANO (original coordinate system)
        _, joints_auto = manolayer_auto_center(coeffs, beta)
        
        # Calculate the offset
        center_offset = joints_auto[:, 0]
        
        center_offset = center_offset / 1000.0
        
    # Correct the global translation
    corrected_trans = trans
    # corrected_trans = trans + center_offset.unsqueeze(0)
    # if torch.min(corrected_trans - center_offset.unsqueeze(0)) < -10:
    #     print(torch.min(corrected_trans - center_offset.unsqueeze(0)))
    #     print(center_offset)
    #     print(corrected_trans)
    
    return {
        'pose_coeff': pca_coeffs.squeeze(0).detach().numpy(),   # Return PCA components
        'global_rot': global_rot.squeeze(0).detach().numpy(),  # Return 3-dimensional global rotation
        'trans': corrected_trans.squeeze(0).detach().numpy(),   # Return corrected 3-dimensional translation
        'beta': beta.squeeze(0).detach().numpy()                 # Return 10-dimensional shape parameters
    }

def process_hoi4d_dataset(data_root, output_root, which_hand, use_full_pose=False):
    """
    Process HOI4D dataset, convert hand data to MANO format
    
    Args:
        data_root: HOI4D dataset root directory
        output_root: Output directory
        which_hand: 'left' or 'right'
        use_full_pose: If True, use 45D PCA; if False, use 15D PCA
    """
    # Create output directory
    os.makedirs(output_root, exist_ok=True)
    
    # Find all pkl files (hand pose data)
    pkl_files = glob.glob(os.path.join(data_root, "**/*.pickle"), recursive=True)
    print(f"Found {len(pkl_files)} pickle files")
    
    if len(pkl_files) == 0:
        print(f"Warning: No pickle files found in {data_root}")
        return
    
    processed_count = 0
    error_count = 0
    
    for pkl_file in tqdm(pkl_files, desc=f"Processing {which_hand} hand files"):
        try:
            # Load hand data
            hand_info = load_hand_pose(pkl_file)
            
            # Check data format
            if 'poseCoeff' in hand_info and 'beta' in hand_info and 'trans' in hand_info:
                result = convert_to_mano(hand_info, which_hand, use_full_pose)
                
                # Generate output file path
                rel_path = os.path.relpath(pkl_file, data_root)
                suffix = "_mano_45d.npy" if use_full_pose else "_mano_15d.npy"
                output_path = os.path.join(output_root, rel_path.replace('.pickle', suffix))
                
                # Create output directory
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                
                # Save result
                np.save(output_path, result)
                processed_count += 1
                
            else:
                print(f"Skipping file {pkl_file}: incorrect data format")
                continue
            
        except Exception as e:
            print(f"Error processing file {pkl_file}: {e}")
            error_count += 1
            continue
    
    print(f"Processing completed for {which_hand} hand:")
    print(f"  - Successfully processed: {processed_count} files")
    print(f"  - Errors: {error_count} files")

if __name__ == '__main__':
    # Set data paths
    parser = argparse.ArgumentParser(description='Convert HOI4D hand pose to PCA components')
    parser.add_argument('--data_root', type=str, default="/share_data/datasets/hoi4d/Hand_pose/",
                       help='HOI4D dataset root directory')
    parser.add_argument('--output_root', type=str, default="/share_data/datasets/hoi4d/mano_hand_pose/",
                       help='Output directory')
    parser.add_argument('--use_full_pose', action='store_true',
                       help='Use 45D PCA instead of 15D PCA')
    parser.add_argument('--hand_side', type=str, default='both',
                       choices=['left', 'right', 'both'],
                       help='Hand side to process: left, right, or both')
    
    args = parser.parse_args()
    
    print(f"Starting HOI4D dataset processing...")
    print(f"Data root: {args.data_root}")
    print(f"Output root: {args.output_root}")
    print(f"Hand side: {args.hand_side}")
    print(f"Use full pose (45D): {args.use_full_pose}")
    print("-" * 50)
    
    # Process dataset
    if args.hand_side == 'right' or args.hand_side == 'both':
        print("Processing right hand data...")
        data_root = os.path.join(args.data_root, "handpose_right_hand")
        output_root = os.path.join(args.output_root, "right_hand")
        process_hoi4d_dataset(data_root, output_root, "right", args.use_full_pose)
        print()
    
    if args.hand_side == 'left' or args.hand_side == 'both':
        print("Processing left hand data...")
        data_root = os.path.join(args.data_root, "handpose_left_hand")
        output_root = os.path.join(args.output_root, "left_hand")
        process_hoi4d_dataset(data_root, output_root, "left", args.use_full_pose)
        print()
    
    print("=" * 50)
    print("Dataset processing completed!")