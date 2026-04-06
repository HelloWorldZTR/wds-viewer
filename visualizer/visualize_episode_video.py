#!/usr/bin/env python3
import os
import sys
import argparse
import numpy as np
import zarr
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import cv2
from tqdm import tqdm

AXIS_BASE = np.array([[0, 0, 1, 0],
                      [-1, 0, 0, 0],
                      [0, -1, 0, 0],
                      [0, 0, 0, 1]], dtype=np.float32)
AXIS_TRANSFORM = np.linalg.inv(AXIS_BASE).astype(np.float32)

def rot6_to_rotmat(r6: np.ndarray) -> np.ndarray:
    a1 = r6[:3]
    a2 = r6[3:6]
    b1 = a1 / (np.linalg.norm(a1) + 1e-8)
    a2 = a2 - np.dot(b1, a2) * b1
    b2 = a2 / (np.linalg.norm(a2) + 1e-8)
    b3 = np.cross(b1, b2)
    R = np.stack([b1, b2, b3], axis=1)
    return R.astype(np.float32)


def rotmat_to_axisangle(R: np.ndarray) -> np.ndarray:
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


def try_import_manolayer(candidates):
    for cand in candidates:
        if not cand:
            continue
        try:
            sys.path.insert(0, cand)
            from manopth.manolayer import ManoLayer
            print(f"Successfully imported ManoLayer from {cand}")
            return cand, ManoLayer
        except ImportError:
            pass
    raise ImportError("Failed to import ManoLayer from any candidate path")


def plot_mano_on_axes(ax, vertices, faces, color='blue', alpha=0.7):
    mesh = Poly3DCollection(vertices[faces], alpha=alpha, facecolor=color, edgecolor='none')
    ax.add_collection3d(mesh)


def parse_intrinsics(intrinsics):
    if intrinsics is None:
        return None
    intrinsics = np.asarray(intrinsics, dtype=np.float32)
    if intrinsics.shape == (3, 3):
        return intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    if intrinsics.shape == (9,):
        intrinsics = intrinsics.reshape(3, 3)
        intrinsics = intrinsics.copy()
        return intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
    if intrinsics.shape == (4, ):
        return intrinsics[0], intrinsics[1], intrinsics[2], intrinsics[3]
    print(f"Invalid intrinsics shape: {intrinsics.shape}")
    return None


def project_points(pts_cam: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    zs = pts_cam[:, 2] + 1e-8
    us = fx * (pts_cam[:, 0] / zs) + cx
    vs = fy * (pts_cam[:, 1] / zs) + cy
    return np.stack([us, vs], axis=1)


def visualize_frame(idx, img_arr, instr_arr, state_hand, state_wrist, state_shape, 
                   extrinsic_ds, intrinsic_ds, mano_layers, faces, args,
                   episode_ends=None, episode_names=None, global_3d_bounds=None):
    """可视化单个帧并返回图像数组"""
    import cv2  # 确保在函数内部可以使用 cv2
    
    img = img_arr[idx]
    H, W = img.shape[0], img.shape[1]
    
    # 处理指令数据，限制文本长度以保持布局一致
    if len(instr_arr.shape) == 2 and instr_arr.shape[1] == 5:
        # HOI4D segmented format
        if episode_ends is not None:
            episode_idx = np.searchsorted(episode_ends, idx + 1)
            if episode_idx < len(instr_arr):
                instr = instr_arr[episode_idx]
                instr_text = ' | '.join([s for s in instr if s.strip()])
            else:
                instr_text = "No instruction"
        else:
            instr_text = "No instruction"
    else:
        # TACO format
        if len(instr_arr.shape) == 1:
            instr_text = instr_arr[idx] if idx < len(instr_arr) else "No instruction"
        else:
            instr = instr_arr[idx] if idx < len(instr_arr) else ["No instruction"]
            instr_text = ' | '.join([s for s in instr if s.strip()])
    
    # 限制指令文本长度，确保布局一致
    max_instr_len = 60  # 固定最大长度
    if len(instr_text) > max_instr_len:
        instr_text = instr_text[:max_instr_len] + "..."
    
    # 获取手部数据
    state_hand_frame = state_hand[idx]
    state_wrist_frame = state_wrist[idx]
    
    # 分离左右手数据
    pose_dim = state_hand_frame.shape[0] // 2
    L_pose = state_hand_frame[:pose_dim]
    R_pose = state_hand_frame[pose_dim:]
    
    # 分离手腕数据 (wrist: [t3_left, t3_right, rot6_left, rot6_right])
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
    if state_shape is not None and idx < state_shape.shape[0]:
        shape_frame = state_shape[idx]
        L_shape = shape_frame[:10]
        R_shape = shape_frame[10:]
    else:
        L_shape = None
        R_shape = None
    
    # 生成 MANO 顶点
    def mano_vertices_from_params(mano_layer, pose_params: np.ndarray, global_r_aa: np.ndarray, trans: np.ndarray, shape_params: np.ndarray = None) -> np.ndarray:
        import torch
        if pose_params.shape[-1] == 15:
            theta = np.concatenate([global_r_aa.reshape(1, 3), pose_params.reshape(1, 15)], axis=1)
        else:
            theta = np.concatenate([global_r_aa.reshape(1, 3), pose_params.reshape(1, 45)], axis=1)
        theta_t = torch.from_numpy(theta).float()
        
        if shape_params is not None:
            beta_t = torch.from_numpy(shape_params.reshape(1, 10)).float()
        else:
            beta_t = torch.zeros((1, 10), dtype=torch.float32)
            
        verts, joints = mano_layer(theta_t, beta_t)
        verts_np = verts.detach().cpu().numpy()[0] / 1000.0
        verts_np = verts_np + trans.reshape(1, 3)
        return verts_np.astype(np.float32)
    
    def mano_joints_from_params(mano_layer, pose_params: np.ndarray, global_r_aa: np.ndarray, trans: np.ndarray, shape_params: np.ndarray = None) -> np.ndarray:
        import torch
        if pose_params.shape[-1] == 15:
            theta = np.concatenate([global_r_aa.reshape(1, 3), pose_params.reshape(1, 15)], axis=1)
        else:
            theta = np.concatenate([global_r_aa.reshape(1, 3), pose_params.reshape(1, 45)], axis=1)
        theta_t = torch.from_numpy(theta).float()
        
        if shape_params is not None:
            beta_t = torch.from_numpy(shape_params.reshape(1, 10)).float()
        else:
            beta_t = torch.zeros((1, 10), dtype=torch.float32)
            
        verts, joints = mano_layer(theta_t, beta_t)
        joints_np = joints.detach().cpu().numpy()[0] / 1000.0
        joints_np = joints_np + trans.reshape(1, 3)
        return joints_np.astype(np.float32)
    
    L_verts_world = mano_vertices_from_params(mano_layers['left'], L_pose, L_aa, Lt3, L_shape)
    R_verts_world = mano_vertices_from_params(mano_layers['right'], R_pose, R_aa, Rt3, R_shape)
    L_joints_world = mano_joints_from_params(mano_layers['left'], L_pose, L_aa, Lt3, L_shape)
    R_joints_world = mano_joints_from_params(mano_layers['right'], R_pose, R_aa, Rt3, R_shape)
    
    # 创建图像，使用严格的固定尺寸控制
    plt.ioff()  # 关闭交互模式
    fig = plt.figure(figsize=(16, 8), dpi=100)
    fig.set_size_inches(16, 8, forward=True)  # 强制设置尺寸
    
    # 使用固定的子图位置，避免动态布局
    ax1 = plt.axes([0.05, 0.1, 0.4, 0.8])  # [left, bottom, width, height]
    ax1.imshow(img)
    # 使用固定长度的标题，避免文本长度影响布局
    title_text = f'Frame {idx:06d}\n{instr_text}'
    ax1.set_title(title_text, fontsize=10, pad=10)
    ax1.axis('off')
    
    if args.camera_view:
        # 获取相机参数
        fx, fy, cx, cy = 384.0, 384.0, 192.0, 192.0  # 默认值
        
        if intrinsic_ds is not None and idx < intrinsic_ds.shape[0]:
            parsed = parse_intrinsics(intrinsic_ds[idx])
            if parsed:
                fx, fy, cx, cy = parsed
        
        # 获取外参
        if extrinsic_ds is not None and idx < extrinsic_ds.shape[0]:
            extr_flat = extrinsic_ds[idx]
            extr_mat = extr_flat.reshape(4, 4)
            R_wc = extr_mat[:3, :3]
            t_wc = extr_mat[:3, 3]
        else:
            R_wc = np.eye(3, dtype=np.float32)
            t_wc = np.zeros(3, dtype=np.float32)
        
        # 投影并绘制
        for verts_world, color in [(L_verts_world, 'cyan'), (R_verts_world, 'yellow')]:
            verts_cam = (R_wc @ verts_world.T).T + t_wc.reshape(1, 3)
            uv = project_points(verts_cam, fx, fy, cx, cy)
            mask = verts_cam[:, 2] > 1e-6
            uv = uv[mask]
            ax1.scatter(uv[:, 0], uv[:, 1], s=1.0, c=color, alpha=0.8)
        
        # 绘制关节点
        thumb_indices = [0, 1, 2, 3, 4]
        for joints_world, base_color, thumb_color in [(L_joints_world, 'blue', 'green'), 
                                                     (R_joints_world, 'red', 'orange')]:
            joints_cam = (R_wc @ joints_world.T).T + t_wc.reshape(1, 3)
            uv = project_points(joints_cam, fx, fy, cx, cy)
            
            for i in thumb_indices:
                if joints_cam[i, 2] > 1e-6:
                    ax1.scatter(uv[i, 0], uv[i, 1], s=20.0, c=thumb_color, alpha=0.9, marker='o', edgecolors='black', linewidths=0.5)
            
            for i in range(5, 21):
                if i < len(joints_cam) and joints_cam[i, 2] > 1e-6:
                    ax1.scatter(uv[i, 0], uv[i, 1], s=10.0, c=base_color, alpha=0.8, marker='o')
        
        # 使用固定位置的第二个子图
        ax2 = plt.axes([0.55, 0.1, 0.4, 0.8])  # [left, bottom, width, height]
        ax2.axis('off')
        ax2.text(0.5, 0.5, 'Camera-view overlay\nshown on the left image', 
                ha='center', va='center', fontsize=12)
    else:
        # 3D 渲染 - 使用固定位置和固定坐标范围
        ax2 = plt.axes([0.55, 0.1, 0.4, 0.8], projection='3d')
        title = 'Reconstructed MANO (world frame)'

        plot_mano_on_axes(ax2, L_verts_world, faces, color='#8ecae6')
        plot_mano_on_axes(ax2, R_verts_world, faces, color='#ffb703')
        
        # 使用全局3D边界或计算当前帧边界
        if global_3d_bounds is not None:
            center, extent = global_3d_bounds
        else:
            all_pts = np.concatenate([L_verts_world, R_verts_world], axis=0)
            mins = all_pts.min(axis=0)
            maxs = all_pts.max(axis=0)
            center = (mins + maxs) / 2.0
            extent = (maxs - mins).max() * 0.6 + 1e-3
        
        # 设置固定的坐标轴范围
        ax2.set_xlim(center[0] - extent, center[0] + extent)
        ax2.set_ylim(center[1] - extent, center[1] + extent)
        ax2.set_zlim(center[2] - extent, center[2] + extent)
        ax2.set_box_aspect([1, 1, 1])
        ax2.set_title(title, fontsize=10, pad=10)

    # 不使用任何自动布局调整，保持固定的子图位置
    # plt.subplots_adjust() 和 tight_layout() 都可能导致尺寸变化，所以避免使用
    
    # 强制设置画布的像素尺寸
    expected_width, expected_height = 1600, 800
    fig.set_size_inches(expected_width/100, expected_height/100, forward=True)
    
    # 将图像转换为数组
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    width, height = fig.canvas.get_width_height()
    
    # 验证尺寸并强制调整（如果需要）
    if width != expected_width or height != expected_height:
        print(f"Warning: Canvas size mismatch at frame {idx}. Got ({width}, {height}), expected ({expected_width}, {expected_height})")
        # 先reshape到实际尺寸，然后resize到期望尺寸
        buf = buf.reshape((height, width, 3))
        buf = cv2.resize(buf, (expected_width, expected_height))
    else:
        buf = buf.reshape((height, width, 3))
    
    plt.close(fig)
    
    return buf


def main():
    parser = argparse.ArgumentParser(description='Visualize an entire episode from TACO/EgoDex Zarr and create a video')
    parser.add_argument('--zarr', type=str, required=True, help='Path to zarr store')
    parser.add_argument('--mano_root', type=str, default='/home/guantianrui/manopth/mano/models', help='MANO model directory')
    parser.add_argument('--manopth_path', type=str, default='/home/guantianrui/manopth', help='Path to local manopth repo')
    parser.add_argument('--episode_idx', type=int, default=0, help='Episode index to visualize')
    parser.add_argument('--output_video', type=str, default='episode.mp4', help='Output video path (e.g., episode.mp4)')
    parser.add_argument('--camera_view', action='store_true', help='Project MANO meshes to image using camera intrinsics')
    parser.add_argument('--use_full_pose', action='store_true', help='Use full 45-dim MANO pose parameters')
    parser.add_argument('--fps', type=int, default=30, help='Video frame rate (default: 30)')
    parser.add_argument('--max_frames', type=int, default=-1, help='Maximum frames to process (-1 for all)')
    args = parser.parse_args()

    # 导入 MANO
    repo = args.manopth_path.strip()
    parent = os.path.dirname(os.path.normpath(repo)) if repo else ''
    subpkg = os.path.join(repo, 'manopth') if repo else ''
    candidates = [repo, parent, subpkg, '/home/guantianrui']
    modname, ManoLayer = try_import_manolayer(candidates)

    import torch

    def build_mano_layer(mano_root: str, side: str, use_pca: bool = True) -> ManoLayer:
        if use_pca:
            return ManoLayer(mano_root=mano_root, use_pca=True, ncomps=15, flat_hand_mean=True, side=side, center_idx=0)
        else:
            return ManoLayer(mano_root=mano_root, use_pca=True, ncomps=45, flat_hand_mean=True, side=side, center_idx=0)

    # 加载数据
    store = zarr.DirectoryStore(args.zarr)
    root = zarr.group(store=store, overwrite=False)
    data = root['data']

    img_arr = data['image']
    instr_arr = data['instruction']
    state_hand = data['state']['hand']
    state_wrist = data['state']['wrist']
    state_shape = data['state'].get('shape', None)

    extrinsic_ds = data.get('extrinsic', None)
    intrinsic_ds = data.get('intrinsic', None)

    # 获取 episode 信息
    episode_ends = None
    episode_names = None
    if 'meta' in root:
        meta = root['meta']
        if 'episode_ends' in meta:
            episode_ends = meta['episode_ends'][:]
        if 'episode_names' in meta:
            episode_names = meta['episode_names'][:]

    if episode_ends is None:
        print("No episode metadata found, treating entire dataset as one episode")
        start_idx = 0
        end_idx = len(img_arr)
        episode_name = "full_dataset"
    else:
        if args.episode_idx >= len(episode_ends):
            print(f"Episode index {args.episode_idx} out of range (max: {len(episode_ends)-1})")
            return
        
        start_idx = 0 if args.episode_idx == 0 else episode_ends[args.episode_idx - 1]
        end_idx = episode_ends[args.episode_idx]
        episode_name = episode_names[args.episode_idx] if episode_names is not None else f"episode_{args.episode_idx}"

    print(f"Processing episode {args.episode_idx}: {episode_name}")
    print(f"Frame range: {start_idx} to {end_idx} ({end_idx - start_idx} frames)")

    # 限制帧数
    if args.max_frames > 0 and (end_idx - start_idx) > args.max_frames:
        end_idx = start_idx + args.max_frames
        print(f"Limited to {args.max_frames} frames: {start_idx} to {end_idx}")

    # 创建 MANO layers
    mano_layers = {
        'left': build_mano_layer(args.mano_root, 'left', not args.use_full_pose),
        'right': build_mano_layer(args.mano_root, 'right', not args.use_full_pose)
    }

    # 获取 MANO faces
    faces = mano_layers['left'].th_faces.detach().cpu().numpy()

    # 预计算全局3D边界，确保所有帧使用相同的坐标轴范围
    global_3d_bounds = None
    if not args.camera_view:
        print("Pre-computing global 3D bounds for consistent axis ranges...")
        all_vertices = []
        
        # 采样一些帧来估算全局边界（避免处理所有帧）
        sample_indices = list(range(start_idx, end_idx, max(1, (end_idx - start_idx) // 20)))
        
        for sample_idx in sample_indices:
            # 重复之前的MANO计算逻辑
            state_hand_frame = state_hand[sample_idx]
            state_wrist_frame = state_wrist[sample_idx]
            
            pose_dim = state_hand_frame.shape[0] // 2
            L_pose = state_hand_frame[:pose_dim]
            R_pose = state_hand_frame[pose_dim:]
            
            Lt3 = state_wrist_frame[:3]
            Rt3 = state_wrist_frame[3:6]
            L_rot6 = state_wrist_frame[6:12]
            R_rot6 = state_wrist_frame[12:18]
            
            L_rotmat = rot6_to_rotmat(L_rot6)
            R_rotmat = rot6_to_rotmat(R_rot6)
            L_aa = rotmat_to_axisangle(L_rotmat)
            R_aa = rotmat_to_axisangle(R_rotmat)
            
            if state_shape is not None and sample_idx < state_shape.shape[0]:
                shape_frame = state_shape[sample_idx]
                L_shape = shape_frame[:10]
                R_shape = shape_frame[10:]
            else:
                L_shape = None
                R_shape = None
            
            # 生成顶点
            def mano_vertices_from_params_sample(mano_layer, pose_params, global_r_aa, trans, shape_params=None):
                import torch
                if pose_params.shape[-1] == 15:
                    theta = np.concatenate([global_r_aa.reshape(1, 3), pose_params.reshape(1, 15)], axis=1)
                else:
                    theta = np.concatenate([global_r_aa.reshape(1, 3), pose_params.reshape(1, 45)], axis=1)
                theta_t = torch.from_numpy(theta).float()
                
                if shape_params is not None:
                    beta_t = torch.from_numpy(shape_params.reshape(1, 10)).float()
                else:
                    beta_t = torch.zeros((1, 10), dtype=torch.float32)
                    
                verts, joints = mano_layer(theta_t, beta_t)
                verts_np = verts.detach().cpu().numpy()[0] / 1000.0
                verts_np = verts_np + trans.reshape(1, 3)
                return verts_np.astype(np.float32)
            
            L_verts = mano_vertices_from_params_sample(mano_layers['left'], L_pose, L_aa, Lt3, L_shape)
            R_verts = mano_vertices_from_params_sample(mano_layers['right'], R_pose, R_aa, Rt3, R_shape)
            
            all_vertices.extend([L_verts, R_verts])
        
        # 计算全局边界
        if all_vertices:
            all_pts = np.concatenate(all_vertices, axis=0)
            mins = all_pts.min(axis=0)
            maxs = all_pts.max(axis=0)
            center = (mins + maxs) / 2.0
            extent = (maxs - mins).max() * 0.7 + 0.01  # 稍微增加边界
            global_3d_bounds = (center, extent)
            print(f"Global 3D bounds computed: center={center}, extent={extent}")

    # 预先确定视频尺寸（基于固定的 matplotlib 图像尺寸）
    # figsize=(16, 8), dpi=100 -> width=1600, height=800
    video_width, video_height = 1600, 800
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output_video, fourcc, args.fps, (video_width, video_height))

    # 处理所有帧
    print(f"Generating video frames...")
    for idx in tqdm(range(start_idx, end_idx)):
        frame_rgb = visualize_frame(idx, img_arr, instr_arr, state_hand, state_wrist, state_shape,
                                   extrinsic_ds, intrinsic_ds, mano_layers, faces, args,
                                   episode_ends, episode_names, global_3d_bounds)
        
        # 确保帧尺寸正确
        if frame_rgb.shape[:2] != (video_height, video_width):
            print(f"Warning: Frame {idx} has unexpected size {frame_rgb.shape[:2]}, expected ({video_height}, {video_width})")
            # 调整尺寸
            frame_rgb = cv2.resize(frame_rgb, (video_width, video_height))
        
        # 转换为 BGR (OpenCV 格式)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)

    out.release()
    print(f"Video saved to: {args.output_video}")


if __name__ == '__main__':
    main() 