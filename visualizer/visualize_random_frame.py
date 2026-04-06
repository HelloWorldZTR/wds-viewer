#!/usr/bin/env python3
import os
import sys
import argparse
import random
import numpy as np
import zarr
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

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


def rotation_diff_axis_angle(Ra: np.ndarray, Rb: np.ndarray) -> tuple:
    """Return (angle_deg, axis_vec) for Rdiff = Ra @ Rb^T with robust axis for angles near 180."""
    Rdiff = Ra @ Rb.T
    tr = np.trace(Rdiff)
    c = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
    ang = float(np.degrees(np.arccos(c)))
    # Try standard axis from skew-symmetric part
    axis = np.array([
        Rdiff[2, 1] - Rdiff[1, 2],
        Rdiff[0, 2] - Rdiff[2, 0],
        Rdiff[1, 0] - Rdiff[0, 1],
    ], dtype=np.float64)
    n = np.linalg.norm(axis)
    if n > 1e-8:
        axis = (axis / n).astype(np.float32)
    else:
        # Fallback: eigenvector with eigenvalue ~1
        vals, vecs = np.linalg.eig(Rdiff)
        idx = int(np.argmin(np.abs(vals - 1.0)))
        axis = np.real(vecs[:, idx])
        axis = (axis / (np.linalg.norm(axis) + 1e-8)).astype(np.float32)
    return ang, axis


def plot_mano_on_axes(ax, verts: np.ndarray, faces: np.ndarray, color: str):
    mesh = Poly3DCollection(verts[faces], alpha=0.7)
    mesh.set_facecolor(color)
    mesh.set_edgecolor('k')
    mesh.set_linewidth(0.2)
    ax.add_collection3d(mesh)


def try_import_manolayer(candidates: list):
    last_err = None
    for p in candidates:
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
        try:
            from manopth.manolayer import ManoLayer  # noqa: F401
            return 'manopth.manolayer', ManoLayer
        except Exception as e:
            last_err = e
        try:
            from manopth.manopth.manolayer import ManoLayer  # noqa: F401
            return 'manopth.manopth.manolayer', ManoLayer
        except Exception as e:
            last_err = e
    raise last_err if last_err else ImportError('Failed to import manopth ManoLayer')


def load_intrinsics(path: str) -> tuple:
    # load numpy
    intrinsics = np.load(path)
    if intrinsics.shape == (4, 4):
        intrinsics = intrinsics[:3, :3]
    if intrinsics.shape == (3, 3):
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

def rot_axis_angle(R):
    tr = np.trace(R)
    c = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
    angle = float(np.arccos(c))
    axis = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]], dtype=np.float64)
    n = np.linalg.norm(axis) + 1e-12
    axis = (axis / n).astype(np.float64)
    return axis, angle  # angle in radians

def main():
    parser = argparse.ArgumentParser(description='Visualize a random TACO Zarr frame (image + instruction + MANO hands). Camera intrinsics are automatically read from zarr data when available.')
    parser.add_argument('--zarr', type=str, required=True, help='Path to TACO zarr store')
    parser.add_argument('--mano_root', type=str, default='/home/guantianrui/manopth/mano/models', help='MANO model directory')
    parser.add_argument('--manopth_path', type=str, default='/home/guantianrui/manopth', help='Path to local manopth repo or its parent (added to sys.path)')
    parser.add_argument('--index', type=int, default=-1, help='Specific frame index to visualize (default random)')
    parser.add_argument('--save', type=str, default='', help='If set, save visualization to this path instead of showing')
    parser.add_argument('--camera_view', action='store_true', help='Project MANO meshes to image using camera intrinsics and overlay')
    parser.add_argument('--coord_frame', type=str, default='world', choices=['world', 'camera'], help='3D rendering frame when not overlaying')
    parser.add_argument('--intrinsic_path', type=str, default='', help='Path to intrinsics text (fx fy cx cy) - used as fallback if zarr has no intrinsic data')
    parser.add_argument('--fx', type=float, default=0, help='fx if no intrinsic data available (lowest priority)')
    parser.add_argument('--fy', type=float, default=0, help='fy if no intrinsic data available (lowest priority)')
    parser.add_argument('--cx', type=float, default=0, help='cx if no intrinsic data available (lowest priority)')
    parser.add_argument('--cy', type=float, default=0, help='cy if no intrinsic data available (lowest priority)')
    parser.add_argument('--use_full_pose', action='store_true', help='Use full 45-dim MANO pose parameters instead of 15-dim PCA')
    args = parser.parse_args()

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

    def mano_vertices_from_params(mano_layer, pose_params: np.ndarray, global_r_aa: np.ndarray, trans: np.ndarray, shape_params: np.ndarray = None) -> np.ndarray:
        # pose_params can be either 15-dim (PCA) or 45-dim (full)
        if pose_params.shape[-1] == 15:
            theta = np.concatenate([global_r_aa.reshape(1, 3), pose_params.reshape(1, 15)], axis=1)
        else:  # 45-dim
            theta = np.concatenate([global_r_aa.reshape(1, 3), pose_params.reshape(1, 45)], axis=1)
        theta_t = torch.from_numpy(theta).float()
        
        # Use provided shape parameters or default to zeros
        if shape_params is not None:
            beta_t = torch.from_numpy(shape_params.reshape(1, 10)).float()
        else:
            beta_t = torch.zeros((1, 10), dtype=torch.float32)
            
        verts, joints = mano_layer(theta_t, beta_t)
        verts_np = verts.detach().cpu().numpy()[0] / 1000.0
        verts_np = verts_np + trans.reshape(1, 3)
        return verts_np.astype(np.float32)

    def mano_joints_from_params(mano_layer, pose_params: np.ndarray, global_r_aa: np.ndarray, trans: np.ndarray, shape_params: np.ndarray = None) -> np.ndarray:
        # pose_params can be either 15-dim (PCA) or 45-dim (full)
        if pose_params.shape[-1] == 15:
            theta = np.concatenate([global_r_aa.reshape(1, 3), pose_params.reshape(1, 15)], axis=1)
        else:  # 45-dim
            theta = np.concatenate([global_r_aa.reshape(1, 3), pose_params.reshape(1, 45)], axis=1)
        theta_t = torch.from_numpy(theta).float()
        
        # Use provided shape parameters or default to zeros
        if shape_params is not None:
            beta_t = torch.from_numpy(shape_params.reshape(1, 10)).float()
        else:
            beta_t = torch.zeros((1, 10), dtype=torch.float32)
            
        verts, joints = mano_layer(theta_t, beta_t)
        joints_np = joints.detach().cpu().numpy()[0] / 1000.0
        joints_np = joints_np + trans.reshape(1, 3)
        return joints_np.astype(np.float32)

    store = zarr.DirectoryStore(args.zarr)
    root = zarr.group(store=store, overwrite=False)
    data = root['data']

    img_arr = data['image']
    instr_arr = data['instruction']
    state_hand = data['state']['hand']
    state_wrist = data['state']['wrist']
    # Try to load shape data if available
    state_shape = data['state'].get('shape', None)

    # Print array shapes for debugging
    print(f"Array shapes:")
    print(f"  image: {img_arr.shape}")
    print(f"  instruction: {instr_arr.shape}")
    print(f"  state/hand: {state_hand.shape}")
    print(f"  state/wrist: {state_wrist.shape}")
    if state_shape is not None:
        print(f"  state/shape: {state_shape.shape}")
    
    # Check if we have episode metadata
    if 'meta' in root:
        meta = root['meta']
        print(f"Meta keys: {list(meta.keys())}")
        if 'episode_ends' in meta:
            episode_ends = meta['episode_ends'][:]
            print(f"Episode ends: {episode_ends.shape}, first few: {episode_ends[:5]}")
        if 'episode_names' in meta:
            episode_names = meta['episode_names'][:]
            print(f"Episode names: {episode_names.shape}, first few: {episode_names[:3]}")
    else:
        print("No meta group found in zarr")

    # extrinsic is optional but preferred for camera_view; assumed world->camera
    extrinsic_ds = data.get('extrinsic', None)
    # intrinsic data from zarr
    intrinsic_ds = data.get('intrinsic', None)
    if intrinsic_ds is not None:
        print(f"Found intrinsic data in zarr: shape={intrinsic_ds.shape}, dtype={intrinsic_ds.dtype}")
    else:
        print("No intrinsic data found in zarr, will use fallback sources")

    S = state_hand.shape[0]
    if S == 0:
        print('Empty dataset')
        return
    idx = args.index if args.index >= 0 else random.randrange(S)
    # idx = 13041
    
    offset = 0
    img = img_arr[idx + offset]
    H, W = img.shape[0], img.shape[1]
    # Check if this is HOI4D segmented format (instructions per episode) or TACO format (instructions per frame)
    if len(instr_arr.shape) == 2 and instr_arr.shape[1] == 5:
        # HOI4D segmented format: [E, 5] - need to find which episode this frame belongs to
        print(f"Detected HOI4D segmented format: instruction shape {instr_arr.shape}")
        
        # Find episode for this frame using meta/episode_ends
        if 'meta' in root and 'episode_ends' in root['meta']:
            # episode_ends = root['meta']['episode_ends'][:]
            # episode_idx = 0
            # for i, end in enumerate(episode_ends):
            #     if idx < end:
            #         episode_idx = i
            #         break
            # else:
            #     episode_idx = len(episode_ends) - 1
            
            # # Get instruction for this episode (use first instruction)
            # if episode_idx < instr_arr.shape[0]:
            instr = str(instr_arr[idx, 0])  # First instruction of the episode
            #     print(f"Frame {idx} belongs to episode {episode_idx}, using instruction: {instr}")
            # else:
            #     instr = "instruction not found"
            #     print(f"Warning: episode_idx {episode_idx} out of bounds for instruction array")
        else:
            instr = "episode metadata not found"
            print("Warning: No episode_ends metadata found")
    else:
        # TACO format: [S] - one instruction per frame
        print(f"Detected TACO format: instruction shape {instr_arr.shape}")
        if idx < instr_arr.shape[0]:
            instr = str(instr_arr[idx])
        else:
            instr = "instruction not found"
            print(f"Warning: index {idx} out of bounds for instruction array (length: {instr_arr.shape[0]})")
    
    if args.use_full_pose:
        # For full pose, we expect 90-dim data (45 for left + 45 for right)
        hand_data = state_hand[idx]
        if hand_data.shape[0] == 90:
            L_pose = hand_data[:45]
            R_pose = hand_data[45:90]
        else:
            # Fallback to 15-dim if data is not 90-dim
            print(f"Warning: Expected 90-dim hand data for full pose, got {hand_data.shape[0]}-dim. Falling back to PCA mode.")
            L_pose = hand_data[:15]
            R_pose = hand_data[15:30] if hand_data.shape[0] >= 30 else hand_data[15:]
    else:
        # PCA mode: 30-dim data (15 for left + 15 for right)
        hand30 = state_hand[idx]
        L_pose = hand30[:15]
        R_pose = hand30[15:30]
    
    wrist18 = state_wrist[idx]
    print(f"L_pose shape: {L_pose.shape}, R_pose shape: {R_pose.shape}")
    
    # Load shape parameters if available
    if state_shape is not None and idx < state_shape.shape[0]:
        shape20 = state_shape[idx]
        L_shape = shape20[:10]  # Left hand shape parameters
        R_shape = shape20[10:20]  # Right hand shape parameters
        print(f"Using shape parameters from data - L_shape: {L_shape[:3]}..., R_shape: {R_shape[:3]}...")
    else:
        # Default to zero shape parameters
        L_shape = np.zeros(10, dtype=np.float32)
        R_shape = np.zeros(10, dtype=np.float32)
        print("No shape data available, using zero shape parameters")

    Lt3 = wrist18[0:3]
    Rt3 = wrist18[3:6]
    Lrot6 = wrist18[6:12]
    Rrot6 = wrist18[12:18]
    print(Lt3, Rt3)

    L_R = rot6_to_rotmat(Lrot6)
    R_R = rot6_to_rotmat(Rrot6)
    
    L_aa = rotmat_to_axisangle(L_R)
    R_aa = rotmat_to_axisangle(R_R)
    # L_aa = np.zeros(3)
    # R_aa = np.zeros(3)
    # diff = L_R @ R_R.T
    # axis, angle = rot_axis_angle(diff)  # Rdiff = R_right @ R_left.T
    # print('angle_deg=', np.degrees(angle), 'axis=', axis)
    # print(np.linalg.det(L_R @ R_R.T))
    print(L_aa, R_aa)
    print(L_pose, R_pose)

    # Diagnose relative rotation between hands in the same frame (world frame)
    # try:
    #     ang_deg, axis_vec = rotation_diff_axis_angle(R_R, L_R)
    #     sims = [abs(float(np.dot(axis_vec, np.array([1, 0, 0], dtype=np.float32)))),
    #             abs(float(np.dot(axis_vec, np.array([0, 1, 0], dtype=np.float32)))),
    #             abs(float(np.dot(axis_vec, np.array([0, 0, 1], dtype=np.float32))))]
    #     axis_names = ['x', 'y', 'z']
    #     top_axis = axis_names[int(np.argmax(sims))]
    #     print(f"[Diag] Rdiff angle(deg)≈{ang_deg:.2f}, axis≈{axis_vec.tolist()}, closest_axis={top_axis} (|dot|={max(sims):.3f})")
    # except Exception as e:
    #     print(f"[Diag] Failed to compute Rdiff axis/angle: {e}")

    mano_left = build_mano_layer(args.mano_root, side='left', use_pca=not args.use_full_pose)
    mano_right = build_mano_layer(args.mano_root, side='right', use_pca=not args.use_full_pose)

    # World-space vertices
    L_verts_world = mano_vertices_from_params(mano_left, L_pose, L_aa, Lt3, L_shape)
    R_verts_world = mano_vertices_from_params(mano_right, R_pose, R_aa, Rt3, R_shape)
    L_joints_world = mano_joints_from_params(mano_left, L_pose, L_aa, Lt3, L_shape)
    R_joints_world = mano_joints_from_params(mano_right, R_pose, R_aa, Rt3, R_shape)
    # print(Lt3, Rt3, extrinsic_ds[idx])

    faces = mano_left.th_faces.numpy().astype(np.int32)

    fig = plt.figure(figsize=(10, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(img)
    ax1.set_title(f'Idx {idx}\n{instr}')
    ax1.axis('off')

    if args.camera_view:
        # Prepare intrinsics - prioritize zarr data
        K = None
        if intrinsic_ds is not None and intrinsic_ds.shape[0] > idx:
            # Read intrinsics from zarr for this frame
            intrinsic_frame = intrinsic_ds[idx]
            if intrinsic_frame.shape == (4,):
                K = (float(intrinsic_frame[0]), float(intrinsic_frame[1]), 
                     float(intrinsic_frame[2]), float(intrinsic_frame[3]))
                print(f"Using intrinsics from zarr: fx={K[0]:.1f}, fy={K[1]:.1f}, cx={K[2]:.1f}, cy={K[3]:.1f}")
            else:
                print(f"Warning: Unexpected intrinsic shape in zarr: {intrinsic_frame.shape}")
        
        # Fallback to external file or command line args
        if not K and args.intrinsic_path:
            K = load_intrinsics(args.intrinsic_path)
            if K:
                print(f"Using intrinsics from external file: fx={K[0]:.1f}, fy={K[1]:.1f}, cx={K[2]:.1f}, cy={K[3]:.1f}")
        
        if (not K) and args.fx > 0 and args.fy > 0:
            K = (args.fx, args.fy, args.cx if args.cx > 0 else W / 2.0, args.cy if args.cy > 0 else H / 2.0)
            print(f"Using intrinsics from command line args: fx={K[0]:.1f}, fy={K[1]:.1f}, cx={K[2]:.1f}, cy={K[3]:.1f}")
        
        # Final fallback to default values
        if not K:
            f = max(W, H)
            K = (f, f, W / 2.0, H / 2.0)
            print(f"Using default intrinsics: fx={K[0]:.1f}, fy={K[1]:.1f}, cx={K[2]:.1f}, cy={K[3]:.1f}")
        
        fx, fy, cx, cy = K
        # World->Camera using extrinsic
        if extrinsic_ds is None:
            print('Warning: data/extrinsic not found; assume identity world->camera')
            M_wc = np.eye(4, dtype=np.float32)
        else:
            M_wc = extrinsic_ds[idx].reshape(4, 4).astype(np.float32)
        R_wc = M_wc[:3, :3]
        t_wc = M_wc[:3, 3]
        # Transform to camera coords
        # print(L_joints_world[8] - L_joints_world[0])
        # print(Lt3 - Rt3)
        # print((Lt3 - Rt3) @ (L_joints_world[8] - L_joints_world[0]))
        print(fx, fy, cx, cy)
        
        # Visualize mesh vertices
        for verts_world, color in [(L_verts_world, 'cyan'), (R_verts_world, 'yellow')]:
            verts_cam = (R_wc @ verts_world.T).T + t_wc.reshape(1, 3)
            uv = project_points(verts_cam, fx, fy, cx, cy)
            mask = verts_cam[:, 2] > 1e-6
            uv = uv[mask]
            ax1.scatter(uv[:, 0], uv[:, 1], s=1.0, c=color, alpha=0.8)
        
        # Visualize joints with special colors for thumbs
        # Thumb joints are indices 0-4 (wrist + 4 thumb joints)
        thumb_indices = [0, 1, 2, 3, 4]
        
        for joints_world, base_color, thumb_color, label in [(L_joints_world, 'blue', 'green', 'left'), 
                                                               (R_joints_world, 'red', 'orange', 'right')]:
            joints_cam = (R_wc @ joints_world.T).T + t_wc.reshape(1, 3)
            uv = project_points(joints_cam, fx, fy, cx, cy)
            
            # Draw thumb joints with special color
            for i in thumb_indices:
                if joints_cam[i, 2] > 1e-6:  # Check if visible
                    ax1.scatter(uv[i, 0], uv[i, 1], s=20.0, c=thumb_color, alpha=0.9, marker='o', edgecolors='black', linewidths=0.5)
            
            # Draw other joints with base color
            for i in range(5, 21):  # Other joints (5-20)
                if i < len(joints_cam) and joints_cam[i, 2] > 1e-6:  # Check if visible
                    ax1.scatter(uv[i, 0], uv[i, 1], s=10.0, c=base_color, alpha=0.8, marker='o')
        ax2 = fig.add_subplot(1, 2, 2)
        ax2.axis('off')
        ax2.text(0.5, 0.5, 'Camera-view overlay shown on the left image', ha='center', va='center')
    else:
        # 3D rendering without overlay: support world or camera frame
        ax2 = fig.add_subplot(1, 2, 2, projection='3d')
        title = 'Reconstructed MANO (world frame)'

        plot_mano_on_axes(ax2, L_verts_world, faces, color='#8ecae6')
        plot_mano_on_axes(ax2, R_verts_world, faces, color='#ffb703')
        all_pts = np.concatenate([L_verts_world, R_verts_world], axis=0)
        mins = all_pts.min(axis=0)
        maxs = all_pts.max(axis=0)
        center = (mins + maxs) / 2.0
        extent = (maxs - mins).max() * 0.6 + 1e-3
        ax2.set_xlim(center[0] - extent, center[0] + extent)
        ax2.set_ylim(center[1] - extent, center[1] + extent)
        ax2.set_zlim(center[2] - extent, center[2] + extent)
        ax2.set_box_aspect([1, 1, 1])
        ax2.set_title(title)

    plt.tight_layout()

    backend = matplotlib.get_backend().lower()
    has_display = bool(os.environ.get('DISPLAY')) or sys.platform.startswith(('win', 'darwin'))
    out_path = args.save
    if out_path or (not has_display) or ('agg' in backend):
        if not out_path:
            out_path = f'viz_{idx}.png'
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        print(f'Saved visualization to {out_path}')
    else:
        plt.show()


if __name__ == '__main__':
    main() 