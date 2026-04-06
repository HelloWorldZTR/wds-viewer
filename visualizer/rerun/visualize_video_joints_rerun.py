#!/usr/bin/env python3
"""
在rerun环境下可视化视频和预提取的MANO关节位置

使用示例：
python visualize_video_joints_rerun.py --data_file ./mano_joints/episode_000_brush_brush_bowl_20230919_036.npz --web_viewer --port 9876
"""

import os
import sys
import argparse
import numpy as np
import cv2
import rerun as rr
from tqdm import tqdm
import time

# 坐标系转换矩阵 (from visualize_random_frame.py)
AXIS_BASE = np.array([[0, 0, 1, 0],
                      [-1, 0, 0, 0],
                      [0, -1, 0, 0],
                      [0, 0, 0, 1]], dtype=np.float32)
AXIS_TRANSFORM = np.linalg.inv(AXIS_BASE).astype(np.float32)

# MANO 手部关节连接定义 (21个关节)
MANO_JOINT_CONNECTIONS = [
    # 拇指
    (0, 1), (1, 2), (2, 3), (3, 4),
    # 食指  
    (0, 5), (5, 6), (6, 7), (7, 8),
    # 中指
    (0, 9), (9, 10), (10, 11), (11, 12),
    # 无名指
    (0, 13), (13, 14), (14, 15), (15, 16),
    # 小指
    (0, 17), (17, 18), (18, 19), (19, 20)
]

def project_points_to_image(joints_cam, intrinsics):
    """将相机坐标系下的3D点投影到图像平面"""
    fx, fy, cx, cy = intrinsics
    # 投影公式: u = fx * (x/z) + cx, v = fy * (y/z) + cy
    z_vals = joints_cam[:, 2] + 1e-8  # 避免除零
    u_vals = fx * (joints_cam[:, 0] / z_vals) + cx
    v_vals = fy * (joints_cam[:, 1] / z_vals) + cy
    return np.stack([u_vals, v_vals], axis=1), z_vals > 0  # 返回投影点和可见性掩码

def process_frame(joints_data, video_cap, frame_idx, show_mesh=False):
    """处理单帧数据并发送到rerun"""
    
    # 读取视频帧
    video_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = video_cap.read()
    
    if ret:
        # 转换颜色格式 BGR -> RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 获取相机参数
        if 'camera_intrinsics' in joints_data and frame_idx < len(joints_data['camera_intrinsics']):
            intrinsics = joints_data['camera_intrinsics'][frame_idx]  # [fx, fy, cx, cy]
            
            # 设置相机
            rr.log("camera", rr.Pinhole(
                resolution=[frame_rgb.shape[1], frame_rgb.shape[0]],
                focal_length=[intrinsics[0], intrinsics[1]],
                principal_point=[intrinsics[2], intrinsics[3]]
            ))
            
            # 设置相机外参
            if 'camera_extrinsics' in joints_data and frame_idx < len(joints_data['camera_extrinsics']):
                extrinsics = joints_data['camera_extrinsics'][frame_idx].reshape(4, 4)  # [4, 4]
                rr.log("camera", rr.Transform3D(
                    translation=extrinsics[:3, 3],
                    mat3x3=extrinsics[:3, :3],
                    relation=rr.TransformRelation.ChildFromParent
                ))
        
        # 记录图像
        rr.log("camera/image", rr.Image(frame_rgb))
    
    # 获取关节数据
    if frame_idx < joints_data['left_joints'].shape[0]:
        L_joints_world = joints_data['left_joints'][frame_idx]  # [21, 3]
        R_joints_world = joints_data['right_joints'][frame_idx]  # [21, 3]
        
        # 如果有相机外参，将关节转换到相机坐标系并投影到图像
        if ('camera_extrinsics' in joints_data and frame_idx < len(joints_data['camera_extrinsics']) and
            'camera_intrinsics' in joints_data and frame_idx < len(joints_data['camera_intrinsics'])):
            
            extrinsics = joints_data['camera_extrinsics'][frame_idx].reshape(4, 4)  # [4, 4]
            intrinsics = joints_data['camera_intrinsics'][frame_idx]  # [4] (fx, fy, cx, cy)
            
            R_wc = extrinsics[:3, :3]  # 世界到相机的旋转矩阵
            t_wc = extrinsics[:3, 3]   # 世界到相机的平移向量
            
            # 转换到相机坐标系
            L_joints_cam = (R_wc @ L_joints_world.T).T + t_wc.reshape(1, 3)
            R_joints_cam = (R_wc @ R_joints_world.T).T + t_wc.reshape(1, 3)
            
            # 记录相机坐标系下的关节
            rr.log("camera/hands/left/joints", rr.Points3D(L_joints_cam, colors=[0, 150, 255], radii=0.005))
            rr.log("camera/hands/right/joints", rr.Points3D(R_joints_cam, colors=[255, 150, 0], radii=0.005))
            
            # 记录相机坐标系下的骨骼连接
            for connection in MANO_JOINT_CONNECTIONS:
                start_idx, end_idx = connection
                if start_idx < len(L_joints_cam) and end_idx < len(L_joints_cam):
                    line_points = np.array([L_joints_cam[start_idx], L_joints_cam[end_idx]])
                    rr.log(f"camera/hands/left/skeleton/{start_idx}-{end_idx}", 
                           rr.LineStrips3D([line_points], colors=[0, 150, 255]))
                
                if start_idx < len(R_joints_cam) and end_idx < len(R_joints_cam):
                    line_points = np.array([R_joints_cam[start_idx], R_joints_cam[end_idx]])
                    rr.log(f"camera/hands/right/skeleton/{start_idx}-{end_idx}", 
                           rr.LineStrips3D([line_points], colors=[255, 150, 0]))
            
            # 投影关节到图像平面
            if ret:  # 确保有有效的图像帧
                L_uv, L_visible = project_points_to_image(L_joints_cam, intrinsics)
                R_uv, R_visible = project_points_to_image(R_joints_cam, intrinsics)
                
                # 记录投影到图像上的关节点
                # 左手关节 (蓝色)
                L_visible_joints = L_uv[L_visible]
                if len(L_visible_joints) > 0:
                    rr.log("camera/image/left_joints", rr.Points2D(L_visible_joints, colors=[0, 150, 255], radii=3))
                
                # 右手关节 (橙色)
                R_visible_joints = R_uv[R_visible]
                if len(R_visible_joints) > 0:
                    rr.log("camera/image/right_joints", rr.Points2D(R_visible_joints, colors=[255, 150, 0], radii=3))
                
                # 记录投影到图像上的骨骼连接
                for connection in MANO_JOINT_CONNECTIONS:
                    start_idx, end_idx = connection
                    # 左手骨骼
                    if (start_idx < len(L_visible) and end_idx < len(L_visible) and 
                        L_visible[start_idx] and L_visible[end_idx]):
                        line_points_2d = np.array([L_uv[start_idx], L_uv[end_idx]])
                        rr.log(f"camera/image/left_skeleton/{start_idx}-{end_idx}", 
                               rr.LineStrips2D([line_points_2d], colors=[0, 150, 255]))
                    
                    # 右手骨骼
                    if (start_idx < len(R_visible) and end_idx < len(R_visible) and 
                        R_visible[start_idx] and R_visible[end_idx]):
                        line_points_2d = np.array([R_uv[start_idx], R_uv[end_idx]])
                        rr.log(f"camera/image/right_skeleton/{start_idx}-{end_idx}", 
                               rr.LineStrips2D([line_points_2d], colors=[255, 150, 0]))
        
        # 记录世界坐标系下的关节（用于参考）
        rr.log("world/hands/left/joints", rr.Points3D(L_joints_world, colors=[0, 150, 255], radii=0.005))
        rr.log("world/hands/right/joints", rr.Points3D(R_joints_world, colors=[255, 150, 0], radii=0.005))
        
        # 记录世界坐标系下的手部骨骼连接
        for connection in MANO_JOINT_CONNECTIONS:
            start_idx, end_idx = connection
            if start_idx < len(L_joints_world) and end_idx < len(L_joints_world):
                line_points = np.array([L_joints_world[start_idx], L_joints_world[end_idx]])
                rr.log(f"world/hands/left/skeleton/{start_idx}-{end_idx}", 
                       rr.LineStrips3D([line_points], colors=[0, 150, 255]))
            
            if start_idx < len(R_joints_world) and end_idx < len(R_joints_world):
                line_points = np.array([R_joints_world[start_idx], R_joints_world[end_idx]])
                rr.log(f"world/hands/right/skeleton/{start_idx}-{end_idx}", 
                       rr.LineStrips3D([line_points], colors=[255, 150, 0]))
        
        # 如果需要显示网格
        if show_mesh and 'left_vertices' in joints_data and 'right_vertices' in joints_data:
            if frame_idx < joints_data['left_vertices'].shape[0]:
                L_verts = joints_data['left_vertices'][frame_idx]  # [778, 3]
                R_verts = joints_data['right_vertices'][frame_idx]  # [778, 3]
                
                # 记录手部网格（仅顶点，没有面）
                rr.log("world/hands/left/mesh", rr.Points3D(L_verts, colors=[0, 100, 200], radii=0.002))
                rr.log("world/hands/right/mesh", rr.Points3D(R_verts, colors=[200, 100, 0], radii=0.002))
        
        # 添加一些调试信息
        rr.log("info/frame", rr.TextLog(f"Frame {frame_idx}"))
        rr.log("info/left_wrist_pos", rr.TextLog(f"Left wrist: [{L_joints_world[0][0]:.3f}, {L_joints_world[0][1]:.3f}, {L_joints_world[0][2]:.3f}]"))
        rr.log("info/right_wrist_pos", rr.TextLog(f"Right wrist: [{R_joints_world[0][0]:.3f}, {R_joints_world[0][1]:.3f}, {R_joints_world[0][2]:.3f}]"))

def main():
    parser = argparse.ArgumentParser(description='Visualize video and pre-extracted MANO joint positions with rerun')
    parser.add_argument('--data_file', type=str, required=True, 
                       help='Path to extracted data .npz file (contains joints and video path)')
    parser.add_argument('--show_mesh', action='store_true', 
                       help='Show hand meshes in addition to joint skeletons')
    parser.add_argument('--web_viewer', action='store_true', 
                       help='Use web viewer instead of native viewer')
    parser.add_argument('--port', type=int, default=9876, 
                       help='Port for web viewer (default: 9876)')
    parser.add_argument('--max_frames', type=int, default=-1, 
                       help='Maximum frames to visualize (-1 for all)')
    parser.add_argument('--frame_rate', type=float, default=30.0,
                       help='Playback frame rate (default: 30 fps)')
    parser.add_argument('--loop', action='store_true',
                       help='Loop the visualization continuously')
    
    # 添加rerun参数支持
    rr.script_add_args(parser)
    
    args = parser.parse_args()
    # args.loop = True
    args.web_viewer = True
    
    # 检查数据文件是否存在
    if not os.path.exists(args.data_file):
        print(f"Error: Data file not found: {args.data_file}")
        return
    
    # 加载数据
    print(f"Loading data from: {args.data_file}")
    data = dict(np.load(args.data_file, allow_pickle=True))
    
    episode_name = data.get('episode_name', 'unknown_episode')
    total_frames = int(data['total_frames'])
    video_path = str(data.get('video_path', ''))
    
    # 处理numpy string类型
    if hasattr(episode_name, 'item'):
        episode_name = episode_name.item()
    if hasattr(video_path, 'item'):
        video_path = video_path.item()
    
    print(f"Episode: {episode_name}")
    print(f"Total frames: {total_frames}")
    print(f"Video path: {video_path}")
    print(f"Left joints shape: {data['left_joints'].shape}")
    print(f"Right joints shape: {data['right_joints'].shape}")
    
    if 'left_vertices' in data:
        print(f"Left vertices shape: {data['left_vertices'].shape}")
        print(f"Right vertices shape: {data['right_vertices'].shape}")
    
    # 检查视频文件
    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        return
    
    # 打开视频
    video_cap = cv2.VideoCapture(video_path)
    if not video_cap.isOpened():
        print(f"Error: Cannot open video file: {video_path}")
        return
    
    video_fps = video_cap.get(cv2.CAP_PROP_FPS)
    video_frame_count = int(video_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video info: {video_frame_count} frames at {video_fps} fps")
    
    # 初始化rerun - 使用script_setup方式
    rr.script_setup(args, "TACO_Video_Joints_Visualization")
    print("Rerun viewer initialized")
    
    # 设置时间轴
    frames_to_process = min(total_frames, video_frame_count)
    if args.max_frames > 0:
        frames_to_process = min(frames_to_process, args.max_frames)
    
    print(f"Visualizing {frames_to_process} frames at {args.frame_rate} fps...")
    
    # 记录一些初始数据来确保viewer正确初始化
    rr.set_time("frame", sequence=0)
    rr.log("world/origin", rr.Points3D([[0, 0, 0]], colors=[255, 255, 255], radii=0.02))
    rr.log("camera/origin", rr.Points3D([[0, 0, 0]], colors=[255, 255, 255], radii=0.02))
    print("Initial data logged to rerun viewer")
    
    # 添加一些元数据
    rr.log("info/episode_name", rr.TextLog(episode_name))
    rr.log("info/total_frames", rr.TextLog(f"Total frames: {frames_to_process}"))
    rr.log("info/video_path", rr.TextLog(f"Video: {os.path.basename(video_path)}"))
    
    try:
        while True:
            # 处理每一帧
            for frame_idx in tqdm(range(frames_to_process), desc="Processing frames"):
                # 设置时间戳
                rr.set_time("frame", sequence=frame_idx)
                timestamp_seconds = frame_idx / args.frame_rate
                rr.set_time("timestamp", timestamp=timestamp_seconds)
                
                try:
                    process_frame(data, video_cap, frame_idx, args.show_mesh)
                except Exception as e:
                    print(f"Error processing frame {frame_idx}: {e}")
                    continue
                
                # 控制播放速度
                if not args.web_viewer:  # 只在native viewer下控制速度
                    time.sleep(1.0 / args.frame_rate)
            
            if not args.loop:
                break
            
            print("Looping visualization...")
    
    finally:
        video_cap.release()
    
    print("Visualization complete!")
    
    # 确保数据被发送
    import time
    time.sleep(1)  # 给rerun一点时间处理数据
    
    if args.web_viewer:
        print(f"Web viewer running at http://localhost:{args.port}")
        print("Data should now be visible in the web viewer")
        print("Press Ctrl+C to stop")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping web viewer...")
    else:
        print("Native viewer should be open. Close the window to exit.")
        # 对于native viewer，也需要保持脚本运行
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nExiting...")

if __name__ == '__main__':
    main()
