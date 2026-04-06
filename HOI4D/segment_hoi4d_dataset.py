#!/usr/bin/env python3
"""
HOI4D Dataset Segmentation Script

This script segments the original HOI4D dataset based on action annotations,
preserving the synchronization between camera intrinsics, hand motion, and RGB videos.
"""

import os
import sys
import argparse
import json
import csv
import cv2
import numpy as np
import shutil
from typing import Dict, List, Tuple, Optional
from pathlib import Path

# Optional accelerators
try:
    import decord
    _HAS_DECORD = True
except Exception:
    _HAS_DECORD = False


def load_action_segments(data_root: str, rel_key: str, video_duration: float = None) -> Optional[List[Dict[str, object]]]:
    """Load action segments from HOI4D_annotations/<rel_key>/action/color.json."""
    action_path = os.path.join(data_root, 'HOI4D_annotations', rel_key, 'action', 'color.json')
    
    if not os.path.exists(action_path):
        print(f"Warning: Action file not found: {action_path}")
        return None
        
    try:
        with open(action_path, 'r', encoding='utf-8') as f:
            obj = json.load(f)
        
        # Handle different JSON structures
        if isinstance(obj, list):
            items = obj
        elif isinstance(obj, dict):
            # Try common keys
            for k in ['events', 'actions', 'segments', 'data']:
                if k in obj and isinstance(obj[k], list):
                    items = obj[k]
                    break
            else:
                items = [obj]
        else:
            return None
        
        # Check for duration info and calculate time scaling factor
        time_scale = 1.0
        if video_duration is not None:
            # Look for duration info in the annotation file
            if isinstance(obj, dict) and 'info' in obj:
                info = obj['info']
                if isinstance(info, dict) and 'duration' in info:
                    annotation_duration = float(info['duration'])
                    if annotation_duration > 0:
                        time_scale = video_duration / annotation_duration
                        print(f"    Found duration mismatch: annotation={annotation_duration}s, video={video_duration}s, scale={time_scale:.2f}")
            
        segments = []
        for item in items:
            if not isinstance(item, dict):
                continue
                
            event = item.get('event', None)
            start_time = item.get('starttime', item.get('startTime', None))
            end_time = item.get('endtime', item.get('endTime', None))
            
            if event is None or start_time is None or end_time is None:
                continue
                
            try:
                start_float = float(start_time) * time_scale
                end_float = float(end_time) * time_scale
                segments.append({
                    'event': str(event), 
                    'start': start_float, 
                    'end': end_float
                })
            except (ValueError, TypeError):
                continue
                
        return segments if segments else None
        
    except Exception as e:
        print(f"Error loading action segments from {action_path}: {e}")
        return None


def segment_episode_by_actions(data_root: str, rel_key: str, total_frames: int, fps: float = 30.0, video_duration: float = None) -> List[Tuple[int, int]]:
    """
    Segment episode based on action events from color.json.
    
    Returns list of (start_frame, end_frame) tuples for each segment.
    Segments are defined between consecutive 'Stop' events, excluding 'rest' periods.
    """
    segments = load_action_segments(data_root, rel_key, video_duration)
    if not segments:
        print(f"No action segments found for {rel_key}, returning entire episode")
        return [(0, total_frames - 1)]
    
    # Sort all events by start time
    segments.sort(key=lambda x: float(x['start']))
    
    # Find Stop and rest events
    stop_events = []
    rest_events = []
    
    for seg in segments:
        event_type = str(seg['event']).strip()
        if event_type == 'Stop':
            stop_events.append(seg)
        elif event_type == 'rest':
            rest_events.append(seg)
    
    if len(stop_events) < 1:
        print(f"No Stop events found for {rel_key}, returning entire episode")
        return [(0, total_frames - 1)]
    
    print(f"Found {len(stop_events)} Stop events and {len(rest_events)} rest events for {rel_key}")
    
    # Create segments including: before first stop, between stops, after last stop
    result_segments = []
    segment_count = 0
    
    # Segment 1: From video start to first Stop's start time
    first_stop_start_time = float(stop_events[0]['start'])
    if first_stop_start_time > 0.5:  # At least 0.5 seconds from start
        seg_start = 0
        seg_end = int(round(first_stop_start_time * fps)) - 1
        
        # Check if video starts with rest event
        initial_events = [seg for seg in segments 
                         if float(seg['start']) < first_stop_start_time]
        initial_events.sort(key=lambda x: float(x['start']))
        
        # If first event is rest, start after rest ends
        if initial_events and str(initial_events[0]['event']).strip() == 'rest':
            first_rest_end = float(initial_events[0]['end'])
            seg_start = int(round(first_rest_end * fps)) + 1
        
        # Check for rest events before first stop
        rest_events_before_stop = [seg for seg in initial_events 
                                 if str(seg['event']).strip() == 'rest' 
                                 and float(seg['start']) < first_stop_start_time]
        
        # If there's a rest event right before the stop, end before it starts
        if rest_events_before_stop:
            last_rest = max(rest_events_before_stop, key=lambda x: float(x['start']))
            last_rest_start = float(last_rest['start'])
            # Only adjust if rest is close to the stop (within 1 second gap)
            if first_stop_start_time - last_rest_start < 1.0:
                seg_end = int(round(last_rest_start * fps)) - 1
        
        # Ensure frame indices are within bounds
        seg_start = max(0, min(total_frames - 1, seg_start))
        seg_end = max(0, min(total_frames - 1, seg_end))
        
        if seg_end > seg_start:  # Valid segment
            segment_count += 1
            result_segments.append((seg_start, seg_end))
            print(f"  Segment {segment_count}: frames {seg_start}-{seg_end} (length: {seg_end - seg_start + 1}) [Before first Stop]")
    
    # Segments between consecutive Stop events
    for i in range(len(stop_events) - 1):
        current_stop = stop_events[i]
        next_stop = stop_events[i + 1]
        
        # 修正：从当前stop的endtime开始，到下一个stop的starttime结束
        current_stop_end_time = float(current_stop['end'])
        next_stop_start_time = float(next_stop['start'])
        
        # Find events between current stop end and next stop start
        events_in_interval = []
        for seg in segments:
            event_start = float(seg['start'])
            event_end = float(seg['end'])
            # Event overlaps with the interval
            if event_end > current_stop_end_time and event_start < next_stop_start_time:
                events_in_interval.append(seg)
        
        # Convert to frame indices
        seg_start = int(round(current_stop_end_time * fps)) + 1
        seg_end = int(round(next_stop_start_time * fps)) - 1
        
        # Adjust boundaries based on rest events
        rest_events_in_interval = [seg for seg in events_in_interval 
                                 if str(seg['event']).strip() == 'rest']
        
        if rest_events_in_interval:
            rest_events_in_interval.sort(key=lambda x: float(x['start']))
            
            # If first event after current stop is rest, start after rest ends
            first_rest = rest_events_in_interval[0]
            if float(first_rest['start']) <= current_stop_end_time + 1.0:  # Rest starts shortly after stop
                rest_end_time = float(first_rest['end'])
                seg_start = int(round(rest_end_time * fps)) + 1
            
            # If last event before next stop is rest, end before rest starts
            last_rest = rest_events_in_interval[-1]
            if float(last_rest['end']) >= next_stop_start_time - 1.0:  # Rest ends shortly before next stop
                rest_start_time = float(last_rest['start'])
                seg_end = int(round(rest_start_time * fps)) - 1
        
        # Ensure frame indices are within bounds
        seg_start = max(0, min(total_frames - 1, seg_start))
        seg_end = max(0, min(total_frames - 1, seg_end))
        
        if seg_end > seg_start:  # Valid segment
            segment_count += 1
            result_segments.append((seg_start, seg_end))
            print(f"  Segment {segment_count}: frames {seg_start}-{seg_end} (length: {seg_end - seg_start + 1}) [Between Stop {i+1} and {i+2}]")
    

    
    if not result_segments:
        print(f"No valid segments created for {rel_key}, returning entire episode")
        result_segments = [(0, total_frames - 1)]
    
    return result_segments


def check_episode_validity(episode_data: Dict) -> bool:
    """Check if episode meets validity criteria."""
    # This is a placeholder - implement based on your specific criteria
    return True


def copy_video_segment(src_video_path: str, dst_video_path: str, start_frame: int, end_frame: int):
    """Copy a segment of video from start_frame to end_frame."""
    os.makedirs(os.path.dirname(dst_video_path), exist_ok=True)
    
    # Use decord if available, otherwise fallback to OpenCV
    if _HAS_DECORD:
        try:
            vr = decord.VideoReader(src_video_path)
            total_frames = len(vr)
            
            # Ensure frame indices are valid
            start_frame = max(0, min(start_frame, total_frames - 1))
            end_frame = max(start_frame, min(end_frame, total_frames - 1))
            
            # Extract frames
            frame_indices = list(range(start_frame, end_frame + 1))
            frames = vr.get_batch(frame_indices).asnumpy()
            
            # Save as new video using OpenCV
            if len(frames) > 0:
                height, width = frames[0].shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')  
                writer = cv2.VideoWriter(dst_video_path, fourcc, 30.0, (width, height))
                
                for frame in frames:
                    # Convert RGB to BGR for OpenCV
                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    writer.write(frame_bgr)
                
                writer.release()
                print(f"    Saved video segment: {dst_video_path} ({len(frames)} frames)")
            return True
            
        except Exception as e:
            print(f"    Decord failed for {src_video_path}: {e}, falling back to OpenCV")
    
    # Fallback to OpenCV
    try:
        cap = cv2.VideoCapture(src_video_path)
        if not cap.isOpened():
            print(f"    Failed to open video: {src_video_path}")
            return False
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Ensure frame indices are valid
        start_frame = max(0, min(start_frame, total_frames - 1))
        end_frame = max(start_frame, min(end_frame, total_frames - 1))
        
        # Set up writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  
        writer = cv2.VideoWriter(dst_video_path, fourcc, fps, (width, height))
        
        # Seek to start frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        frame_count = 0
        for frame_idx in range(start_frame, end_frame + 1):
            ret, frame = cap.read()
            if not ret:
                break
            writer.write(frame)
            frame_count += 1
        
        cap.release()
        writer.release()
        
        print(f"    Saved video segment: {dst_video_path} ({frame_count} frames)")
        return True
        
    except Exception as e:
        print(f"    Error copying video segment: {e}")
        return False


def copy_mano_segment(src_dir: str, dst_dir: str, start_frame: int, end_frame: int):
    """Copy MANO hand pose files for the specified frame range."""
    os.makedirs(dst_dir, exist_ok=True)
    
    copied_count = 0
    shape_info_logged = False
    
    for frame_idx in range(start_frame, end_frame + 1):
        if True:
            src_file = os.path.join(src_dir, f"{frame_idx}_mano_45d.npy")
        else:
            src_file = os.path.join(src_dir, f"{frame_idx}_mano.npy")
        if os.path.exists(src_file):
            # Load and check shape for debugging (only log once per segment)
            if not shape_info_logged:
                try:
                    mano_data = np.load(src_file, allow_pickle=True)
                    print(f"    MANO file shape debug: {src_file} -> shape: {mano_data.shape}, type: {type(mano_data)}")
                    
                    # If it's a scalar (shape ()), it might be a dictionary or object
                    if mano_data.shape == ():
                        data_item = mano_data.item()
                        print(f"    MANO data content type: {type(data_item)}")
                        if isinstance(data_item, dict):
                            print(f"    MANO dict keys: {list(data_item.keys())}")
                            # Check shapes of values in the dictionary
                            for key, value in data_item.items():
                                if hasattr(value, 'shape'):
                                    print(f"      {key}: shape {value.shape}")
                                else:
                                    print(f"      {key}: {type(value)}")
                    
                    shape_info_logged = True
                except Exception as e:
                    print(f"    Warning: Failed to load MANO file for shape check: {e}")
            
            dst_file = os.path.join(dst_dir, f"{frame_idx}_mano.npy")
            shutil.copy2(src_file, dst_file)
            copied_count += 1
    
    print(f"    Copied {copied_count} MANO files to {dst_dir}")
    return copied_count > 0


def copy_camera_data_segment(src_file: str, dst_file: str, start_frame: int, end_frame: int):
    """Copy camera-related data for the specified frame range."""
    if not os.path.exists(src_file):
        print(f"    Camera data not found: {src_file}")
        return False
        
    os.makedirs(os.path.dirname(dst_file), exist_ok=True)
    
    try:
        # For now, just copy the entire file
        # You might want to implement frame-specific extraction here
        shutil.copy2(src_file, dst_file)
        print(f"    Copied camera data: {dst_file}")
        return True
    except Exception as e:
        print(f"    Error copying camera data: {e}")
        return False


def copy_action_annotation_segment(src_file: str, dst_file: str, start_frame: int, end_frame: int, fps: float = 30.0):
    """Copy and adjust action annotations for the specified frame range."""
    if not os.path.exists(src_file):
        print(f"    Action annotation not found: {src_file}")
        return False
        
    os.makedirs(os.path.dirname(dst_file), exist_ok=True)
    
    try:
        with open(src_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Convert frame indices to time
        start_time = start_frame / fps
        end_time = end_frame / fps
        
        # Filter and adjust annotations
        if isinstance(data, list):
            filtered_data = []
            for item in data:
                if isinstance(item, dict):
                    item_start = item.get('starttime', item.get('startTime', 0))
                    item_end = item.get('endtime', item.get('endTime', 0))
                    
                    try:
                        item_start = float(item_start)
                        item_end = float(item_end)
                        
                        # Check if annotation overlaps with segment
                        if item_end >= start_time and item_start <= end_time:
                            # Adjust times relative to segment start
                            adjusted_item = item.copy()
                            adjusted_item['startTime'] = max(0, item_start - start_time)
                            adjusted_item['endTime'] = min(end_time - start_time, item_end - start_time)
                            filtered_data.append(adjusted_item)
                    except (ValueError, TypeError):
                        continue
            
            # Save filtered data
            with open(dst_file, 'w', encoding='utf-8') as f:
                json.dump(filtered_data, f, indent=2)
            
            print(f"    Saved {len(filtered_data)} action annotations to {dst_file}")
            return True
        else:
            # If not a list, just copy the file
            shutil.copy2(src_file, dst_file)
            return True
            
    except Exception as e:
        print(f"    Error processing action annotations: {e}")
        return False


def load_camera_intrinsics(data_root: str, rel_key: str) -> Optional[np.ndarray]:
    """Load camera intrinsics from HOI4D dataset."""
    # Try multiple possible locations for camera intrinsics
    possible_paths = [
        os.path.join(data_root, 'HOI4D_annotations', rel_key, 'calibration', 'intrinsics.txt'),
        os.path.join(data_root, 'HOI4D_annotations', rel_key, 'calibration', 'camera.txt'),
        os.path.join(data_root, 'HOI4D_release', rel_key, 'calibration', 'intrinsics.txt'),
        os.path.join(data_root, 'HOI4D_release', rel_key, 'calibration', 'camera.txt'),
    ]
    
    for path in possible_paths:
        if os.path.exists(path):
            try:
                # Try different formats
                with open(path, 'r') as f:
                    content = f.read().strip()
                
                # Try parsing as space-separated values
                values = content.replace('\n', ' ').split()
                if len(values) >= 4:
                    # Assume format: fx fy cx cy
                    fx, fy, cx, cy = map(float, values[:4])
                    intrinsics = np.array([
                        [fx, 0, cx],
                        [0, fy, cy],
                        [0, 0, 1]
                    ], dtype=np.float32)
                    print(f"    Loaded camera intrinsics from {path}")
                    return intrinsics
                    
            except Exception as e:
                print(f"    Failed to parse camera intrinsics from {path}: {e}")
                continue
    
    print(f"    Camera intrinsics not found for {rel_key}")
    return None


def save_camera_intrinsics(intrinsics: np.ndarray, output_path: str):
    """Save camera intrinsics in a simple format."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    try:
        # Save in fx fy cx cy format
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        
        with open(output_path, 'w') as f:
            f.write(f"{fx} {fy} {cx} {cy}\n")
        
        print(f"    Saved camera intrinsics to {output_path}")
        return True
        
    except Exception as e:
        print(f"    Error saving camera intrinsics: {e}")
        return False


def check_segment_quality(data_paths: Dict[str, str], start_frame: int, end_frame: int, fps: float) -> bool:
    """Check if a segment meets quality criteria."""
    segment_length = end_frame - start_frame + 1
    
    # Minimum length requirement
    if segment_length < fps:  # Less than 1 second at 30fps
        print(f"      Quality check failed: segment too short ({segment_length} frames)")
        return False
    
    # Check if video file exists and is readable
    video_path = data_paths.get('video')
    if video_path and os.path.exists(video_path):
        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            
            if end_frame >= total_frames:
                print(f"      Quality check failed: segment extends beyond video ({end_frame} >= {total_frames})")
                return False
                
        except Exception as e:
            print(f"      Quality check failed: video read error: {e}")
            return False
    
    # Check MANO data availability
    left_mano_dir = data_paths.get('left_mano')
    right_mano_dir = data_paths.get('right_mano')
    
    mano_frame_count = 0
    if left_mano_dir and os.path.exists(left_mano_dir):
        for frame_idx in range(start_frame, end_frame + 1):
            if os.path.exists(os.path.join(left_mano_dir, f"{frame_idx}_mano.npy")):
                mano_frame_count += 1
    
    if right_mano_dir and os.path.exists(right_mano_dir):
        for frame_idx in range(start_frame, end_frame + 1):
            if os.path.exists(os.path.join(right_mano_dir, f"{frame_idx}_mano.npy")):
                mano_frame_count += 1
    
    # Require at least some MANO data
    if mano_frame_count < segment_length * 0.5:  # At least 50% coverage
        print(f"      Quality check failed: insufficient MANO data ({mano_frame_count}/{segment_length})")
        return False
    
    print(f"      Quality check passed: {segment_length} frames, {mano_frame_count} MANO files")
    return True


def segment_hoi4d_episode(data_root: str, output_root: str, rel_key: str):
    """Segment a single HOI4D episode into multiple segments."""
    print(f"\nProcessing episode: {rel_key}")
    
    # Paths for source data
    video_path = os.path.join(data_root, 'HOI4D_release', rel_key, 'align_rgb', 'image.mp4')
    left_mano_dir = os.path.join(data_root, 'mano_hand_pose', 'left_hand', rel_key)
    right_mano_dir = os.path.join(data_root, 'mano_hand_pose', 'right_hand', rel_key)
    camera_file = os.path.join(data_root, 'HOI4D_annotations', rel_key, '3Dseg', 'output.log')
    action_file = os.path.join(data_root, 'HOI4D_annotations', rel_key, 'action', 'color.json')
    
    # Create data paths dict for quality checking
    data_paths = {
        'video': video_path,
        'left_mano': left_mano_dir,
        'right_mano': right_mano_dir,
        'camera': camera_file,
        'action': action_file
    }
    
    # Check if video exists
    if not os.path.exists(video_path):
        print(f"  Video not found: {video_path}")
        return 0
    
    # Get video frame count
    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        
        if total_frames <= 0:
            print(f"  Invalid frame count: {total_frames}")
            return 0
            
        print(f"  Video info: {total_frames} frames at {fps} fps")
        
    except Exception as e:
        print(f"  Error reading video info: {e}")
        return 0
    
    # Calculate video duration
    video_duration = total_frames / fps if fps > 0 else 0
    
    # Get segments based on action annotations
    segments = segment_episode_by_actions(data_root, rel_key, total_frames, fps, video_duration)
    
    if not segments:
        print(f"  No valid segments found for {rel_key}")
        return 0
    
    print(f"  Found {len(segments)} segments to process")
    
    # Load camera intrinsics once for the episode
    camera_intrinsics = load_camera_intrinsics(data_root, rel_key)
    
    saved_segments = 0
    
    # Process each segment
    for seg_idx, (start_frame, end_frame) in enumerate(segments):
        segment_length = end_frame - start_frame + 1
        
        print(f"    Processing segment {seg_idx}: frames {start_frame}-{end_frame} ({segment_length} frames)")
        
        # Quality check before processing
        if not check_segment_quality(data_paths, start_frame, end_frame, fps):
            print(f"    Skipping segment {seg_idx} due to quality check failure")
            continue
        
        # Create segment identifier
        segment_rel_key = f"{rel_key}/segment_{seg_idx:02d}"
        
        # Create output directories
        seg_output_dir = os.path.join(output_root, 'HOI4D_release', segment_rel_key)
        seg_ann_dir = os.path.join(output_root, 'HOI4D_annotations', segment_rel_key)
        seg_left_mano_dir = os.path.join(output_root, 'mano_hand_pose', 'left_hand', segment_rel_key)
        seg_right_mano_dir = os.path.join(output_root, 'mano_hand_pose', 'right_hand', segment_rel_key)
        
        try:
            # Copy video segment
            seg_video_path = os.path.join(seg_output_dir, 'align_rgb', 'image.mp4')
            os.makedirs(os.path.dirname(seg_video_path), exist_ok=True)
            
            if copy_video_segment(video_path, seg_video_path, start_frame, end_frame):
                # Copy MANO data
                if os.path.exists(left_mano_dir):
                    copy_mano_segment(left_mano_dir, seg_left_mano_dir, start_frame, end_frame)
                if os.path.exists(right_mano_dir):
                    copy_mano_segment(right_mano_dir, seg_right_mano_dir, start_frame, end_frame)
                
                # Copy camera data
                if os.path.exists(camera_file):
                    seg_camera_file = os.path.join(seg_ann_dir, '3Dseg', 'output.log')
                    copy_camera_data_segment(camera_file, seg_camera_file, start_frame, end_frame)
                
                # Copy and adjust action annotations
                if os.path.exists(action_file):
                    seg_action_file = os.path.join(seg_ann_dir, 'action', 'color.json')
                    copy_action_annotation_segment(action_file, seg_action_file, start_frame, end_frame, fps)
                
                # Save camera intrinsics if available
                if camera_intrinsics is not None:
                    seg_intrinsics_file = os.path.join(seg_ann_dir, 'calibration', 'intrinsics.txt')
                    save_camera_intrinsics(camera_intrinsics, seg_intrinsics_file)
                
                # Create a metadata file for the segment
                metadata = {
                    'original_episode': rel_key,
                    'segment_index': seg_idx,
                    'start_frame': start_frame,
                    'end_frame': end_frame,
                    'segment_length': segment_length,
                    'original_fps': fps,
                    'has_camera_intrinsics': camera_intrinsics is not None,
                    'has_left_hand': os.path.exists(left_mano_dir),
                    'has_right_hand': os.path.exists(right_mano_dir),
                    'has_camera_poses': os.path.exists(camera_file),
                    'has_action_annotations': os.path.exists(action_file)
                }
                
                metadata_file = os.path.join(seg_ann_dir, 'segment_info.json')
                os.makedirs(os.path.dirname(metadata_file), exist_ok=True)
                with open(metadata_file, 'w', encoding='utf-8') as f:
                    json.dump(metadata, f, indent=2)
                
                saved_segments += 1
                print(f"    Successfully saved segment {seg_idx}")
            else:
                print(f"    Failed to save segment {seg_idx}")
                
        except Exception as e:
            print(f"    Error processing segment {seg_idx}: {e}")
            continue
    
    print(f"  Completed {rel_key}: saved {saved_segments}/{len(segments)} segments")
    return saved_segments


def collect_episode_keys(data_root: str) -> List[str]:
    """Collect all available episode keys from HOI4D dataset."""
    episode_keys = set()
    
    # From HOI4D_release
    release_root = os.path.join(data_root, 'HOI4D_release')
    if os.path.exists(release_root):
        for root, dirs, files in os.walk(release_root):
            if 'image.mp4' in files:
                rel_path = os.path.relpath(root, release_root)
                if not rel_path.startswith('.'):
                    episode_key = os.path.dirname(rel_path).replace('\\', '/')
                    if episode_key and episode_key != '.':
                        episode_keys.add(episode_key)
    
    # From annotations to ensure we have action data
    ann_root = os.path.join(data_root, 'HOI4D_annotations')
    if os.path.exists(ann_root):
        ann_keys = set()
        for root, dirs, files in os.walk(ann_root):
            if 'color.json' in files:
                rel_path = os.path.relpath(root, ann_root)
                if not rel_path.startswith('.'):
                    episode_key = os.path.dirname(rel_path).replace('\\', '/')
                    if episode_key and episode_key != '.':
                        ann_keys.add(episode_key)
        
        # Only keep episodes that have both video and annotations
        episode_keys = episode_keys.intersection(ann_keys)
    
    return sorted(list(episode_keys))


def main():
    parser = argparse.ArgumentParser(description='Segment HOI4D dataset based on action annotations')
    parser.add_argument('--data_root', type=str, default="/share_data/datasets/hoi4d",
                       help='Root directory of HOI4D dataset')
    parser.add_argument('--output_root', type=str, default="/share_data/datasets/hoi4d_segmented",
                       help='Output directory for segmented dataset')
    parser.add_argument('--episode_filter', type=str, default=None,
                       help='Filter episodes by substring (optional)')
    parser.add_argument('--max_episodes', type=int, default=None,
                       help='Maximum number of episodes to process (for testing)')
    
    args = parser.parse_args()
    
    # Validate input paths
    if not os.path.exists(args.data_root):
        print(f"Error: Data root does not exist: {args.data_root}")
        return 1
    
    # Create output directory
    os.makedirs(args.output_root, exist_ok=True)
    
    # Collect all episode keys
    print("Collecting episode keys...")
    episode_keys = collect_episode_keys(args.data_root)
    
    if args.episode_filter:
        episode_keys = [k for k in episode_keys if args.episode_filter in k]
        print(f"Filtered to {len(episode_keys)} episodes containing '{args.episode_filter}'")
    
    if args.max_episodes:
        episode_keys = episode_keys[:args.max_episodes]
        print(f"Limited to first {len(episode_keys)} episodes")
    
    if not episode_keys:
        print("No episodes found to process")
        return 1
    
    print(f"Found {len(episode_keys)} episodes to process")
    
    # Process episodes
    total_segments = 0
    processed_episodes = 0
    
    for i, episode_key in enumerate(episode_keys):
        print(f"\n[{i+1}/{len(episode_keys)}] Processing: {episode_key}")
        
        try:
            segments_saved = segment_hoi4d_episode(args.data_root, args.output_root, episode_key)
            if segments_saved > 0:
                total_segments += segments_saved
                processed_episodes += 1
                
        except Exception as e:
            print(f"Error processing episode {episode_key}: {e}")
            continue
    
    print(f"\n=== Summary ===")
    print(f"Processed episodes: {processed_episodes}/{len(episode_keys)}")
    print(f"Total segments saved: {total_segments}")
    print(f"Output directory: {args.output_root}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main()) 