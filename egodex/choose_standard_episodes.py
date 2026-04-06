#!/usr/bin/env python3
"""
Script to scan all EgoDex episodes and find those with duration between 3-15 seconds.
Saves the results to a JSON file and calculates total duration.
"""

import json
import subprocess
from pathlib import Path
from collections import defaultdict

def get_video_duration(video_path):
    """Get video duration in seconds using ffprobe."""
    try:
        cmd = [
            'ffprobe', '-v', 'quiet', '-show_entries', 'format=duration',
            '-of', 'csv=p=0', str(video_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            duration = float(result.stdout.strip())
            return duration
        else:
            return None
    except Exception as e:
        print(f"Warning: Error getting duration for {video_path}: {e}")
        return None

def scan_egodex_episodes(dataset_root, output_json_path, min_duration=3.0, max_duration=15.0):
    """Scan all episodes and find those within the duration range."""
    print(f"Scanning EgoDex dataset at {dataset_root}...")
    print(f"Looking for episodes with duration between {min_duration}s and {max_duration}s")
    
    valid_episodes = []
    total_episodes = 0
    total_valid_duration = 0.0
    
    # Statistics by part and task
    stats_by_part = defaultdict(lambda: {'count': 0, 'duration': 0.0})
    stats_by_task = defaultdict(lambda: {'count': 0, 'duration': 0.0})
    
    # Iterate through all parts (part1-5, extra, test)
    for part_dir in Path(dataset_root).iterdir():
        if part_dir.is_dir() and (part_dir.name.startswith('part') or part_dir.name in ['extra', 'test']):
            print(f"\nScanning {part_dir.name}...")
            
            # Iterate through all task directories
            for task_dir in part_dir.iterdir():
                if task_dir.is_dir():
                    print(f"  Processing task: {task_dir.name}")
                    
                    # Find all .mp4 files in this task directory
                    mp4_files = list(task_dir.glob("*.mp4"))
                    task_valid_count = 0
                    
                    for mp4_file in mp4_files:
                        total_episodes += 1
                        
                        # Check if corresponding .hdf5 file exists
                        episode_id = mp4_file.stem
                        hdf5_file = task_dir / f"{episode_id}.hdf5"
                        
                        if hdf5_file.exists():
                            # Get video duration
                            duration = get_video_duration(mp4_file)
                            
                            if duration is not None and min_duration <= duration <= max_duration:
                                # Create relative paths from dataset root
                                relative_mp4_path = str(mp4_file.relative_to(dataset_root))
                                relative_hdf5_path = str(hdf5_file.relative_to(dataset_root))
                                
                                episode_info = {
                                    'episode_id': episode_id,
                                    'part': part_dir.name,
                                    'task': task_dir.name,
                                    'duration': round(duration, 2),
                                    'mp4_path': relative_mp4_path,
                                    'hdf5_path': relative_hdf5_path
                                }
                                
                                valid_episodes.append(episode_info)
                                total_valid_duration += duration
                                task_valid_count += 1
                                
                                # Update statistics
                                stats_by_part[part_dir.name]['count'] += 1
                                stats_by_part[part_dir.name]['duration'] += duration
                                stats_by_task[task_dir.name]['count'] += 1
                                stats_by_task[task_dir.name]['duration'] += duration
                        
                        # Progress indicator
                        if total_episodes % 1000 == 0:
                            print(f"    Processed {total_episodes} episodes, found {len(valid_episodes)} valid ones so far...")
                    
                    print(f"    Task {task_dir.name}: {task_valid_count} valid episodes out of {len(mp4_files)}")
    
    # Save results to JSON
    output_data = {
        'metadata': {
            'dataset_root': str(dataset_root),
            'min_duration': min_duration,
            'max_duration': max_duration,
            'total_episodes_scanned': total_episodes,
            'valid_episodes_count': len(valid_episodes),
            'total_valid_duration_seconds': round(total_valid_duration, 2),
            'total_valid_duration_hours': round(total_valid_duration / 3600, 2)
        },
        'episodes': valid_episodes
    }
    
    with open(output_json_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"SCAN COMPLETE")
    print(f"{'='*60}")
    print(f"Total episodes scanned: {total_episodes:,}")
    print(f"Valid episodes (3-15s): {len(valid_episodes):,}")
    print(f"Percentage valid: {len(valid_episodes)/total_episodes*100:.1f}%")
    print(f"Total duration of valid episodes: {total_valid_duration:.1f} seconds ({total_valid_duration/3600:.2f} hours)")
    print(f"Average episode duration: {total_valid_duration/len(valid_episodes):.1f} seconds")
    
    print(f"\nResults saved to: {output_json_path}")
    
    # Print statistics by part
    print(f"\nStatistics by part:")
    for part, stats in sorted(stats_by_part.items()):
        print(f"  {part}: {stats['count']:,} episodes, {stats['duration']:.1f}s total ({stats['duration']/3600:.2f}h)")
    
    # Print top 10 tasks by episode count
    print(f"\nTop 10 tasks by episode count:")
    sorted_tasks = sorted(stats_by_task.items(), key=lambda x: x[1]['count'], reverse=True)
    for i, (task, stats) in enumerate(sorted_tasks[:10], 1):
        print(f"  {i:2d}. {task}: {stats['count']:,} episodes, {stats['duration']:.1f}s total")
    
    return len(valid_episodes), total_valid_duration

if __name__ == "__main__":
    dataset_root = Path("/share_data/datasets/EgoDex")
    output_json_path = Path("/home/guantianrui/egodex/valid_episodes_3_15s.json")
    
    scan_egodex_episodes(dataset_root, output_json_path) 