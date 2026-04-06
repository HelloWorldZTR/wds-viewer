#!/usr/bin/env python3
"""
Filter episodes script for egodex dataset.
Reads clean_episodes.json, removes episodes listed in outlier_episodes.json,
and saves the filtered result to a new JSON file.
"""

import json
import os
from pathlib import Path

def main():
    # Define file paths
    base_dir = Path.home() / "egodex"
    clean_episodes_path = base_dir / "clean_episodes.json"
    outlier_episodes_path = base_dir / "mano_analysis" / "outlier_episodes.json"
    output_path = base_dir / "filtered_episodes.json"
    
    print(f"Reading clean episodes from: {clean_episodes_path}")
    print(f"Reading outlier episodes from: {outlier_episodes_path}")
    print(f"Output will be saved to: {output_path}")
    
    try:
        # Read clean episodes
        with open(clean_episodes_path, 'r', encoding='utf-8') as f:
            clean_data = json.load(f)
        
        # Extract episodes from clean_episodes.json
        clean_episodes = clean_data.get('episodes', [])
        print(f"Loaded {len(clean_episodes)} clean episodes")
        
        # Read outlier episodes
        with open(outlier_episodes_path, 'r', encoding='utf-8') as f:
            outlier_data = json.load(f)
        
        # Extract outlier episodes from outlier_episodes.json
        outlier_episodes_list = outlier_data.get('outlier_episodes', [])
        print(f"Loaded {len(outlier_episodes_list)} outlier episodes")
        
        # Convert outlier episodes to a set of unique identifiers for faster lookup
        # Use (episode_id, part, task) as unique identifier since episode_id can be reused across tasks
        outlier_set = set()
        for outlier_ep in outlier_episodes_list:
            if isinstance(outlier_ep, dict):
                episode_id = outlier_ep.get('episode_id')
                part = outlier_ep.get('part', '')
                task = outlier_ep.get('task', '')
                if episode_id:
                    # Create unique identifier tuple
                    identifier = (episode_id, part, task)
                    outlier_set.add(identifier)
        
        print(f"Outlier episode identifiers to exclude: {len(outlier_set)}")
        
        # Filter clean episodes - remove episodes that are in outlier list
        filtered_episodes = []
        excluded_count = 0
        
        for episode in clean_episodes:
            if isinstance(episode, dict):
                episode_id = episode.get('episode_id')
                part = episode.get('part', '')
                task = episode.get('task', '')
                
                if episode_id:
                    # Create unique identifier tuple for this episode
                    identifier = (episode_id, part, task)
                    if identifier not in outlier_set:
                        filtered_episodes.append(episode)
                    else:
                        excluded_count += 1
                        print(f"Excluding episode: {identifier}")
                else:
                    # If no episode_id, keep the episode (shouldn't happen but be safe)
                    filtered_episodes.append(episode)
            else:
                # If episode is not a dict, keep it (shouldn't happen but be safe)
                filtered_episodes.append(episode)
        
        print(f"Filtered out {excluded_count} episodes")
        print(f"Remaining episodes: {len(filtered_episodes)}")
        
        # Create output structure maintaining the original format
        output_data = {
            "metadata": {
                "original_clean_episodes": len(clean_episodes),
                "outlier_episodes_excluded": excluded_count,
                "final_filtered_episodes": len(filtered_episodes),
                "retention_rate": len(filtered_episodes) / len(clean_episodes) if len(clean_episodes) > 0 else 0,
                "source_files": {
                    "clean_episodes": str(clean_episodes_path),
                    "outlier_episodes": str(outlier_episodes_path)
                },
                "original_metadata": clean_data.get('metadata', {})
            },
            "episodes": filtered_episodes
        }
        
        # Save filtered episodes to new file
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"Successfully saved filtered episodes to: {output_path}")
        
    except FileNotFoundError as e:
        print(f"Error: File not found - {e}")
        print("Please make sure the input files exist at the specified paths.")
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON format - {e}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main() 