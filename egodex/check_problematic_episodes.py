#!/usr/bin/env python3
"""
Script to check for problematic episodes in EgoDex dataset by analyzing
inconsistencies between llm_objects and llm_description in HDF5 files.
"""

import json
import h5py
import re
from pathlib import Path
from collections import defaultdict

def clean_object_name(obj_name):
    """Clean object name by removing numbers and common prefixes/suffixes."""
    import re
    if not obj_name:
        return ""
    
    # Convert to lowercase
    obj_name = obj_name.lower().strip()
    
    # Remove numbers from the beginning or end of the string
    # Examples: "4object" -> "object", "object4" -> "object"
    obj_name = re.sub(r'^\d+', '', obj_name)  # Remove leading numbers
    obj_name = re.sub(r'\d+$', '', obj_name)  # Remove trailing numbers
    
    return obj_name.strip()

def check_object_in_description(obj_name, description):
    """Check if an object name (or its cleaned version) appears in the description."""
    if not obj_name or not description:
        return False
    
    description_lower = description.lower()
    obj_lower = obj_name.lower()
    
    # Check original object name
    if obj_lower in description_lower:
        return True
    
    # Check cleaned object name (without numbers)
    cleaned_obj = clean_object_name(obj_name)
    if cleaned_obj and cleaned_obj in description_lower:
        return True
    
    # Check if any word in the object name appears in description
    obj_words = obj_lower.split()
    for word in obj_words:
        if len(word) > 2 and word in description_lower:  # Only check meaningful words
            return True
    
    return False

def check_episode_consistency(hdf5_path):
    """Check consistency between llm_objects and llm_description in an episode."""
    try:
        with h5py.File(hdf5_path, 'r') as f:
            # Get llm_objects from attributes
            llm_objects = []
            if 'llm_objects' in f.attrs:
                llm_objects_data = f.attrs['llm_objects']
                
                # Handle numpy array of strings (most common case)
                if hasattr(llm_objects_data, '__iter__') and not isinstance(llm_objects_data, (str, bytes)):
                    # It's an array-like object
                    llm_objects = [obj.decode('utf-8') if isinstance(obj, bytes) else str(obj) for obj in llm_objects_data]
                elif isinstance(llm_objects_data, bytes):
                    # If it's a single bytes object, decode it
                    llm_objects_str = llm_objects_data.decode('utf-8')
                    # Try to parse as JSON array or split by delimiter
                    try:
                        import json
                        llm_objects = json.loads(llm_objects_str)
                    except:
                        # If not JSON, try splitting by common delimiters
                        llm_objects = [obj.strip() for obj in llm_objects_str.split(',') if obj.strip()]
                else:
                    # Convert to string and handle
                    llm_objects_str = str(llm_objects_data)
                    # Remove brackets and quotes, then split
                    if llm_objects_str.startswith('[') and llm_objects_str.endswith(']'):
                        llm_objects_str = llm_objects_str[1:-1]  # Remove outer brackets
                    # Split by spaces or quotes and clean up
                    import re
                    # Extract quoted strings
                    quoted_items = re.findall(r"'([^']*)'", llm_objects_str)
                    if quoted_items:
                        llm_objects = quoted_items
                    else:
                        # Fallback: split by spaces and clean
                        llm_objects = [obj.strip("'\"") for obj in llm_objects_str.split() if obj.strip("'\"")]
            
            # Get llm_description from attributes
            llm_description = ""
            if 'llm_description' in f.attrs:
                desc_data = f.attrs['llm_description']
                if isinstance(desc_data, bytes):
                    llm_description = desc_data.decode('utf-8')
                else:
                    llm_description = str(desc_data)
            
            # Check for alternative description fields
            if not llm_description and 'llm_description2' in f.attrs:
                desc_data = f.attrs['llm_description2']
                if isinstance(desc_data, bytes):
                    llm_description = desc_data.decode('utf-8')
                else:
                    llm_description = str(desc_data)
            
            return llm_objects, llm_description
    
    except Exception as e:
        print(f"Error reading {hdf5_path}: {e}")
        return None, None

def analyze_episode(episode_info, dataset_root):
    """Analyze a single episode for potential problems."""
    episode_id = episode_info['episode_id']
    part = episode_info['part']
    task = episode_info['task']
    hdf5_path = Path(dataset_root) / episode_info['hdf5_path']
        
    if not hdf5_path.exists():
        return {
            'episode_id': episode_id,
            'task': task,
            'part': part,
            'issue': 'hdf5_file_not_found',
            'details': f"HDF5 file not found: {hdf5_path}"
        }
    
    llm_objects, llm_description = check_episode_consistency(hdf5_path)
    
    if llm_objects is None or llm_description is None:
        return {
            'episode_id': episode_id,
            'task': task,
            'part': part,
            'issue': 'failed_to_read_hdf5',
            'details': "Could not read llm_objects or llm_description from HDF5 file"
        }
    
    # Check for objects that appear in llm_objects but not mentioned in description
    missing_objects = []
    missing_details = []
    
    for obj in llm_objects:
        if not check_object_in_description(obj, llm_description):
            missing_objects.append(obj)
            cleaned_obj = clean_object_name(obj)
            missing_details.append({
                'original': obj,
                'cleaned': cleaned_obj,
                'found_in_description': False
            })
            
    if hdf5_path.name[-8:] == '474.hdf5':
        print(hdf5_path.name)
        print("Raw llm_objects:", llm_objects)
        print("Description:", llm_description)
        print("Missing objects:", missing_objects)
        # Test each object individually
        for obj in llm_objects:
            found = check_object_in_description(obj, llm_description)
            print(f"  '{obj}' found in description: {found}")
    # Only report if there are missing objects
    if missing_objects:
        return {
            'episode_id': episode_id,
            'task': task,
            'part': part,
            'llm_objects': llm_objects,
            'llm_description': llm_description,
            'missing_objects': missing_objects,
            'missing_details': missing_details,
            'issue_type': 'objects_not_in_description',
            'hdf5_path': str(hdf5_path)
        }
    
    return None

def check_problematic_episodes(valid_episodes_json, dataset_root, output_json):
    """Main function to check for problematic episodes."""
    
    # Load valid episodes
    with open(valid_episodes_json, 'r') as f:
        data = json.load(f)
    
    episodes = data['episodes']
    print(f"Checking {len(episodes)} episodes for potential problems...")
    
    problematic_episodes = []
    
    for i, episode in enumerate(episodes, 1):
        if i % 1000 == 0:
            print(f"Processed {i}/{len(episodes)} episodes...")
        
        problem = analyze_episode(episode, dataset_root)
        if problem:
            problematic_episodes.append(problem)
    
    # Save results
    output_data = {
        'metadata': {
            'total_episodes_checked': len(episodes),
            'problematic_episodes_found': len(problematic_episodes),
            'dataset_root': dataset_root,
            'source_file': valid_episodes_json
        },
        'problematic_episodes': problematic_episodes
    }
    
    with open(output_json, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    # Print summary
    print(f"\n{'='*60}")
    print(f"ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"Total episodes checked: {len(episodes)}")
    print(f"Problematic episodes found: {len(problematic_episodes)}")
    print(f"Percentage problematic: {len(problematic_episodes)/len(episodes)*100:.1f}%")
    
    # Count missing objects statistics
    total_missing_objects = sum(len(ep['missing_objects']) for ep in problematic_episodes)
    
    print(f"\nMissing objects statistics:")
    print(f"  Total missing objects: {total_missing_objects}")
    print(f"  Average missing objects per problematic episode: {total_missing_objects/len(problematic_episodes):.1f}" if problematic_episodes else "  No problematic episodes")
    
    # Show some examples
    print(f"\nFirst 5 problematic episodes:")
    for i, episode in enumerate(problematic_episodes[:5], 1):
        print(f"{i}. Episode {episode['episode_id']} in task '{episode['task']}':")
        print(f"   Missing objects: {episode['missing_objects']}")
        print(f"   Description: {episode['llm_description'][:100]}..." if len(episode['llm_description']) > 100 else f"   Description: {episode['llm_description']}")
        print()
    
    print(f"\nResults saved to: {output_json}")
    
    return len(problematic_episodes)

def debug_hdf5_structure(hdf5_path):
    """Debug function to explore HDF5 file structure."""
    try:
        with h5py.File(hdf5_path, 'r') as f:
            print(f"HDF5 file: {hdf5_path}")
            print(f"Top-level keys: {list(f.keys())}")
            print(f"Attributes: {list(f.attrs.keys())}")
            
            # Look for LLM-related attributes
            llm_attrs = []
            for attr_name in f.attrs.keys():
                if 'llm' in attr_name.lower():
                    llm_attrs.append(attr_name)
                    attr_value = f.attrs[attr_name]
                    if isinstance(attr_value, bytes):
                        print(f"  {attr_name}: {attr_value.decode('utf-8')[:100]}...")
                    else:
                        print(f"  {attr_name}: {str(attr_value)[:100]}...")
            
            print(f"LLM attributes found: {llm_attrs}")
            
    except Exception as e:
        print(f"Error debugging {hdf5_path}: {e}")

if __name__ == "__main__":
    valid_episodes_json = "/home/guantianrui/egodex/valid_episodes_3_15s.json"
    dataset_root = "/share_data/datasets/EgoDex"
    output_json = "/home/guantianrui/egodex/problematic_episodes.json"
    
    # Debug a specific file first
    debug_file = Path(dataset_root) / "part2" / "basic_pick_place" / "474.hdf5"
    if debug_file.exists():
        print("=== DEBUGGING HDF5 STRUCTURE ===")
        debug_hdf5_structure(debug_file)
        print("=== END DEBUG ===\n")
    
    print(f"Valid episodes file: {valid_episodes_json}")
    print(f"Dataset root: {dataset_root}")
    print(f"Output file: {output_json}")
    
    check_problematic_episodes(valid_episodes_json, dataset_root, output_json) 