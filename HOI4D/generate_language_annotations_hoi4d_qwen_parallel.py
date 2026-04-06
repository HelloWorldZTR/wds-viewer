#!/usr/bin/env python3
"""
Generate Language Annotations for HOI4D Episodes using Qwen2.5-VL (8-GPU Parallel)

This script uses Qwen2.5-VL model to generate 10 natural language task descriptions 
for each HOI4D episode, using 8 GPUs in parallel for maximum speed.
"""

import os
import sys
import argparse
import json
import torch
import torch.multiprocessing as mp
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from typing import Dict, List, Tuple, Optional
from pathlib import Path


def parse_ids_from_rel_key(rel_key: str) -> Optional[int]:
    """Extract C integer id from rel_key like ZY.../H1/C7/N.../S.../s.../segment_00"""
    C_id = None
    parts = rel_key.replace('\\', '/').split('/')
    for p in parts:
        if p.startswith('C') and p[1:].isdigit():
            C_id = int(p[1:])
    return C_id


def load_action_annotations(episode_key: str, data_root: str) -> List[Dict]:
    """Load action annotations for the specific episode segment."""
    try:
        # Load segment info to get frame range
        segment_info_path = os.path.join(data_root, 'HOI4D_annotations', episode_key, 'segment_info.json')
        if not os.path.exists(segment_info_path):
            print(f"  Warning: segment_info.json not found for {episode_key}")
            return []
        
        with open(segment_info_path, 'r') as f:
            segment_info = json.load(f)
        
        start_frame = segment_info.get('start_frame', 0)
        end_frame = segment_info.get('end_frame', 0)
        
        # Load action annotations
        action_path = os.path.join(data_root, 'HOI4D_annotations', episode_key, 'action', 'color.json')
        if not os.path.exists(action_path):
            print(f"  Warning: action/color.json not found for {episode_key}")
            return []
        
        with open(action_path, 'r') as f:
            action_data = json.load(f)
        
        # Check if action_data has the expected structure
        if not isinstance(action_data, dict) or 'events' not in action_data:
            print(f"  Warning: Unexpected action data structure for {episode_key}")
            return []
        
        events = action_data['events']
        if not isinstance(events, list):
            print(f"  Warning: Events is not a list for {episode_key}")
            return []
        
        # Get video duration and fps for time to frame conversion
        video_duration = action_data.get('info', {}).get('duration', 20.0)  # Default 20 seconds
        fps = 30.0  # Default fps
        
        # Convert time-based events to frame-based and filter by segment
        segment_actions = []
        for event in events:
            if not isinstance(event, dict):
                continue
                
            event_name = event.get('event', 'unknown')
            start_time = event.get('startTime', 0)
            end_time = event.get('endTime', 0)
            
            # Convert time to frame numbers
            start_frame_abs = int(start_time * fps)
            end_frame_abs = int(end_time * fps)
            
            # Check if action overlaps with segment
            if start_frame_abs <= end_frame and end_frame_abs >= start_frame:
                # Adjust action frame range to segment boundaries
                adjusted_start = max(start_frame_abs, start_frame)
                adjusted_end = min(end_frame_abs, end_frame)
                
                segment_actions.append({
                    'action': event_name,
                    'start_frame': adjusted_start - start_frame,  # Relative to segment
                    'end_frame': adjusted_end - start_frame,
                    'duration': adjusted_end - adjusted_start + 1
                })
        
        # Sort by start frame
        segment_actions.sort(key=lambda x: x['start_frame'])
        
        return segment_actions
        
    except Exception as e:
        print(f"  Error loading action annotations for {episode_key}: {e}")
        return []


def collect_hoi4d_episodes(data_root: str) -> List[str]:
    """Collect all episode keys from HOI4D dataset.
    
    Returns:
        List of episode keys (e.g., "ZY20210800001/H1/C7/N01/S001/s01/T1/segment_00")
    """
    episode_keys = set()
    
    # From HOI4D_release
    release_root = os.path.join(data_root, 'HOI4D_release')
    if os.path.exists(release_root):
        for root, dirs, files in os.walk(release_root):
            if 'image.mp4' in files:
                rel_path = os.path.relpath(root, release_root)
                if not rel_path.startswith('.'):
                    # Handle segmented dataset structure: episode/segment_00/align_rgb/image.mp4
                    # We want to extract: episode/segment_00
                    parts = rel_path.replace('\\', '/').split('/')
                    if len(parts) >= 2:
                        # Remove 'align_rgb' from the path
                        if parts[-1] == 'align_rgb':
                            episode_key = '/'.join(parts[:-1])
                        else:
                            episode_key = rel_path
                        
                        if episode_key and episode_key != '.':
                            episode_keys.add(episode_key)
    
    return sorted(list(episode_keys))


def generate_task_descriptions_with_qwen(video_path: str, obj_name: str, segment_actions: List[Dict],
                                        model, processor, max_pixels=252112, fps=10.0) -> List[str]:
    """Generate 10 task descriptions using Qwen2.5-VL model for HOI4D dataset."""
    
    # Create action sequence description
    action_description = ""
    if segment_actions:
        action_description = "Action sequence in this video segment:\n"
        for i, action in enumerate(segment_actions):
            action_description += f"{i+1}. {action['action']} (frames {action['start_frame']}-{action['end_frame']})\n"
        action_description += "\n"
    else:
        action_description = "No specific action annotations available for this segment.\n\n"
    
    # Create prompt for generating 10 diverse task descriptions
    question = f"""
You are a video description generator. Your task is to write **exactly 10** short, parallel descriptions for the core action in a video.

**## Key Principles**

1.  **Parallel Descriptions:** All 10 sentences must describe the same single action and be interchangeable. They are not a sequence.
2.  **Video is Truth:** The visual information in the video is more important than the given object name `{obj_name}`.
3.  **Real vs. Pretend:** If the action is on a real object, describe it. If it's a pretend action on an empty surface, use general terms like `the item` on `the {obj_name}`.

**## A Guide to Creative and Consistent Descriptions**

Your main goal is creativity within strict rules. To ensure diversity, you **must** vary the language across the 10 sentences.

*   **1. You MUST Vary the Object's Name:** Do not repeat `{obj_name}` in every line. Use other visually accurate names.
    *   *If `{obj_name}` is a `bottle`*, you could use: `the container`, `the vessel`, `the plastic receptacle`, `the cylindrical object`.

*   **2. Describe the Action, Not Just the Verb:** Use a rich mix of verbs, adverbs, and adjectives.
    *   **Actions:** `Twist vigorously`, `Gently rotate`, `Turn methodically`, `Unscrew with force`.
    *   **Attributes:** Describe visual details like `the transparent container` or `the metallic tool`. Mix and match these attributes in different sentences.

*   **3. Change Sentence Structure:**
    *   Start with the action: `Rotate the cap of the plastic bottle.`
    *   Rephrase the action: `Unscrew the top from the transparent container.`

**## Absolute Constraints (Apply to ALL 10 sentences)**

*   **No Body Parts:** **Crucially, do NOT mention 'hands', 'fingers', or any body part as a tool.** The action is performed *by* an unseen actor. Focus only on the object being manipulated.
    *   *Correct:* `Twist the cap.`
    *   *Incorrect:* `Twist the cap with your fingers.`
*   **Imperative Verbs Only:** Start every sentence with a verb (e.g., `Turn`, not `Turning`).
*   **No Subjects:** Do not use "I", "you", or "the hand".
*   **Be Consistent Spatially:** Describe the action on the same primary part of the object in all sentences (e.g., always focus on "the bottle's cap", not the "cap" in one sentence and the "body" in another).
*   **Formatting:** Output exactly 10 numbered lines. No other text.

========================================================

**The given object is:** {obj_name}
**{action_description}**

"""
    
    # Prepare messages for Qwen2.5-VL
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": video_path,
                    "max_pixels": max_pixels,
                    "fps": fps,
                },
                {"type": "text", "text": question},
            ],
        }
    ]
    
    try:
        # Clear any residual memory before processing
        torch.cuda.empty_cache()
        
        # Preparation for inference
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            **video_kwargs,
        )
        inputs = inputs.to(model.device)
        
        # Inference with more aggressive memory management
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs, 
                max_new_tokens=256,  # Reduced from 512
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=processor.tokenizer.eos_token_id
            )
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            
            # Aggressive memory cleanup
            del generated_ids, generated_ids_trimmed, inputs
            if 'image_inputs' in locals():
                del image_inputs
            if 'video_inputs' in locals():
                del video_inputs
            if 'video_kwargs' in locals():
                del video_kwargs
            torch.cuda.empty_cache()
            torch.cuda.synchronize()  # Wait for all operations to complete
        
        answer = output_text[0] if output_text else ""
        
        # Parse the response to extract 10 descriptions
        lines = answer.strip().split('\n')
        descriptions = []
        
        for line in lines:
            line = line.strip()
            if line and (line[0].isdigit() or any(line.startswith(f'{i}.') for i in range(1, 11))):
                # Remove numbering and clean up
                clean_line = line.split('.', 1)[-1].strip()
                if clean_line:
                    descriptions.append(clean_line)
        
        # If we don't get exactly 10, pad with variations or truncate
        while len(descriptions) < 10:
            descriptions.append(f"Invalid Invalid Invalid")
        
        return descriptions[:10]  # Ensure exactly 10
        
    except Exception as e:
        print(f"  Error generating descriptions: {e}")
        return [f"Error generating description"] * 10


def generate_annotations_for_episode(episode_key: str, video_path: str, 
                                   cat_map: Dict[int, str], model, processor, data_root: str) -> List[str]:
    """Generate language annotations for a single HOI4D episode using Qwen2.5-VL."""
    # Parse C ID
    C_id = parse_ids_from_rel_key(episode_key)
    
    # Get object name
    obj_name = cat_map.get(C_id, f"object_{C_id}") if C_id is not None else "object"
    
    # Load action annotations for this episode
    segment_actions = load_action_annotations(episode_key, data_root)
    
    # Generate 10 task descriptions using Qwen2.5-VL with action annotations
    descriptions = generate_task_descriptions_with_qwen(video_path, obj_name, segment_actions, model, processor)
    
    return descriptions


def process_episodes_on_gpu(gpu_id: int, episodes: List[str], 
                           data_root: str, instructions_dir: str, model_path: str):
    """Process episodes on a specific GPU."""
    # Set device for this process
    torch.cuda.set_device(gpu_id)
    device = f'cuda:{gpu_id}'
    
    print(f"GPU {gpu_id}: Starting to process {len(episodes)} episodes")
    
    try:
        # Load model on this GPU
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype="auto", device_map={"": device}
        )
        processor = AutoProcessor.from_pretrained(model_path)
        
        print(f"GPU {gpu_id}: Model loaded successfully")
        
    except Exception as e:
        print(f"GPU {gpu_id}: Error loading model: {e}")
        return 0
    
    # Category mapping for HOI4D objects
    cat_map = {}
    fallback = [
        '', 'ToyCar', 'Mug', 'Laptop', 'StorageFurniture', 'Bottle',
        'Safe', 'Bowl', 'Bucket', 'Scissors', '', 'Pliers', 'Kettle',
        'Knife', 'TrashCan', '', '', 'Lamp', 'Stapler', '', 'Chair'
    ]
    for idx, name in enumerate(fallback):
        if name:
            cat_map[idx] = name
    
    processed_count = 0
    
    for i, episode_key in enumerate(episodes):
        print(f"GPU {gpu_id}: [{i+1}/{len(episodes)}] Processing: {episode_key}")
        
        # Get video path
        video_path = os.path.join(data_root, 'HOI4D_release', episode_key, 'align_rgb', 'image.mp4')
        if not os.path.exists(video_path):
            print(f"GPU {gpu_id}: Warning: Video not found at {video_path}")
            continue
        
        try:
            # Print memory usage before processing
            if gpu_id == 0:  # Only print for GPU 0 to avoid spam
                allocated = torch.cuda.memory_allocated(device) / 1024**3
                reserved = torch.cuda.memory_reserved(device) / 1024**3
                print(f"GPU {gpu_id}: Memory before processing: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")
                
                # If reserved memory is getting too high, force cleanup
                if reserved > 70.0:  # If reserved > 70GB
                    print(f"GPU {gpu_id}: High reserved memory detected, forcing cleanup...")
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    allocated = torch.cuda.memory_allocated(device) / 1024**3
                    reserved = torch.cuda.memory_reserved(device) / 1024**3
                    print(f"GPU {gpu_id}: Memory after cleanup: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")
            
            descriptions = generate_annotations_for_episode(episode_key, video_path, cat_map, model, processor, data_root)
            if descriptions and not all("Invalid" in desc for desc in descriptions):
                # Create episode directory in HOI4D_instructions
                episode_dir = os.path.join(instructions_dir, episode_key)
                os.makedirs(episode_dir, exist_ok=True)
                
                # Save descriptions as JSON array
                output_file = os.path.join(episode_dir, 'instructions.json')
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(descriptions, f, indent=2, ensure_ascii=False)
                
                processed_count += 1
                
                # Print summary
                C_id = parse_ids_from_rel_key(episode_key)
                obj_name = cat_map.get(C_id, f"object_{C_id}") if C_id is not None else "object"
                print(f"GPU {gpu_id}: Episode: {episode_key}")
                print(f"GPU {gpu_id}: C_id: {C_id}, Object: {obj_name}")
                print(f"GPU {gpu_id}: Generated {len(descriptions)} descriptions")
                print(f"GPU {gpu_id}: Saved to: {output_file}")
                
                # Show first few descriptions
                for j, desc in enumerate(descriptions[:3]):
                    print(f"GPU {gpu_id}:   {j+1}. {desc}")
                if len(descriptions) > 3:
                    print(f"GPU {gpu_id}:   ... and {len(descriptions)-3} more")
                    
                # Clean up after successful processing
                torch.cuda.empty_cache()
            else:
                print(f"GPU {gpu_id}: Failed to generate valid annotations")
                
        except Exception as e:
            print(f"GPU {gpu_id}: Error processing episode {episode_key}: {e}")
            # Clear memory after error
            torch.cuda.empty_cache()
            continue
    
    print(f"GPU {gpu_id}: Completed processing {processed_count}/{len(episodes)} episodes")
    return processed_count


def main():
    # Set environment variables to reduce memory fragmentation
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    parser = argparse.ArgumentParser(description='Generate language annotations for HOI4D episodes using Qwen2.5-VL (8-GPU Parallel)')
    parser.add_argument('--data_root', type=str, default='/share_data/datasets/hoi4d_segmented',
                       help='Root directory of HOI4D dataset')
    parser.add_argument('--model_path', type=str, default='/share_data/checkpoints/Qwen2.5-VL-32B-Instruct',
                       help='Path to Qwen2.5-VL model')
    parser.add_argument('--episode_filter', type=str, default=None,
                       help='Filter episodes by substring (optional)')
    parser.add_argument('--max_episodes', type=int, default=None,
                       help='Maximum number of episodes to process (for testing)')
    parser.add_argument('--fps', type=float, default=8.0,
                       help='FPS for video encoding (reduced to save memory)')
    parser.add_argument('--max_pixels', type=int, default=100000,
                       help='Max pixels for video processing (further reduced to save memory)')
    parser.add_argument('--num_gpus', type=int, default=8,
                       help='Number of GPUs to use')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.data_root):
        print(f"Error: Data root does not exist: {args.data_root}")
        return 1
    
    if not os.path.exists(args.model_path):
        print(f"Error: Model path does not exist: {args.model_path}")
        return 1
    
    # Collect episodes
    print("Collecting episodes...")
    episodes = collect_hoi4d_episodes(args.data_root)
    
    # Debug: show first few episodes
    if episodes:
        print(f"Sample episode keys:")
        for i, ep in enumerate(episodes[:5]):
            print(f"  {i+1}. {ep}")
        if len(episodes) > 5:
            print(f"  ... and {len(episodes)-5} more")
    
    if args.episode_filter:
        episodes = [e for e in episodes if args.episode_filter in e]
        print(f"Filtered to {len(episodes)} episodes containing '{args.episode_filter}'")
    
    if args.max_episodes:
        episodes = episodes[:args.max_episodes]
        print(f"Limited to first {len(episodes)} episodes")
    
    if not episodes:
        print("No episodes found to process")
        return 1
    
    print(f"Found {len(episodes)} episodes to process")
    
    # Create HOI4D_instructions directory
    instructions_dir = os.path.join(args.data_root, 'HOI4D_instructions')
    os.makedirs(instructions_dir, exist_ok=True)
    print(f"Created instructions directory: {instructions_dir}")
    
    # Split episodes across GPUs
    num_gpus = min(args.num_gpus, torch.cuda.device_count())
    episodes_per_gpu = len(episodes) // num_gpus
    remainder = len(episodes) % num_gpus
    
    print(f"Using {num_gpus} GPUs")
    print(f"Episodes per GPU: {episodes_per_gpu} (base) + {1 if remainder > 0 else 0} (remainder)")
    
    # Start multiprocessing
    mp.set_start_method('spawn', force=True)
    processes = []
    
    start_idx = 0
    for gpu_id in range(num_gpus):
        # Calculate episodes for this GPU
        if gpu_id < remainder:
            gpu_episodes = episodes_per_gpu + 1
        else:
            gpu_episodes = episodes_per_gpu
        
        end_idx = start_idx + gpu_episodes
        gpu_episode_list = episodes[start_idx:end_idx]
        
        if gpu_episode_list:  # Only create process if there are episodes to process
            p = mp.Process(target=process_episodes_on_gpu, 
                          args=(gpu_id, gpu_episode_list, args.data_root, instructions_dir, args.model_path))
            processes.append(p)
            p.start()
        
        start_idx = end_idx
    
    # Wait for all processes to complete
    for p in processes:
        p.join()
    
    print(f"\n=== Summary ===")
    print(f"Total episodes: {len(episodes)}")
    print(f"Instructions saved to: {instructions_dir}")
    print(f"All GPUs completed processing")
    
    return 0


if __name__ == '__main__':
    sys.exit(main()) 