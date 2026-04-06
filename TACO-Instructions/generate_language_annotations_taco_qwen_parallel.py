#!/usr/bin/env python3
"""
Generate Language Annotations for TACO Episodes using Qwen2.5-VL (8-GPU Parallel)

This script uses Qwen2.5-VL model to generate 10 natural language task descriptions 
for each TACO episode, using 8 GPUs in parallel for maximum speed.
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


def parse_triplet_from_path(triplet_path: str) -> Tuple[str, str, str]:
    """Extract action, tool, object from triplet path like '(dust, roller, pan)'"""
    # Remove parentheses and split by comma
    triplet_str = triplet_path.strip('()')
    parts = [part.strip() for part in triplet_str.split(',')]
    
    if len(parts) >= 3:
        action, tool, obj = parts[0], parts[1], parts[2]
        return action, tool, obj
    else:
        # Fallback: try to parse from path
        return "action", "tool", "object"


def collect_taco_episodes(data_root: str) -> List[Tuple[str, str, str]]:
    """Collect all TACO episodes from dataset.
    
    Returns:
        List of (triplet, sequence_name, episode_key) tuples
    """
    episodes = []
    
    # From Egocentric_RGB_Videos
    rgb_root = os.path.join(data_root, 'Egocentric_RGB_Videos')
    if os.path.exists(rgb_root):
        for triplet_dir in os.listdir(rgb_root):
            triplet_path = os.path.join(rgb_root, triplet_dir)
            if os.path.isdir(triplet_path):
                for sequence_dir in os.listdir(triplet_path):
                    sequence_path = os.path.join(triplet_path, sequence_dir)
                    if os.path.isdir(sequence_path):
                        # Check if color.mp4 exists
                        video_path = os.path.join(sequence_path, 'color.mp4')
                        if os.path.exists(video_path):
                            episode_key = f"{triplet_dir}/{sequence_dir}"
                            episodes.append((triplet_dir, sequence_dir, episode_key))
    
    return sorted(episodes, key=lambda x: x[2])


def generate_task_descriptions_with_qwen(video_path: str, action: str, tool: str, obj: str,
                                        model, processor, max_pixels=302112, fps=10.0) -> List[str]:
    """Generate 10 task descriptions using Qwen2.5-VL model for TACO dataset."""
    
    # Create prompt for generating 10 diverse task descriptions
    question = f"""
You are a video description generator. Your task is to write **exactly 10** short, independent, and parallel descriptions for the single, core action shown in a video.

**## Core Rules**

1.  **10 Sentences are Parallel, NOT a Sequence:** Each sentence must be a complete, standalone description of the same core action. They should be interchangeable, like 10 different ways to say the same thing. Do not make later sentences a continuation of earlier ones.

2.  **Trust the Video Over the Triplet:** The triplet `(verb, tool, object)` is a hint. The visual evidence from the video is the final truth. This is the most important rule.

3.  **Real vs. Pretend Actions:**
    *   **If you see a REAL object being acted on:** Describe that real object.
    *   **If the action is PRETEND (on an empty surface/container):** Do NOT invent an object (like "cucumber"). Instead, use a **general word** like `the item`, `the object`, `the contents`, and use the object from the triplet (e.g., `plate`) as the **location**. *Example:* "Cut **the item** on the plate."

**## How to Actively Create Diverse Sentences**

Your goal is to be creative **within** the rules. The spatial constraint below ensures consistency. Use the following techniques liberally to ensure the 10 sentences are genuinely different from each other.

*   **1. Vary Core Nouns (Tool & Object):** This is a powerful way to add variety. Instead of always using the exact noun from the triplet, use visually accurate synonyms or descriptive alternatives.
    *   ***Object Examples (`plate`):*** `the dish`, `the flat container`, `the ceramic surface`, `the piece of flatware`.
    *   ***Tool Examples (`brush`):*** `the scrubber`, `the cleaning tool`, `the bristled implement`, `the cleaning utensil`.
    *   ***CRITICAL:*** The alternative noun MUST be a truthful description of what is seen in the video. Do not call a plate a bowl.

*   **2. Vary Action Words (Verbs & Adverbs):** Go beyond simple verbs. Think about the *manner* of the action.
    *   *Examples:* `Scrub vigorously`, `Gently wipe`, `Polish in a circular motion`, `Methodically cleanse`, `Brush back and forth`, `Apply steady pressure with the tool`.

*   **3. Vary Object & Tool Attributes (Adjectives):** Observe the visual details of both the tool and the object and **mix and match them with the nouns in each sentence**.
    *   ***Tool Attribute Examples:*** `with white bristles`, `plastic-handled`, `wide`, `stiff`.
    *   ***Object Attribute Examples:*** `round`, `glossy white`, `dinner`, `flat`.
    *   ***Combine with nouns:*** One sentence might use `the wide scrubber` on `the round dish`, another might use `the bristled implement` on `the glossy ceramic surface`.

*   **4. Vary Sentence Structure and Phrasing:** While keeping the imperative verb start, change the word order and connecting words.
    *   *Example Structures:*
        *   `[Action Verb] the [Attribute] dish with the [Attribute] scrubber.`
        *   `Use the [Attribute] cleaning tool to [Action Verb] the [Attribute] plate.`
        *   `With the [Attribute] bristled implement, [Action Verb] the [Attribute] flatware's surface.`
        *   `[Action Verb] away grime from the [Attribute] ceramic surface using the [Attribute] utensil.`

**## Spatial Consistency Constraint**

*   **Identify the single, primary surface or area where the action occurs and consistently describe that location in all 10 sentences.**
*   **Do NOT describe different parts of the object in different sentences.** For example, if the action is brushing a plate, do not describe brushing the "inside" in one sentence, the "outside" in another, and the "rim" in a third. Choose one consistent perspective (e.g., "the surface of the plate" or "the face of the dish").

**## Global Constraints (Apply to ALL 10 sentences)**

*   Start with an imperative verb (e.g., "Cut", not "Cutting").
*   Do not use a subject ("I" or "hands").
*   Always use "the" for objects.
*   Keep sentences short, simple, and of similar length.
*   Ignore any small silver markers on the hands or objects.

**## Formatting**

*   Output exactly 10 numbered lines (1. ... 10.).
*   Do not add any other text, comments, or explanations.

========================================================

**The given triplet is:** ({action}, {tool}, {obj})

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
        
        # Inference
        with torch.no_grad():
            generated_ids = model.generate(**inputs, max_new_tokens=512, do_sample=True)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        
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


def generate_annotations_for_episode(triplet: str, sequence_name: str, video_path: str, 
                                   model, processor) -> List[str]:
    """Generate language annotations for a single TACO episode using Qwen2.5-VL."""
    # Parse triplet to get action, tool, object
    action, tool, obj = parse_triplet_from_path(triplet)
    
    # Generate 10 task descriptions using Qwen2.5-VL
    descriptions = generate_task_descriptions_with_qwen(video_path, action, tool, obj, model, processor)
    
    return descriptions


def process_episodes_on_gpu(gpu_id: int, episodes: List[Tuple[str, str, str]], 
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
    
    processed_count = 0
    
    for i, (triplet, sequence_name, episode_key) in enumerate(episodes):
        print(f"GPU {gpu_id}: [{i+1}/{len(episodes)}] Processing: {episode_key}")
        
        # Get video path
        video_path = os.path.join(data_root, 'Egocentric_RGB_Videos', triplet, sequence_name, 'color.mp4')
        if not os.path.exists(video_path):
            print(f"GPU {gpu_id}: Warning: Video not found at {video_path}")
            continue
        
        try:
            descriptions = generate_annotations_for_episode(triplet, sequence_name, video_path, model, processor)
            if descriptions and not all("Invalid" in desc for desc in descriptions):
                # Create triplet directory in TACO/Instruction
                triplet_dir = os.path.join(instructions_dir, triplet)
                os.makedirs(triplet_dir, exist_ok=True)
                
                # Save descriptions as JSON array directly under triplet directory
                output_file = os.path.join(triplet_dir, f'{sequence_name}.json')
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(descriptions, f, indent=2, ensure_ascii=False)
                
                processed_count += 1
                
                # Print summary
                action, tool, obj = parse_triplet_from_path(triplet)
                print(f"GPU {gpu_id}: Episode: {episode_key}")
                print(f"GPU {gpu_id}: Task: {action} the {obj} with the {tool}")
                print(f"GPU {gpu_id}: Generated {len(descriptions)} descriptions")
                print(f"GPU {gpu_id}: Saved to: {output_file}")
                
                # Show first few descriptions
                for j, desc in enumerate(descriptions[:3]):
                    print(f"GPU {gpu_id}:   {j+1}. {desc}")
                if len(descriptions) > 3:
                    print(f"GPU {gpu_id}:   ... and {len(descriptions)-3} more")
            else:
                print(f"GPU {gpu_id}: Failed to generate valid annotations")
                
        except Exception as e:
            print(f"GPU {gpu_id}: Error processing episode {episode_key}: {e}")
            continue
    
    print(f"GPU {gpu_id}: Completed processing {processed_count}/{len(episodes)} episodes")
    return processed_count


def main():
    parser = argparse.ArgumentParser(description='Generate language annotations for TACO episodes using Qwen2.5-VL (8-GPU Parallel)')
    parser.add_argument('--data_root', type=str, default='/share_data/datasets/taco',
                       help='Root directory of TACO dataset')
    parser.add_argument('--model_path', type=str, default='/share_data/checkpoints/Qwen2.5-VL-32B-Instruct',
                       help='Path to Qwen2.5-VL model')
    parser.add_argument('--episode_filter', type=str, default=None,
                       help='Filter episodes by substring (optional)')
    parser.add_argument('--max_episodes', type=int, default=None,
                       help='Maximum number of episodes to process (for testing)')
    parser.add_argument('--fps', type=float, default=10.0,
                       help='FPS for video encoding')
    parser.add_argument('--max_pixels', type=int, default=302112,
                       help='Max pixels for video processing')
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
    episodes = collect_taco_episodes(args.data_root)
    
    # Debug: show first few episodes
    if episodes:
        print(f"Sample episode keys:")
        for i, (triplet, sequence, episode_key) in enumerate(episodes[:5]):
            print(f"  {i+1}. {episode_key}")
            print(f"     Triplet: {triplet}")
            print(f"     Sequence: {sequence}")
        if len(episodes) > 5:
            print(f"  ... and {len(episodes)-5} more")
    
    if args.episode_filter:
        episodes = [(t, s, k) for t, s, k in episodes if args.episode_filter in k]
        print(f"Filtered to {len(episodes)} episodes containing '{args.episode_filter}'")
    
    if args.max_episodes:
        episodes = episodes[:args.max_episodes]
        print(f"Limited to first {len(episodes)} episodes")
    
    if not episodes:
        print("No episodes found to process")
        return 1
    
    print(f"Found {len(episodes)} episodes to process")
    
    # Create TACO/Instruction directory
    instructions_dir = os.path.join(args.data_root, 'Instruction')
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
