from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info

MODEL_PATH = "/share_data/checkpoints/Qwen2.5-VL-72B-Instruct"

llm = LLM(
    model=MODEL_PATH,
    limit_mm_per_prompt={"image": 10, "video": 20},
)

sampling_params = SamplingParams(
    temperature=0.1,
    top_p=0.001,
    repetition_penalty=1.05,
    max_tokens=256,
    stop_token_ids=[],
)

# For video input, you can pass following values instead:
# "type": "video",
# "video": "<video URL>",


question = f"""
You are a video description generator. Your task is to write **exactly 20** short, independent, and parallel descriptions for the single action shown in a video.

**## Core Rules**

1.  **20 Sentences are Parallel, NOT a Sequence:** Each sentence must be a complete, standalone description of the same action. They should be interchangeable, like 20 different ways to say the same thing. Do not make later sentences a continuation of earlier ones.

2.  **Trust the Video Over the Triplet:** The triplet `(verb, tool, object)` is a hint. The visual evidence from the video is the final truth.

3.  **The MOST IMPORTANT Rule - Real vs. Pretend Actions:**
    *   **If you see a REAL object being acted on:** Describe that real object.
        *   *Example:* For `(slice, knife, apple)`, you see an apple, so you describe slicing "the apple".
    *   **If the action is PRETEND (on an empty surface/container):**
        *   Do NOT invent an object (like "cucumber").
        *   Instead, use a **general word** like `the item`, `the object`, `the contents`, or `the food`.
        *   Use the object from the triplet (e.g., `plate`, `bowl`) as the **location**.
        *   *Example:* For `(cut, knife, plate)`, you see cutting on an EMPTY plate. Your description must be "Cut **the item** on the plate."

**## How to Make Sentences Diverse**

Vary your descriptions by changing small details you see in the video:
*   Attributes of the tool or location (e.g., "the silver knife," "the white ceramic plate").
*   The general word you use for pretend objects (`item`, `object`, `contents`).
*   The style of the motion ("slice quickly," "chop carefully").

**## Global Constraints (Apply to ALL 20 sentences)**

*   Start with an imperative verb (e.g., "Cut", not "Cutting").
*   Do not use a subject ("I" or "hands").
*   Always use "the" for objects ("the plate", "the item").
*   Keep sentences short, simple, and of similar length.
*   Ignore any small silver markers on the hands or objects.

**## Formatting**

*   Output exactly 20 numbered lines (1. ... 20.).
*   Do not add any other text, comments, or explanations.

### **Examples that Show the Logic**

*   **Triplet:** `(slice, knife, apple)` → Slice the round red apple with the sharp silver knife.
    *   *(Logic: A real, visible apple is being sliced.)*
*   **Triplet:** `(cut, knife, plate)` → Cut the item on the white plate with the silver knife.
    *   *(Logic: A pretend action on an empty plate, so use a general word like "item".)*
*   **Triplet:** `(scoop, spoon, bowl)` → Scoop the contents from the empty ceramic bowl with a metal spoon.
    *   *(Logic: A pretend action in an empty bowl, so use a general word like "contents".)*
*   **Triplet:** `(rotate, handle, door)` → Rotate the silver door handle clockwise.
    *   *(Logic: A real, visible handle is being rotated.)*

========================================================

**The given triplet is:** (brush, brush, plate)

"""

video_messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": [
            {"type": "text", "text": question},
            {
                "type": "video", 
                "video": "/share_data/datasets/taco/Egocentric_RGB_Videos/(brush, brush, plate)/20230919_030/color.mp4",
                "total_pixels": 24576 * 28 * 28, "min_pixels": 16 * 28 * 28
            }
        ]
    },
]

# Here we use video messages as a demonstration
messages = video_messages

processor = AutoProcessor.from_pretrained(MODEL_PATH)
prompt = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)

mm_data = {}
if video_inputs is not None:
    mm_data["video"] = video_inputs

llm_inputs = {
    "prompt": prompt,
    "multi_modal_data": mm_data,

    # FPS will be returned in video_kwargs
    "mm_processor_kwargs": video_kwargs,
}

outputs = llm.generate([llm_inputs], sampling_params=sampling_params)
generated_text = outputs[0].outputs[0].text

print(generated_text)