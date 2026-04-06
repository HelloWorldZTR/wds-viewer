from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


'''
# Messages containing a images list as a video and a text query
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "video",
                "video": [
                    "file:///path/to/frame1.jpg",
                    "file:///path/to/frame2.jpg",
                    "file:///path/to/frame3.jpg",
                    "file:///path/to/frame4.jpg",
                ],
            },
            {"type": "text", "text": "Describe this video."},
        ],
    }
]
'''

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

**The given triplet is:** (brush, brush, plate)

"""


# Messages containing a local video path and a text query
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "video",
                "video": "/share_data/datasets/taco/Egocentric_RGB_Videos/(brush, brush, plate)/20230919_030/color.mp4",
                "max_pixels": 302112,
                "fps": 10.0,
            },
            {"type": "text", "text": question},
        ],
    }
]
'''
# Messages containing a video url and a text query
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "video",
                "video": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen2-VL/space_woaudio.mp4",
                "min_pixels": 4 * 28 * 28,
                "max_pixels": 256 * 28 * 28,
                "total_pixels": 20480 * 28 * 28,
            },
            {"type": "text", "text": "Describe this video."},
        ],
    }
]
'''

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    "/share_data/checkpoints/Qwen2.5-VL-32B-Instruct", torch_dtype="auto", device_map="auto"
)
processor = AutoProcessor.from_pretrained("/share_data/checkpoints/Qwen2.5-VL-32B-Instruct")

# Preparation for inference
text = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    # fps=30.0,
    padding=True,
    return_tensors="pt",
    **video_kwargs,
)
inputs = inputs.to("cuda")

# Inference
generated_ids = model.generate(**inputs, max_new_tokens=256)
generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
print(output_text)