#!/usr/bin/env python3
import os
import sys
import argparse
import pickle
from typing import Dict, List, Tuple, Optional

import numpy as np
import zarr
import json
import csv
import cv2
import glob

# Optional accelerators
try:
    import decord
    _HAS_DECORD = True
except Exception:
    _HAS_DECORD = False


INSTRUCTION_PLACEHOLDER = "do something useful"
INSTRUCTION_MAX_CHARS = 512
HOI4D_DEF_ROOT = "/home/guantianrui/HOI4D/HOI4D-Instructions/definitions"
TASK_DEF_CSV = os.path.join(HOI4D_DEF_ROOT, "task", "task_definitions.csv")
LABEL_CSV = os.path.join(HOI4D_DEF_ROOT, "motion segmentation", "label.csv")


def axis_angle_to_rotmat(axis_angle: np.ndarray) -> np.ndarray:
    aa = np.asarray(axis_angle, dtype=np.float32)
    angle = float(np.linalg.norm(aa))
    if angle < 1e-8:
        return np.eye(3, dtype=np.float32)
    axis = aa / angle
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    c = np.cos(angle)
    s = np.sin(angle)
    C = 1.0 - c
    R = np.array([
        [c + x * x * C,     x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C,     y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C    ],
    ], dtype=np.float32)
    return R


def rotmat_to_rot6(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float32)
    return np.concatenate([R[:, 0], R[:, 1]], axis=0).astype(np.float32)


def forward_fill_rows(a: np.ndarray) -> np.ndarray:
    if a is None or a.size == 0:
        return a
    out = a.copy()
    last = out[0]
    for i in range(out.shape[0]):
        if i > 0 and np.allclose(out[i], 0):
            out[i] = last
        else:
            last = out[i]
    return out


# --- Quaternion helpers for SLERP ---

def axis_angle_to_quat(aa: np.ndarray) -> np.ndarray:
    aa = np.asarray(aa, dtype=np.float32)
    angle = float(np.linalg.norm(aa))
    if angle < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    axis = aa / angle
    half = angle * 0.5
    s = np.sin(half)
    return np.array([np.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float32)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.array([
        [1 - 2 * (yy + zz), 2 * (xy - wz),       2 * (xz + wy)],
        [2 * (xy + wz),       1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy),       2 * (yz + wx),     1 - 2 * (xx + yy)],
    ], dtype=np.float32)
    return R


def quat_slerp(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
    q1 = q1.astype(np.float32)
    q2 = q2.astype(np.float32)
    dot = float(np.dot(q1, q2))
    if dot < 0.0:
        q2 = -q2
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if 1.0 - dot < 1e-6:
        return (1.0 - t) * q1 + t * q2
    theta = np.arccos(dot)
    s1 = np.sin((1.0 - t) * theta)
    s2 = np.sin(t * theta)
    s = np.sin(theta)
    return (s1 / s) * q1 + (s2 / s) * q2


# --- Resampling helpers: upsample by 2x to 30Hz from 15Hz ---

def upsample_linear(arr: np.ndarray) -> np.ndarray:
    """Given [T,D], return [2T-1,D] by inserting midpoints (0.5*(i,i+1))."""
    T, D = arr.shape
    if T <= 1:
        return arr.copy()
    out = np.zeros((2 * T - 1, D), dtype=np.float32)
    out[0::2] = arr
    mids = 0.5 * (arr[:-1] + arr[1:])
    out[1::2] = mids
    return out


def upsample_quat_halfstep(aa_arr: np.ndarray) -> np.ndarray:
    """Given [T,3] axis-angle per frame, return [2T-1,3x?] rotation matrices via SLERP at 0.5.
    Output is [2T-1,3,3] rotation matrices.
    """
    T = aa_arr.shape[0]
    if T <= 1:
        R0 = axis_angle_to_rotmat(aa_arr[0]) if T == 1 else np.eye(3, dtype=np.float32)
        return np.expand_dims(R0, axis=0)
    quats = np.stack([axis_angle_to_quat(aa) for aa in aa_arr], axis=0)
    out = np.zeros((2 * T - 1, 4), dtype=np.float32)
    out[0::2] = quats
    for i in range(T - 1):
        q_mid = quat_slerp(quats[i], quats[i + 1], 0.5)
        out[2 * i + 1] = q_mid
    R_list = [quat_to_rotmat(out[i]) for i in range(out.shape[0])]
    return np.stack(R_list, axis=0)


def upsample_extrinsic_forward_fill(flat_extr: np.ndarray) -> np.ndarray:
    """Given [T,16] extrinsics (world->cam) per frame, return [2T-1,16] by repeating previous for mid frames."""
    T = flat_extr.shape[0]
    if T <= 1:
        return flat_extr.copy()
    out = np.zeros((2 * T - 1, 16), dtype=np.float32)
    out[0::2] = flat_extr
    out[1::2] = flat_extr[:-1]
    return out


def load_hoi4d_images_15hz(
    data_root: str,
    rel_key: str,
    img_size: int = 384,
    backend: str = "auto"
) -> np.ndarray:
    """Decode HOI4D RGB video at 15Hz and resize to [T, img_size, img_size, 3] uint8.
    Source: HOI4D_release/<rel_key>/align_rgb/image.mp4
    """
    vid_path = os.path.join(data_root, 'HOI4D_release', rel_key, 'align_rgb', 'image.mp4')
    if not os.path.isfile(vid_path):
        return np.zeros((0, img_size, img_size, 3), dtype=np.uint8)
    # Decide backend
    use_decord = (backend in ("auto", "decord")) and _HAS_DECORD

    # Decode to an array of NHWC RGB frames
    frames_nhwc: Optional[np.ndarray] = None
    if use_decord:
        try:
            # Decode with decord (CPU context is typically robust)
            vr = decord.VideoReader(vid_path)
            Tv = len(vr)
            if Tv == 0:
                return np.zeros((0, img_size, img_size, 3), dtype=np.uint8)
            batch = vr.get_batch(list(range(Tv)))  # NHWC RGB on CPU
            frames_nhwc = batch.asnumpy()
        except Exception:
            frames_nhwc = None

    if frames_nhwc is None:
        # Fallback to OpenCV
        cap = cv2.VideoCapture(vid_path)
        print(cap.get(cv2.CAP_PROP_FPS))
        frames_list: List[np.ndarray] = []
        if not cap.isOpened():
            return np.zeros((0, img_size, img_size, 3), dtype=np.uint8)
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame is None:
                    continue
                if frame.ndim == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
                elif frame.shape[2] == 3:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                else:
                    frame = np.repeat(frame[:, :, :1], 3, axis=2)
                frames_list.append(frame)
        finally:
            cap.release()
        if len(frames_list) == 0:
            return np.zeros((0, img_size, img_size, 3), dtype=np.uint8)
        frames_nhwc = np.stack(frames_list, axis=0)

    print(frames_nhwc.shape)
    Tv = frames_nhwc.shape[0]
    return np.stack([cv2.resize(f, (img_size, img_size), interpolation=cv2.INTER_AREA) for f in frames_nhwc], axis=0)


# --- Instruction mapping ---

def load_task_map(task_csv_path: str) -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    try:
        with open(task_csv_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                # Try forms: id,name or name,id or includes 'T' prefix
                nums = [int(tok.replace('T', '').strip()) for tok in row if tok.strip().lstrip('T').isdigit()]
                names = [tok.strip() for tok in row if not tok.strip().lstrip('T').isdigit() and tok.strip()]
                if nums and names:
                    tid = nums[0]
                    name = names[0]
                    if tid not in mapping:
                        mapping[tid] = name
    except Exception:
        pass
    return mapping


def load_category_map(label_csv_path: str) -> Dict[int, str]:
    mapping: Dict[int, str] = {}
    try:
        with open(label_csv_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if not row:
                    continue
                # Heuristic: first int => id, next non-empty string => name
                id_candidates = [int(tok.strip()) for tok in row if tok.strip().isdigit()]
                if not id_candidates:
                    continue
                cid = id_candidates[0]
                # choose first non-numeric token
                name_tokens = [tok.strip() for tok in row if not tok.strip().isdigit() and tok.strip()]
                if name_tokens:
                    mapping[cid] = name_tokens[0]
    except Exception:
        pass
    # Fallback from README mapping if empty
    if not mapping:
        fallback = [
            '', 'ToyCar', 'Mug', 'Laptop', 'StorageFurniture', 'Bottle',
            'Safe', 'Bowl', 'Bucket', 'Scissors', '', 'Pliers', 'Kettle',
            'Knife', 'TrashCan', '', '', 'Lamp', 'Stapler', '', 'Chair'
        ]
        for idx, name in enumerate(fallback):
            if name:
                mapping[idx] = name
    return mapping

# --- Action (event) based instruction generation from annotations ---
def load_action_segments(data_root: str, rel_key: str) -> Optional[List[Dict[str, object]]]:
    """Load action segments from HOI4D_annotations/<rel_key>/action/color.json.
    Expected fields per item: event, starttime/startTime, endtime/endTime (seconds or frame indices).
    """
    tail = os.path.join('action', 'color.json')
    action_path = _resolve_hoi4d_path_with_wildcard(os.path.join(data_root, 'HOI4D_annotations'), rel_key, tail)
    try:
        if not action_path:
            return None
        with open(action_path, 'r', encoding='utf-8') as f:
            obj = json.load(f)
        # color.json may be a list or a dict containing a list under a key
        if isinstance(obj, list):
            items = obj
        elif isinstance(obj, dict):
            # try common keys
            for k in ['events', 'actions', 'segments', 'data']:
                if k in obj and isinstance(obj[k], list):
                    items = obj[k]
                    break
            else:
                # treat dict itself as one item
                items = [obj]
        else:
            return None
        segs: List[Dict[str, object]] = []
        for it in items:
            if not isinstance(it, dict):
                continue
            ev = it.get('event', None)
            st = it.get('starttime', it.get('startTime', None))
            en = it.get('endtime', it.get('endTime', None))
            if ev is None or st is None or en is None:
                continue
            try:
                stf = float(st)
                enf = float(en)
            except Exception:
                continue
            segs.append({'event': str(ev), 'start': stf, 'end': enf})
        return segs if segs else None
    except Exception:
        return None


def build_instructions_for_episode(data_root: str, rel_key: str, T_frames: int, cat_map: Dict[int, str], task_map: Dict[int, str]) -> Optional[np.ndarray]:
    """Language instructions are not implemented for segmented dataset.
    """
    raise NotImplementedError("Language instructions are not implemented for segmented dataset")


def parse_ids_from_rel_key(rel_key: str) -> Tuple[Optional[int], Optional[int]]:
    """Extract (C,T) integer ids from rel_key like ZY.../H1/C7/N.../S.../s.../T4"""
    C_id = None
    T_id = None
    parts = rel_key.replace('\\', '/').split('/')
    for p in parts:
        if p.startswith('C') and p[1:].isdigit():
            C_id = int(p[1:])
        if p.startswith('T') and p[1:].isdigit():
            T_id = int(p[1:])
    return C_id, T_id


def make_instruction_hoi4d(rel_key: str, task_map: Dict[int, str], cat_map: Dict[int, str]) -> str:
    C_id, T_id = parse_ids_from_rel_key(rel_key)
    obj = cat_map.get(C_id, f"object_{C_id}") if C_id is not None else "object"
    task = task_map.get(T_id, f"task_{T_id}") if T_id is not None else "operate"
    sent = f"{task} the {obj}."
    return sent[:INSTRUCTION_MAX_CHARS]


def load_filtered_instructions(data_root: str, rel_key: str) -> List[str]:
    """Load filtered instructions from filtered_instructions.json.
    
    Expected path: {data_root}/HOI4D_instructions/{rel_key}/filtered_instructions.json
    Returns list of instruction strings (up to 5).
    """
    instructions_path = os.path.join(data_root, 'HOI4D_instructions', rel_key, 'filtered_instructions.json')
    
    try:
        if os.path.exists(instructions_path):
            with open(instructions_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
                # Extract instructions from the JSON structure
                instructions = []
                if isinstance(data, list):
                    # If it's a list of instruction objects
                    for item in data:
                        if isinstance(item, dict) and 'instruction' in item:
                            instructions.append(item['instruction'])
                        elif isinstance(item, str):
                            instructions.append(item)
                elif isinstance(data, dict):
                    # If it's a dict with instructions under a key
                    if 'instructions' in data and isinstance(data['instructions'], list):
                        for item in data['instructions']:
                            if isinstance(item, dict) and 'instruction' in item:
                                instructions.append(item['instruction'])
                            elif isinstance(item, str):
                                instructions.append(item)
                    elif 'filtered_instructions' in data and isinstance(data['filtered_instructions'], list):
                        for item in data['filtered_instructions']:
                            if isinstance(item, dict) and 'instruction' in item:
                                instructions.append(item['instruction'])
                            elif isinstance(item, str):
                                instructions.append(item)
                
                # Take only the first 5 instructions
                instructions = instructions[:5]
                
                if instructions:
                    print(f"    Loaded {len(instructions)} instructions from {instructions_path}")
                    return instructions
                else:
                    print(f"    Warning: No valid instructions found in {instructions_path}")
                    return []
        else:
            print(f"    Warning: Instructions file not found: {instructions_path}")
            return []
    except Exception as e:
        print(f"    Warning: Failed to load instructions from {instructions_path}: {e}")
        return []


def load_segment_info(data_root: str, rel_key: str, segment_id: int) -> Optional[Dict[str, int]]:
    """Load segment info from segment_info.json file.
    
    Expected path: {data_root}/HOI4D_annotations/{rel_key}/segment_{id:02d}/segment_info.json
    Returns dict with 'start_frame' and 'end_frame' keys, or None if not found.
    """
    segment_info_path = os.path.join(data_root, 'HOI4D_annotations', rel_key, 'segment_info.json')
    print(f"Loading segment info from {segment_info_path}")
    try:
        if os.path.exists(segment_info_path):
            with open(segment_info_path, 'r', encoding='utf-8') as f:
                info = json.load(f)
                start_frame = info.get('start_frame', 0)
                end_frame = info.get('end_frame', 0)
                return {'start_frame': start_frame, 'end_frame': end_frame}
    except Exception as e:
        print(f"  Warning: Failed to load segment_info.json: {e}")
    
    return None


def collect_segmented_episode_dirs(side_root: str) -> Dict[str, str]:
    """Collect all segmented episode directories that contain *_mano.npy.
    
    Expected structure: {rel_key}/segment_{id:02d}/ with *_mano.npy files.
    Returns {episode_key: abs_path_to_episode_dir}.
    """
    mapping: Dict[str, str] = {}
    for cur_root, dirs, files in os.walk(side_root):
        npy_files = [f for f in files if f.endswith('_mano.npy')]
        if len(npy_files) > 0:
            # Check if this is a segment directory (contains segment_XX)
            if 'segment_' in cur_root:
                # Use the full relative path as episode key
                rel = os.path.relpath(cur_root, side_root)
                mapping[rel] = cur_root
    return mapping


def parse_frame_id_from_fname(fname: str) -> int:
    base = os.path.splitext(fname)[0]
    # Expect formats like: 123_mano
    parts = base.split('_')
    try:
        return int(parts[0])
    except Exception:
        return -1


def load_episode_from_mano_npys(ep_dir: str, use_full_pose: bool = False) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load per-frame *_mano.npy dicts for one side.

    Returns (frame_ids, pose_coeff[T,15/45], aa3[T,3], trans[T,3], shape10[T,10]) sorted by frame id.
    Missing or malformed frames are skipped.
    """
    files = [f for f in os.listdir(ep_dir) if f.endswith('_mano.npy')]
    pose_dim = 45 if use_full_pose else 15
    if not files:
        return [], np.zeros((0, pose_dim), dtype=np.float32), np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32), np.zeros((0, 10), dtype=np.float32)

    # Sort by parsed frame id
    files.sort(key=parse_frame_id_from_fname)

    frame_ids: List[int] = []
    pose_list: List[np.ndarray] = []
    aa3_list: List[np.ndarray] = []
    t3_list: List[np.ndarray] = []
    shape_list: List[np.ndarray] = []

    for f in files:
        fid = parse_frame_id_from_fname(f)
        if fid < 0:
            continue
        path = os.path.join(ep_dir, f)
        try:
            data = np.load(path, allow_pickle=True).item()
        except Exception as e:
            print(f"[WARN] failed to load {path}: {e}")
            continue
        if not all(k in data for k in ("pose_coeff", "global_rot", "trans")):
            print(f"[WARN] missing keys in {path}")
            continue
        pose = np.asarray(data["pose_coeff"], dtype=np.float32).reshape(-1)
        aa3 = np.asarray(data["global_rot"], dtype=np.float32).reshape(-1)
        t3 = np.asarray(data["trans"], dtype=np.float32).reshape(-1)
        
        # Load shape parameters if available, otherwise use zeros
        if "shape_coeff" in data:
            shape = np.asarray(data["shape_coeff"], dtype=np.float32).reshape(-1)
            if shape.shape[0] != 10:
                shape = np.zeros(10, dtype=np.float32)
        else:
            shape = np.zeros(10, dtype=np.float32)
        
        if pose.shape[0] != pose_dim or aa3.shape[0] != 3 or t3.shape[0] != 3:
            print(f"[WARN] wrong dims in {path}: pose_coeff={pose.shape}, aa3={aa3.shape}, t3={t3.shape}")
            continue
        frame_ids.append(fid)
        pose_list.append(pose)
        aa3_list.append(aa3)
        t3_list.append(t3)
        shape_list.append(shape)

    if len(frame_ids) == 0:
        return [], np.zeros((0, pose_dim), dtype=np.float32), np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.float32), np.zeros((0, 10), dtype=np.float32)

    # Already sorted by fid
    pose_coeff = np.stack(pose_list, axis=0)
    aa3 = np.stack(aa3_list, axis=0)
    t3 = np.stack(t3_list, axis=0)
    shape10 = np.stack(shape_list, axis=0)
    return frame_ids, pose_coeff, aa3, t3, shape10


def _resolve_hoi4d_path_with_wildcard(base_root: str, rel_key: str, tail: str) -> str:
    """Resolve file path even if some segments (H/C/N/S/s/T) differ from rel_key.
    Strategy:
      - Parse tokens H,C,N,S,s,T from rel_key
      - If T exists, search '**/T{T}/{tail}', else search '**/{tail}' (may be slower)
      - Filter candidates by requiring other tokens present as '/Xval/' substrings
    Returns absolute file path or empty string if not found.
    """
    # 1) Exact path first
    exact = os.path.join(base_root, rel_key, tail)
    if os.path.isfile(exact):
        return exact
    # 2) Parse tokens
    parts = rel_key.replace('\\', '/').split('/')
    tok: Dict[str, Optional[str]] = {k: None for k in ['H', 'C', 'N', 'S', 's', 'T']}
    for p in parts:
        for k in list(tok.keys()):
            if p.startswith(k) and len(p) > 1 and p[1:].isdigit():
                tok[k] = p[1:]
    # 3) Build glob pattern (prefer T)
    if tok['T']:
        pattern = os.path.join(base_root, '**', f"T{tok['T']}", tail)
    else:
        pattern = os.path.join(base_root, '**', tail)
    candidates = glob.glob(pattern, recursive=True)
    if not candidates:
        return ''
    # 4) Filter by other tokens
    def ok(path: str) -> bool:
        sp = path.replace('\\', '/')
        for k in ['H', 'C', 'N', 'S', 's']:
            v = tok[k]
            if v is None:
                continue
            if f"/{k}{v}/" not in sp:
                return False
        return True
    filtered = [p for p in candidates if ok(p)]
    hits = filtered if filtered else candidates
    hits.sort(key=lambda x: len(x))
    return hits[0] if hits else ''


def collect_annotation_t_ids(ann_root: str) -> set:
    """Collect all T ids present anywhere under HOI4D_annotations for fast intersection filtering."""
    t_ids: set = set()
    for cur_root, dirs, files in os.walk(ann_root):
        base = os.path.basename(cur_root)
        if len(base) > 1 and base[0] == 'T' and base[1:].isdigit():
            try:
                t_ids.add(int(base[1:]))
            except Exception:
                continue
    return t_ids


def collect_annotation_rel_keys(ann_root: str) -> set:
    """Collect all rel_keys (path relative to ann_root) that end at a T* directory."""
    rel_keys: set = set()
    for cur_root, dirs, files in os.walk(ann_root):
        base = os.path.basename(cur_root)
        if len(base) > 1 and base[0] == 'T' and base[1:].isdigit():
            rel = os.path.relpath(cur_root, ann_root).replace('\\', '/')
            rel_keys.add(rel)
    return rel_keys


def collect_annotation_episode_dirs(ann_root: str) -> Dict[str, str]:
    """Collect all leaf T* directories under HOI4D_annotations and map to relative keys.

    Returns {rel_key: abs_path_to_T_dir}.
    """
    mapping: Dict[str, str] = {}
    for cur_root, dirs, files in os.walk(ann_root):
        base = os.path.basename(cur_root)
        if len(base) > 1 and base[0] == 'T' and base[1:].isdigit():
            rel = os.path.relpath(cur_root, ann_root).replace('\\', '/')
            mapping[rel] = cur_root
    return mapping


def episode_has_annotations(data_root: str, rel_key: str) -> bool:
    """Return True if this episode (identified by rel_key) exists under HOI4D_annotations.

    We check for presence of at least one expected file (action/color.json or 3Dseg/output.log)
    using the wildcard resolver to accommodate slight path differences.
    """
    tails = [
        os.path.join('action', 'color.json'),
        os.path.join('3Dseg', 'output.log'),
    ]
    for tail in tails:
        path = _resolve_hoi4d_path_with_wildcard(os.path.join(data_root, 'HOI4D_annotations'), rel_key, tail)
        if path:
            return True
    return False

def parse_open3d_output_log(output_log_path: str) -> Optional[np.ndarray]:
    """Parse Open3D camera trajectory output.log into [Tc,4,4] float32 if possible.
    Supports two formats:
      1) JSON-like dict with 'parameters' -> list of { 'extrinsic': [[4x4], ...] }
      2) Text format repeating blocks: a header line with three integers, then 4 lines of 4 floats (last row often 0 0 0 1)
    Returns None on failure.
    """
    try:
        with open(output_log_path, 'r', encoding='utf-8') as f:
            txt = f.read()
        # text-based format
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        edges: List[Tuple[int, int, np.ndarray]] = []
        i = 0
        n = len(lines)
        extrinsics: List[np.ndarray] = []
        while i < n:
            # Expect a header line: three integers
            hdr = lines[i].split()
            is_hdr = False
            if len(hdr) >= 3:
                try:
                    a = int(hdr[0]); b = int(hdr[1]); c = int(hdr[2])
                    is_hdr = True
                except Exception:
                    is_hdr = False
            if not is_hdr:
                i += 1
                continue
            # Ensure 4 following lines for a 4x4 matrix
            if i + 4 >= n:
                break
            rows: List[List[float]] = []
            ok = True
            for j in range(1, 5):
                try:
                    vals = [float(x) for x in lines[i + j].split()]
                    if len(vals) != 4:
                        ok = False
                        break
                    rows.append(vals)
                except Exception:
                    ok = False
                    break
            if ok:
                M = np.array(rows, dtype=np.float32)
                if M.shape == (4, 4):
                    edges.append((c, M))
                i += 5
            else:
                # If parsing failed, advance by one line to resynchronize
                i += 1
        if len(edges) > 0:
            max_idx = max(c for c, _ in edges)  # Max frame number
            # print(max_idx)
            # print(f"Debug: Found {len(extrinsics)} pose entries in output.log")
            # The matrices in Open3D output.log are already absolute camera-to-world poses
            # Sort by frame index to get poses in order
            edges.sort(key=lambda e: e[0])  # Sort by frame index (c)
            max_idx = max(c for c, _ in edges)  # Max frame number
            # print(f"Debug: Frame range 1 to {max_idx}")
            poses: List[np.ndarray] = [np.eye(4, dtype=np.float32) for _ in range(max_idx)]
            have: List[bool] = [False] * max_idx
            
            # Directly use the absolute poses from Open3D
            # Note: frame numbers in Open3D start from 1, but array indices start from 0
            for c, M in edges:
                if 1 <= c <= max_idx:
                    poses[c-1] = M.astype(np.float32)  # Use c-1 as index since frames start from 1
                    have[c-1] = True
            
            # print(f"Debug: Successfully loaded {sum(have)} poses out of {max_idx}")
            # Forward fill any missing poses
            for k in range(1, max_idx):
                if not have[k]:
                    poses[k] = poses[k - 1]
                    have[k] = True
            # Convert camera-to-world poses to world-to-camera extrinsics
            
            for k in range(max_idx):
                try:
                    E = np.linalg.inv(poses[k].astype(np.float64)).astype(np.float32)
                except Exception:
                    E = np.linalg.pinv(poses[k].astype(np.float64)).astype(np.float32)
                extrinsics.append(E)
            return np.stack(extrinsics, axis=0)
        return None
    except Exception:
        return None


def load_hoi4d_episode_extrinsics(data_root: str, rel_key: str, T: int) -> np.ndarray:
    """Best-effort load camera extrinsics for HOI4D episode identified by rel_key.
    Tries HOI4D_annotations/<rel_key>/3Dseg/output.log first, then HOI4D_release/<rel_key>/3Dseg/output.log.
    If found and parsed, align length to T, else return zeros. Output shape [T,16].
    """
    tail = os.path.join('3Dseg', 'output.log')
    # Prefer annotations
    output_log = _resolve_hoi4d_path_with_wildcard(os.path.join(data_root, 'HOI4D_annotations'), rel_key, tail)
    # print(f"Debug: rel_key={rel_key}, output_log={output_log}")
    if not output_log:
        # print(f"Debug: No output.log found for {rel_key}, returning zeros")
        return np.zeros((T, 16), dtype=np.float32)
    mats = parse_open3d_output_log(output_log)
    if mats is None or mats.ndim != 3 or mats.shape[1:] != (4, 4):
        # print(f"Debug: Failed to parse output.log for {rel_key}, mats shape: {mats.shape if mats is not None else None}")
        return np.zeros((T, 16), dtype=np.float32)
    flat = mats.reshape(mats.shape[0], 16).astype(np.float32)
    # print(f"Debug: Loaded {flat.shape[0]} camera poses for {rel_key}")
    # print(f"Debug: First camera pose translation: {flat[0][12:15]}")
    if flat.shape[0] < T:
        pad = np.zeros((T - flat.shape[0], 16), dtype=np.float32)
        flat = np.concatenate([flat, pad], axis=0)
    elif flat.shape[0] > T:
        flat = flat[:T]
    flat = forward_fill_rows(flat)
    return flat

def load_hoi4d_episode_intrinsics(data_root: str, rel_key: str, T: int) -> np.ndarray:
    """Load camera intrinsics for HOI4D episode from camera_params directory.
    
    Expected path: {data_root}/camera_params/{rel_key}/intrin_384x384.npy
    Returns [T,4] array with (fx, fy, cx, cy) per frame, or default intrinsics if not found.
    """
    # Extract the main episode key (e.g., ZY20210800001 from ZY20210800001/H1/C7/N1/S1/s1/T4/segment_00)
    parts = rel_key.replace('\\', '/').split('/')
    main_episode = parts[0] if parts else ""
    
    if not main_episode:
        raise ValueError(f"Failed to extract main episode key from {rel_key}")
    
    # Construct path to intrinsics file
    intrinsics_path = os.path.join(data_root, 'camera_params', main_episode, 'intrin_384x384.npy')
    
    try:
        if os.path.exists(intrinsics_path):
            # Load intrinsics from file
            intrinsics = np.load(intrinsics_path)
            
            # Handle different formats
            if intrinsics.ndim == 1 and intrinsics.shape[0] == 4:
                # Single set of intrinsics: [fx, fy, cx, cy]
                fx, fy, cx, cy = intrinsics.astype(np.float32)
            elif intrinsics.ndim == 2 and intrinsics.shape[1] == 4:
                # Multiple sets: [N, 4]
                fx, fy, cx, cy = intrinsics[0].astype(np.float32)  # Use first set
            elif intrinsics.ndim == 2 and intrinsics.shape[1] == 3:
                # 3x3 matrix format: extract fx, fy, cx, cy
                fx, fy = intrinsics[0, 0], intrinsics[1, 1]
                cx, cy = intrinsics[0, 2], intrinsics[1, 2]
            else:
                # Unknown format, use default
                f = 384.0
                cx = cy = 192.0
                fx, fy = f, f
            
            # Create array with same intrinsics for all T frames
            intrinsics_per_frame = np.full((T, 4), [fx, fy, cx, cy], dtype=np.float32)
            print(f"    Loaded camera intrinsics: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")
            return intrinsics_per_frame
            
        else:
            print(f"    Warning: Camera intrinsics file not found at {intrinsics_path}")
            
    except Exception as e:
        print(f"    Warning: Failed to load camera intrinsics from {intrinsics_path}: {e}")
    
    # Fallback to default intrinsics for 384x384 images
    raise ValueError(f"Failed to load camera intrinsics from {intrinsics_path}")

# --- Episode filtering and segmentation functions ---

def check_episode_validity(
    l_t3_cam: np.ndarray, 
    r_t3_cam: np.ndarray,
    l_t3_world: np.ndarray,
    r_t3_world: np.ndarray, 
    cam_extr_flat: np.ndarray
) -> bool:
    """Check if episode meets validity criteria.
    
    Returns False if any of these conditions are met:
    - Camera coordinates (l_t3_cam, r_t3_cam) have abs values > 1
    - World coordinates (l_t3_world, r_t3_world) have abs values > 1  
    - Camera extrinsic translation range (max - min) > 0.8
    """
    # Check camera coordinates
    if np.any(np.abs(l_t3_cam) > 1.0) or np.any(np.abs(r_t3_cam) > 1.0):
        return False
    
    # Check world coordinates
    if np.any(np.abs(l_t3_world) > 1.0) or np.any(np.abs(r_t3_world) > 1.0):
        return False
        
    # Check camera extrinsic translation range
    if cam_extr_flat.shape[0] > 0:
        # Extract translation components (last 3 elements of each 16-element row)
        translations = cam_extr_flat[:, 12:15]  # [T, 3]
        if translations.shape[0] > 0:
            trans_min = np.min(translations, axis=0)  # [3]
            trans_max = np.max(translations, axis=0)  # [3] 
            trans_range = trans_max - trans_min  # [3]
            if np.any(trans_range > 0.8):
                return False
    
    return True

def load_hoi4d_split_file(split_file_path: str) -> dict:
    """加载 HOI4D 数据集分割文件
    
    Args:
        split_file_path: 分割文件路径 (JSON格式)

    Returns:
        split_dict: 包含 'train' 和 'test_unseen_object' 和 'test_unseen_room_layout' 和 'test_seen' 和 'test_unseen' 键的字典，值为 episode 路径列表
    """
    if not os.path.isfile(split_file_path):
        raise FileNotFoundError(f"Split file not found: {split_file_path}")
    
    with open(split_file_path, 'r', encoding='utf-8') as f:
        split_dict = json.load(f)
    
    if 'train' not in split_dict or 'test_unseen_object' not in split_dict or 'test_unseen_room_layout' not in split_dict or 'test_seen' not in split_dict or 'test_unseen' not in split_dict:
        raise ValueError("Split file must contain 'train' and 'test_unseen_object' and 'test_unseen_room_layout' and 'test_seen' and 'test_unseen' keys")
    
    print(f"Loaded HOI4D split file: {len(split_dict['train'])} train episodes, {len(split_dict['test_unseen_object'])} test unseen object episodes, {len(split_dict['test_unseen_room_layout'])} test unseen room layout episodes, {len(split_dict['test_seen'])} test seen episodes, {len(split_dict['test_unseen'])} test unseen episodes")
    return split_dict

def build_hoi4d_zarr(data_root: str, output_zarr: str, mano_root: str, image_backend: str = "auto", dirty_episodes_file: Optional[str] = None, use_full_pose: bool = False, split_file: str = None, split_type: str = None):
    """Build HOI4D Zarr from pre-converted *_mano.npy (15D/45D PCA + aa3 + t3).

    Expected directory structure: {rel_key}/segment_{id:02d}/ with *_mano.npy files.
    Instructions are loaded from HOI4D_instructions/{rel_key}/filtered_instructions.json.
    Camera intrinsics are loaded from camera_params/{main_episode}/intrin_384x384.npy.
    Only episodes with valid filtered_instructions.json files are included.
    
    If dirty_episodes_file is specified, episodes marked as dirty in the JSON file are skipped.
    If split_file is specified, only episodes in the specified split_type are included.

    Args:
        data_root: HOI4D 数据集根目录
        output_zarr: 输出 Zarr 文件路径
        mano_root: MANO 数据根目录（未使用）
        image_backend: 图像后端
        dirty_episodes_file: 脏数据 episode 文件路径（可选）
        use_full_pose: 是否使用 45D PCA（否则使用 15D PCA）
        split_file: 分割文件路径（可选）
        split_type: 分割类型 ('train' 或 'test_unseen_object' 或 'test_unseen_room_layout' 或 'test_seen' 或 'test_unseen'，当提供 split_file 时必须指定）

    - data/state/hand: [S,30/90] - 30 for 15D PCA, 90 for 45D PCA
    - data/state/wrist: [S,18]
    - data/state/shape: [S,20]
    - data/action/hand: [S,30/90]
    - data/action/wrist: [S,18]
    - data/action/shape: [S,20]
    - data/instruction: [S,5] (5 instructions per frame, repeated from episode)
    - data/instruction_num: [S] (actual number of instructions per frame, max 5)
    - data/extrinsic: [S,16] (camera extrinsic matrices, world->camera)
    - data/intrinsic: [S,4] (camera intrinsic parameters, fx, fy, cx, cy)
    - data/image: [S,384,384,3] (RGB frames)
    - data/presence: [S] hand presence codes (0=none, 1=left, 2=right, 3=both) per frame
    - meta/episode_ends: [E] 1-based cumulative ends
    - meta/episode_names: [E] episode names for easy identification
    """
    
    # 加载分割文件（如果提供）
    split_episodes = None
    if split_file:
        if not split_type:
            raise ValueError("split_type must be specified when split_file is provided")
        if split_type not in ['train', 'test_unseen_object', 'test_unseen_room_layout', 'test_seen', 'test_unseen']:
            raise ValueError("split_type must be either 'train' or 'test_unseen_object' or 'test_unseen_room_layout' or 'test_seen' or 'test_unseen'")
        
        split_dict = load_hoi4d_split_file(split_file)
        split_episodes = set(split_dict[split_type])
        print(f"Using {split_type} split with {len(split_episodes)} episodes")

    # Load dirty episodes if specified
    dirty_episodes_set = set()
    if dirty_episodes_file and os.path.exists(dirty_episodes_file):
        try:
            with open(dirty_episodes_file, 'r', encoding='utf-8') as f:
                dirty_data = json.load(f)
                # Extract episode identifiers from dirty episodes
                for episode in dirty_data.get('episode_results', []):
                    # For HOI4D, check if the episode is marked as dirty
                    if episode.get('is_dirty', False):
                        # HOI4D uses episode_idx to identify episodes
                        # We'll collect the indices and skip them during processing
                        episode_idx = episode.get('episode_idx', 0)
                        dirty_episodes_set.add(episode_idx)
                
                print(f"Loaded {len(dirty_episodes_set)} dirty episode indices from {dirty_episodes_file}")
                print(f"Dirty episode indices: {sorted(list(dirty_episodes_set))[:10]}...")  # Show first 10
                
        except Exception as e:
            print(f"Warning: Failed to load dirty episodes file {dirty_episodes_file}: {e}")
            print("Continuing without episode filtering...")
    elif dirty_episodes_file:
        print(f"Warning: Dirty episodes file not found: {dirty_episodes_file}")
        print("Continuing without episode filtering...")
    
    right_root = os.path.join(data_root, 'mano_hand_pose', 'right_hand')
    left_root = os.path.join(data_root, 'mano_hand_pose', 'left_hand')

    if not os.path.isdir(right_root) and not os.path.isdir(left_root):
        raise FileNotFoundError(f"Neither right nor left hand roots found under {os.path.join(data_root, 'mano_hand_pose')}")

    # Zarr root
    os.makedirs(os.path.dirname(output_zarr), exist_ok=True)
    store = zarr.DirectoryStore(output_zarr)
    root = zarr.group(store=store, overwrite=True)

    data_grp = root.create_group('data')
    meta_grp = root.create_group('meta')

    state_grp = data_grp.create_group('state')
    action_grp = data_grp.create_group('action')

    # Hand dimension: 90 for 45D PCA (45+45), 30 for 15D PCA (15+15)
    hand_dim = 90 if use_full_pose else 30
    state_hand_ds = state_grp.create_dataset('hand', shape=(0, hand_dim), chunks=(65536, hand_dim), dtype=np.float32, overwrite=True, maxshape=(None, hand_dim))
    state_wrist_ds = state_grp.create_dataset('wrist', shape=(0, 18), chunks=(65536, 18), dtype=np.float32, overwrite=True, maxshape=(None, 18))
    action_hand_ds = action_grp.create_dataset('hand', shape=(0, hand_dim), chunks=(65536, hand_dim), dtype=np.float32, overwrite=True, maxshape=(None, hand_dim))
    action_wrist_ds = action_grp.create_dataset('wrist', shape=(0, 18), chunks=(65536, 18), dtype=np.float32, overwrite=True, maxshape=(None, 18))
    
    # Add shape parameters for hands (10D MANO beta parameters)
    state_shape_ds = state_grp.create_dataset('shape', shape=(0, 20), chunks=(65536, 20), dtype=np.float32, overwrite=True, maxshape=(None, 20))
    action_shape_ds = action_grp.create_dataset('shape', shape=(0, 20), chunks=(65536, 20), dtype=np.float32, overwrite=True, maxshape=(None, 20))
    
    instruction_ds = data_grp.create_dataset('instruction', shape=(0, 5), chunks=(65536, 5), dtype=f"U{INSTRUCTION_MAX_CHARS}", overwrite=True, maxshape=(None, 5))
    instruction_num_ds = data_grp.create_dataset('instruction_num', shape=(0,), chunks=(65536,), dtype=np.int8, overwrite=True, maxshape=(None,))
    camera_extrinsic_ds = data_grp.create_dataset('extrinsic', shape=(0, 16), chunks=(65536, 16), dtype=np.float32, overwrite=True, maxshape=(None, 16))
    camera_intrinsic_ds = data_grp.create_dataset('intrinsic', shape=(0, 4), chunks=(65536, 4), dtype=np.float32, overwrite=True, maxshape=(None, 4))
    image_ds = data_grp.create_dataset('image', shape=(0, 384, 384, 3), chunks=(64, 384, 384, 3), dtype=np.uint8, overwrite=True, maxshape=(None, 384, 384, 3))
    presence_ds = data_grp.create_dataset('presence', shape=(0,), chunks=(65536,), dtype=np.int8, overwrite=True, maxshape=(None,))

    # Collect episode directories and pair by relative key (relative to side root)
    right_eps = collect_segmented_episode_dirs(right_root) if os.path.isdir(right_root) else {}
    left_eps = collect_segmented_episode_dirs(left_root) if os.path.isdir(left_root) else {}
    # (left | right) & episode, all paths guaranteed to exist because they are discovered via os.walk
    left_right_keys = set(right_eps.keys()) | set(left_eps.keys())
    keys = sorted(left_right_keys)
    print(f"Collected segmented episodes: left={len(left_eps)}, right={len(right_eps)}, total={len(keys)}")

    episode_ends: List[int] = []
    episode_names: List[str] = []  # Add episode names for easier identification
    total_frames = 0
    total_episodes = 0
    episode_counter = 0  # Counter for tracking episode position

    print(f"Processing {len(keys)} episodes")

    # Load instruction maps once
    task_map = load_task_map(TASK_DEF_CSV)
    cat_map = load_category_map(LABEL_CSV)

    for rel_key in keys:
        # Skip if this episode is in the dirty_episodes_set
        if dirty_episodes_file and episode_counter in dirty_episodes_set:
            print(f"  Skipping dirty episode {episode_counter}: {rel_key}")
            episode_counter += 1
            continue
        
        # 应用分割过滤（如果指定）
        if split_episodes is not None:
            # 从 rel_key 中提取主要的 episode 路径（去掉 segment_XX 部分）
            main_episode_key = rel_key
            if '/segment_' in rel_key:
                # 如果是分段的 episode，提取主要部分
                main_episode_key = rel_key.split('/segment_')[0]
            
            if main_episode_key not in split_episodes:
                print(f"  Skipping episode {rel_key} (not in {split_type} split)")
                episode_counter += 1
                continue
            
        print(f"Processing episode: {rel_key}")
        right_dir = right_eps.get(rel_key)
        left_dir = left_eps.get(rel_key)

        # Load per-side frames from *_mano.npy
        pose_dim = 45 if use_full_pose else 15
        r_ids, r_pose_all, r_aa3_all, r_t3_all, r_shape_all = ([], np.zeros((0,pose_dim), np.float32), np.zeros((0,3), np.float32), np.zeros((0,3), np.float32), np.zeros((0, 10), np.float32))
        l_ids, l_pose_all, l_aa3_all, l_t3_all, l_shape_all = ([], np.zeros((0,pose_dim), np.float32), np.zeros((0,3), np.float32), np.zeros((0,3), np.float32), np.zeros((0, 10), np.float32))
        if right_dir:
            r_ids, r_pose_all, r_aa3_all, r_t3_all, r_shape_all = load_episode_from_mano_npys(right_dir, use_full_pose)
        if left_dir:
            l_ids, l_pose_all, l_aa3_all, l_t3_all, l_shape_all = load_episode_from_mano_npys(left_dir, use_full_pose)

        # Extract segment_id from rel_key to determine padding direction
        segment_id = 0
        if 'segment_' in rel_key:
            try:
                segment_part = rel_key.split('segment_')[-1]
                segment_id = int(segment_part)
            except:
                segment_id = 0
        
        # Load segment info if available
        segment_info = load_segment_info(data_root, rel_key, segment_id)
        if segment_info:
            start_frame = segment_info['start_frame']
            end_frame = segment_info['end_frame']
            expected_frame_count = end_frame - start_frame + 1
            print(f"  Segment info: frames {start_frame}-{end_frame}, expected count: {expected_frame_count}")
            
            # Create frame_ids based on segment_info range
            frame_ids = list(range(start_frame, end_frame + 1))
            T = len(frame_ids)
            print(f"  Created frame_ids: {frame_ids[:10]}... (total: {T})")
            
            # Pad MANO data arrays to match frame_ids
            if len(r_ids) > 0:
                # Create padded arrays for right hand
                r_pose_padded = np.zeros((T, pose_dim), dtype=np.float32)
                r_aa3_padded = np.zeros((T, 3), dtype=np.float32)
                r_t3_padded = np.zeros((T, 3), dtype=np.float32)
                r_shape_padded = np.zeros((T, 10), dtype=np.float32)
                
                # Track padding statistics
                padded_frames = 0
                total_frames = len(frame_ids)
                
                # Fill available frames and pad missing frames with nearest available data
                for i, fid in enumerate(frame_ids):
                    if fid in r_ids:
                        j = r_ids.index(fid)
                        r_pose_padded[i] = r_pose_all[j]
                        r_aa3_padded[i] = r_aa3_all[j]
                        r_t3_padded[i] = r_t3_all[j]
                        r_shape_padded[i] = r_shape_all[j]
                    else:
                        # Find nearest available frame
                        nearest_fid = min(r_ids, key=lambda x: abs(x - fid))
                        j = r_ids.index(nearest_fid)
                        r_pose_padded[i] = r_pose_all[j]
                        r_aa3_padded[i] = r_aa3_all[j]
                        r_t3_padded[i] = r_t3_all[j]
                        r_shape_padded[i] = r_shape_all[j]
                        padded_frames += 1
                
                print(f"    Right hand: {padded_frames}/{total_frames} frames padded with nearest available data")
                
                # Update arrays
                r_pose_all = r_pose_padded
                r_aa3_all = r_aa3_padded
                r_t3_all = r_t3_padded
                r_shape_all = r_shape_padded
                r_ids = frame_ids
            
            if len(l_ids) > 0:
                # Create padded arrays for left hand
                l_pose_padded = np.zeros((T, pose_dim), dtype=np.float32)
                l_aa3_padded = np.zeros((T, 3), dtype=np.float32)
                l_t3_padded = np.zeros((T, 3), dtype=np.float32)
                l_shape_padded = np.zeros((T, 10), dtype=np.float32)
                
                # Track padding statistics
                padded_frames = 0
                total_frames = len(frame_ids)
                
                # Fill available frames and pad missing frames with nearest available data
                for i, fid in enumerate(frame_ids):
                    if fid in l_ids:
                        j = l_ids.index(fid)
                        l_pose_padded[i] = l_pose_all[j]
                        l_aa3_padded[i] = l_aa3_all[j]
                        l_t3_padded[i] = l_t3_all[j]
                        l_shape_padded[i] = l_shape_all[j]
                    else:
                        # Find nearest available frame
                        nearest_fid = min(l_ids, key=lambda x: abs(x - fid))
                        j = l_ids.index(nearest_fid)
                        l_pose_padded[i] = l_pose_all[j]
                        l_aa3_padded[i] = l_aa3_all[j]
                        l_t3_padded[i] = l_t3_all[j]
                        l_shape_padded[i] = l_shape_all[j]
                        padded_frames += 1
                
                print(f"    Left hand: {padded_frames}/{total_frames} frames padded with nearest available data")
                
                # Update arrays
                l_pose_all = l_pose_padded
                l_aa3_all = l_aa3_padded
                l_t3_all = l_t3_padded
                l_shape_all = l_shape_padded
                l_ids = frame_ids
            
            print(f"  Padded MANO data to match segment frame range")
        else:
            # Fallback to original logic if segment_info is not found
            print(f"  No segment_info found, using original frame_ids")
        frame_ids = sorted(set(r_ids) | set(l_ids))
        T = len(frame_ids)
        
        if T == 0:
            print(f"  Skip empty episode: {rel_key}")
            continue
        
        # Load camera extrinsics from HOI4D_release if available (world->camera per frame at 15Hz)
        cam_extr_flat_15 = load_hoi4d_episode_extrinsics(data_root, rel_key, T)  # [T,16]
        
        # Load images at 15Hz (no padding needed for images)
        imgs_15 = load_hoi4d_images_15hz(data_root, rel_key, img_size=384, backend=image_backend)  # [Timg,384,384,3]
        
        # Simple image length check - truncate if longer than T
        if imgs_15.shape[0] > T:
            imgs_15 = imgs_15[:T]
            print(f"  Truncated images to {T} frames")
        elif imgs_15.shape[0] < T:
            print(f"  Warning: Images ({imgs_15.shape[0]}) shorter than MANO data ({T})")
        
        presence_code = (1 if len(l_ids) > 0 else 0) + (2 if len(r_ids) > 0 else 0)

        # Allocate aligned arrays (15Hz)
        l_pose = np.zeros((T, pose_dim), dtype=np.float32)
        r_pose = np.zeros((T, pose_dim), dtype=np.float32)
        l_t3_cam = np.zeros((T, 3), dtype=np.float32)
        r_t3_cam = np.zeros((T, 3), dtype=np.float32)
        l_R_cam = np.zeros((T, 3, 3), dtype=np.float32)
        r_R_cam = np.zeros((T, 3, 3), dtype=np.float32)
        l_shape10 = np.zeros((T, 10), dtype=np.float32)
        r_shape10 = np.zeros((T, 10), dtype=np.float32)

        r_idx = {fid: i for i, fid in enumerate(r_ids)}
        l_idx = {fid: i for i, fid in enumerate(l_ids)}

        # Fill aligned arrays per frame
        for ti, fid in enumerate(frame_ids):
            if fid in r_idx:
                j = r_idx[fid]
                r_pose[ti] = r_pose_all[j]
                r_t3_cam[ti] = r_t3_all[j]
                r_R_cam[ti] = axis_angle_to_rotmat(r_aa3_all[j])
                r_shape10[ti] = r_shape_all[j]
            elif len(r_ids) > 0:
                # For padded frames, use the first available frame data
                j = 0  # First frame index
                r_pose[ti] = r_pose_all[j]
                r_t3_cam[ti] = r_t3_all[j]
                r_R_cam[ti] = axis_angle_to_rotmat(r_aa3_all[j])
                r_shape10[ti] = r_shape_all[j]
            
            if fid in l_idx:
                j = l_idx[fid]
                l_pose[ti] = l_pose_all[j]
                l_t3_cam[ti] = l_t3_all[j]
                l_R_cam[ti] = axis_angle_to_rotmat(l_aa3_all[j])
                l_shape10[ti] = l_shape_all[j]
            elif len(l_ids) > 0:
                # For padded frames, use the first available frame data
                j = 0  # First frame index
                l_pose[ti] = l_pose_all[j]
                l_t3_cam[ti] = l_t3_all[j]
                l_R_cam[ti] = axis_angle_to_rotmat(l_aa3_all[j])
                l_shape10[ti] = l_shape_all[j]

        # Forward-fill to handle missing frames
        l_pose = forward_fill_rows(l_pose)
        r_pose = forward_fill_rows(r_pose)
        l_t3_cam = forward_fill_rows(l_t3_cam)
        r_t3_cam = forward_fill_rows(r_t3_cam)
        l_shape10 = forward_fill_rows(l_shape10)
        r_shape10 = forward_fill_rows(r_shape10)
        # For rotations, forward-fill by copying previous matrix on zero rows
        for i in range(1, T):
            if not l_R_cam[i].any():
                l_R_cam[i] = l_R_cam[i - 1]
            if not r_R_cam[i].any():
                r_R_cam[i] = r_R_cam[i - 1]

        # Upsample to 30Hz
        l_pose_30 = upsample_linear(l_pose)
        r_pose_30 = upsample_linear(r_pose)
        l_shape10_30 = upsample_linear(l_shape10)
        r_shape10_30 = upsample_linear(r_shape10)
        # For rotations, we need original axis-angles; reconstruct from matrices is non-trivial; use SLERP from axis-angles directly
        # Recompute quats from cam-rot matrices: not needed, use original aa arrays if available; fallback using matrices -> approximate
        # Build aa arrays from original inputs for SLERP
        # Note: r_aa3_all and l_aa3_all aligned to r_ids/l_ids; we already converted to matrices above per frame IDS
        # To ensure consistency, derive aa arrays aligned to frame_ids from R_cam via log map is heavy; instead, reuse per-frame R_cam and do simple halfway slerp via quats reconstructed
        def mats_to_quats(R_seq: np.ndarray) -> np.ndarray:
            Tn = R_seq.shape[0]
            quats = np.zeros((Tn, 4), dtype=np.float32)
            for k in range(Tn):
                Rk = R_seq[k]
                tr = np.trace(Rk)
                if tr > 0.0:
                    S = np.sqrt(tr + 1.0) * 2.0
                    w = 0.25 * S
                    x = (Rk[2, 1] - Rk[1, 2]) / S
                    y = (Rk[0, 2] - Rk[2, 0]) / S
                    z = (Rk[1, 0] - Rk[0, 1]) / S
                else:
                    if Rk[0, 0] > Rk[1, 1] and Rk[0, 0] > Rk[2, 2]:
                        S = np.sqrt(1.0 + Rk[0, 0] - Rk[1, 1] - Rk[2, 2]) * 2.0
                        w = (Rk[2, 1] - Rk[1, 2]) / S
                        x = 0.25 * S
                        y = (Rk[0, 1] + Rk[1, 0]) / S
                        z = (Rk[0, 2] + Rk[2, 0]) / S
                    elif Rk[1, 1] > Rk[2, 2]:
                        S = np.sqrt(1.0 + Rk[1, 1] - Rk[0, 0] - Rk[2, 2]) * 2.0
                        w = (Rk[0, 2] - Rk[2, 0]) / S
                        x = (Rk[0, 1] + Rk[1, 0]) / S
                        y = 0.25 * S
                        z = (Rk[1, 2] + Rk[2, 1]) / S
                    else:
                        S = np.sqrt(1.0 + Rk[2, 2] - Rk[0, 0] - Rk[1, 1]) * 2.0
                        w = (Rk[1, 0] - Rk[0, 1]) / S
                        x = (Rk[0, 2] + Rk[2, 0]) / S
                        y = (Rk[1, 2] + Rk[2, 1]) / S
                        z = 0.25 * S
                quats[k] = np.array([w, x, y, z], dtype=np.float32)
            # Normalize
            norms = np.linalg.norm(quats, axis=1, keepdims=True) + 1e-8
            quats = quats / norms
            return quats
        l_quat = mats_to_quats(l_R_cam)
        r_quat = mats_to_quats(r_R_cam)
        def upsample_quat_half(quats: np.ndarray) -> np.ndarray:
            Tn = quats.shape[0]
            if Tn <= 1:
                return quats.copy()
            out = np.zeros((2 * Tn - 1, 4), dtype=np.float32)
            out[0::2] = quats
            for i in range(Tn - 1):
                out[2 * i + 1] = quat_slerp(quats[i], quats[i + 1], 0.5)
            return out
        # print(f"Debug: Data shapes - imgs_15: {imgs_15.shape[0]}, r_quat: {r_quat.shape[0]}, r_t3_cam: {r_t3_cam.shape[0]}, cam_extr_flat_15: {cam_extr_flat_15.shape[0]}")
        l_quat_30 = upsample_quat_half(l_quat)
        r_quat_30 = upsample_quat_half(r_quat)
        l_R_cam_30 = np.stack([quat_to_rotmat(q) for q in l_quat_30], axis=0)
        r_R_cam_30 = np.stack([quat_to_rotmat(q) for q in r_quat_30], axis=0)
        l_t3_cam_30 = upsample_linear(l_t3_cam)
        r_t3_cam_30 = upsample_linear(r_t3_cam)
        cam_extr_30 = upsample_extrinsic_forward_fill(cam_extr_flat_15)
        # Upsample images by forward-fill: insert previous frame in-between
        if imgs_15.shape[0] > 0:
            Timg = imgs_15.shape[0]
            imgs_30 = np.zeros((2 * Timg - 1, 384, 384, 3), dtype=np.uint8)
            imgs_30[0::2] = imgs_15
            imgs_30[1::2] = imgs_15[:-1]
            # Align to T30 if mismatch (pad/truncate)
            if imgs_30.shape[0] < cam_extr_30.shape[0]:
                pad = np.zeros((cam_extr_30.shape[0] - imgs_30.shape[0], 384, 384, 3), dtype=np.uint8)
                imgs_30 = np.concatenate([imgs_30, pad], axis=0)
            elif imgs_30.shape[0] > cam_extr_30.shape[0]:
                imgs_30 = imgs_30[:cam_extr_30.shape[0]]
        else:
            imgs_30 = np.zeros((cam_extr_30.shape[0], 384, 384, 3), dtype=np.uint8)

        # Transform wrist to world frame per frame using camera extrinsic (world->camera): x_w = R_cw * x_c + t_cw; R_w = R_cw * R_c
        def inv_extrinsic(flat16: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            M = flat16.reshape(4, 4)
            Rwc = M[:3, :3]
            twc = M[:3, 3]
            Rcw = Rwc.T
            tcw = -Rcw @ twc
            return Rcw.astype(np.float32), tcw.astype(np.float32)
        T30 = l_pose_30.shape[0]
        l_t3_world_30 = np.zeros((T30, 3), dtype=np.float32)
        r_t3_world_30 = np.zeros((T30, 3), dtype=np.float32)
        l_R_world_30 = np.zeros((T30, 3, 3), dtype=np.float32)
        r_R_world_30 = np.zeros((T30, 3, 3), dtype=np.float32)
        for i in range(T30):
            Rcw, tcw = inv_extrinsic(cam_extr_30[i])
            l_t3_world_30[i] = Rcw @ l_t3_cam_30[i] + tcw
            r_t3_world_30[i] = Rcw @ r_t3_cam_30[i] + tcw
            l_R_world_30[i] = Rcw @ l_R_cam_30[i]
            r_R_world_30[i] = Rcw @ r_R_cam_30[i]

        # Convert rotations to 6D
        l_rot6_world_30 = np.stack([rotmat_to_rot6(R) for R in l_R_world_30], axis=0)
        r_rot6_world_30 = np.stack([rotmat_to_rot6(R) for R in r_R_world_30], axis=0)
        # print(f"Debug: First frame - Rcw: {inv_extrinsic(cam_extr_30[0])[0][:, :2].flatten()}")
        # print(f"Debug: r_rot6_world_30 first frame: {r_rot6_world_30[0, :]}")
        # print(f"Debug: r_t3_world_30 first frame: {r_t3_world_30[0, :]}")

        # Final state/action at 30Hz
        state_hand = np.concatenate([l_pose_30, r_pose_30], axis=1)  # [T30,30/90]
        state_wrist = np.concatenate([l_t3_world_30, r_t3_world_30, l_rot6_world_30, r_rot6_world_30], axis=1)  # [T30,18]
        state_shape = np.concatenate([l_shape10_30, r_shape10_30], axis=1)  # [T30,20]

        if T30 <= 1:
            continue

        # Check episode validity before processing
        is_valid = check_episode_validity(
            l_t3_cam_30, r_t3_cam_30,
            l_t3_world_30, r_t3_world_30,
            cam_extr_30
        )
        
        if not is_valid:
            print(f"  Skipping invalid episode: {rel_key}")
            continue

        # Data is already segmented, treat each directory as one episode
        segments = [(0, T30 - 1)]
        print(f"  Using pre-segmented episode: frames 0-{T30-1}")

        # Process each segment separately
        for seg_idx, (start_frame, end_frame) in enumerate(segments):
            if end_frame <= start_frame:
                continue
                
            seg_len = end_frame - start_frame + 1
            if seg_len <= 1:
                continue
                
            print(f"    Processing segment {seg_idx}: frames {start_frame}-{end_frame} (length: {seg_len})")
            
            # Generate episode name - use directory name directly since data is already segmented
            episode_name = rel_key
            episode_names.append(episode_name)
            print(f"    Episode name: {episode_name}")
            
            # Extract segment data
            seg_state_hand = state_hand[start_frame:end_frame+1]  # [seg_len, 30]
            seg_state_wrist = state_wrist[start_frame:end_frame+1]  # [seg_len, 18]
            seg_state_shape = state_shape[start_frame:end_frame+1]  # [seg_len, 20]
            seg_cam_extr = cam_extr_30[start_frame:end_frame+1]  # [seg_len, 16]
            seg_imgs = imgs_30[start_frame:end_frame+1]  # [seg_len, 384, 384, 3]
            
            # Create state/action pairs (current -> next)
            eff_T = seg_len - 1
            if eff_T <= 0:
                continue
                
            state_hand_eff = seg_state_hand[:-1]
            state_wrist_eff = seg_state_wrist[:-1]
            state_shape_eff = seg_state_shape[:-1]
            action_hand_eff = seg_state_hand[1:]
            action_wrist_eff = seg_state_wrist[1:]
            action_shape_eff = seg_state_shape[1:]
            cam_extr_eff = seg_cam_extr[:-1]
            image_eff = seg_imgs[:-1]

            # Instructions - load from filtered_instructions.json
            instructions = load_filtered_instructions(data_root, rel_key)
            if not instructions:
                # Skip episodes without instructions
                print(f"    Skip episode {rel_key}: no instructions found")
                continue
            if instructions[0][:5] == "Error":
                print(f"    Skip episode {rel_key}: error instructions found")
                continue
            
            # Append segment to datasets
            n = state_hand_ds.shape[0]
            state_hand_ds.resize((n + eff_T, hand_dim))
            state_wrist_ds.resize((n + eff_T, 18))
            action_hand_ds.resize((n + eff_T, hand_dim))
            action_wrist_ds.resize((n + eff_T, 18))
            state_shape_ds.resize((n + eff_T, 20))
            action_shape_ds.resize((n + eff_T, 20))
            instruction_ds.resize((n + eff_T, 5))
            instruction_num_ds.resize((n + eff_T,))
            presence_ds.resize((n + eff_T,))
            camera_extrinsic_ds.resize((n + eff_T, 16))
            camera_intrinsic_ds.resize((n + eff_T, 4))
            image_ds.resize((n + eff_T, 384, 384, 3))

            state_hand_ds[n:n+eff_T] = state_hand_eff
            state_wrist_ds[n:n+eff_T] = state_wrist_eff
            action_hand_ds[n:n+eff_T] = action_hand_eff
            action_wrist_ds[n:n+eff_T] = action_wrist_eff
            state_shape_ds[n:n+eff_T] = state_shape_eff
            action_shape_ds[n:n+eff_T] = action_shape_eff
            
            # Store instructions for this episode
            original_count = len(instructions)
            # Pad with the last instruction if we have fewer than 5
            padded_instructions = instructions[:5]  # Take first 5
            while len(padded_instructions) < 5:
                padded_instructions.append(padded_instructions[-1] if padded_instructions else "do something useful")
            
            # Store instructions and presence for each frame (repeated from episode)
            instruction_count = min(original_count, 5)
            for i in range(eff_T):
                instruction_ds[n + i] = padded_instructions
                instruction_num_ds[n + i] = instruction_count
                presence_ds[n + i] = presence_code
            print(f"    Stored {len(padded_instructions)} instructions and presence for {eff_T} frames (original count: {original_count})")
            
            camera_extrinsic_ds[n:n+eff_T] = cam_extr_eff.astype(np.float32)
            camera_intrinsic_ds[n:n+eff_T] = load_hoi4d_episode_intrinsics(data_root, rel_key, eff_T).astype(np.float32)
            image_ds[n:n+eff_T] = image_eff

            end_index = n + eff_T
            episode_ends.append(int(end_index))
            total_frames += int(eff_T)
            total_episodes += 1
            episode_counter += 1  # Increment counter for next episode

            if (total_episodes % 200) == 0:
                print(f"Processed {total_episodes} episodes, frames so far: {total_frames}")

    # Meta
    meta_grp.create_dataset('episode_ends', data=np.array(episode_ends, dtype=np.int64), dtype=np.int64, overwrite=True)
    
    # Add episode names dataset
    if episode_names:
        max_name_length = max(len(name) for name in episode_names)
        meta_grp.create_dataset('episode_names', data=np.array(episode_names, dtype=f"U{max_name_length}"), overwrite=True)
    
    root.attrs['n_episodes'] = int(total_episodes)
    root.attrs['n_frames'] = int(total_frames)

    print(f"Done. Episodes: {total_episodes}, Total frames: {total_frames}")
    print(f"Added {len(episode_names)} episode names")


def main():
    parser = argparse.ArgumentParser(description='Build HOI4D Zarr dataset from pre-segmented *_mano.npy files. Expected structure: {rel_key}/segment_{id:02d}/ with *_mano.npy files.')
    parser.add_argument('--data_root', type=str, default='/share_data/datasets/hoi4d_segmented', help='HOI4D root directory')
    parser.add_argument('--output', type=str, default='/share_data/datasets/hoi4d_segmented/hoi4d.zarr', help='Output Zarr path (directory)')
    parser.add_argument('--dirty_episodes', type=str, default=None, help='Path to dirty_episodes.json to skip bad episodes')
    parser.add_argument('--use_full_pose', action='store_true', help='Use 45D PCA instead of 15D PCA')
    parser.add_argument('--split_file', type=str, default='/home/guantianrui/HOI4D/split.json', help='Path to dataset split JSON file (optional)')
    parser.add_argument('--split_type', type=str, choices=['train', 'test_unseen_object', 'test_unseen_room_layout', 'test_seen', 'test_unseen'], default=None, help='Split type to use (train or test, required if split_file is provided)')
    args = parser.parse_args()

    # 验证分割参数
    if args.split_file and not args.split_type:
        print("Error: --split_type must be specified when --split_file is provided")
        return
    if args.split_type and not args.split_file:
        print("Error: --split_file must be specified when --split_type is provided")
        return

    build_hoi4d_zarr(args.data_root, args.output, mano_root='', image_backend='auto', dirty_episodes_file=args.dirty_episodes, use_full_pose=args.use_full_pose, split_file=args.split_file, split_type=args.split_type)


if __name__ == '__main__':
    main()

