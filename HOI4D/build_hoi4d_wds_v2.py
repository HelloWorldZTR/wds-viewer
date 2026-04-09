#!/usr/bin/env python3
"""
Build HOI4D WebDataset shards with frame-level hand presence labels.

Note: this is the new, 148dim lowdim version.

Usage:
```bash
python HOI4D/build_hoi4d_wds_v2.py \
    --data_root /share_data/guantianrui/datasets/hoi4d/ \
    --use_full_pose \
    --no_resize \
    --failed_jsonl hoi4d_failed.jsonl\
    --output /share_data/zhangtingrui/datasets/hoi4d_no_resize/hoi4d
``` 

Each sample corresponds to one timestep t in the native 15 FPS sequence and contains:
- image.jpg: current RGB frame
- lowdim.npy
- meta.json: episode/frame metadata

Hand pose is exported in 45D PCA per hand, i.e. 90D after left/right concatenation.
When source files contain 15D PCA coefficients, the remaining 30 PCA dimensions are zero-padded.
"""

import argparse
import glob
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2

# Optional accelerator
try:
    import decord # type: ignore
    _HAS_DECORD = True
except Exception:
    _HAS_DECORD = False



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
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ], dtype=np.float32)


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


def normalize_mano_pose_to_45d(pose_coeff: np.ndarray) -> np.ndarray:
    """Normalize MANO PCA pose coefficients to 45D.

    HOI4D precomputed files typically store the first 15 PCA coefficients.
    We preserve those and pad the remaining 30 coefficients with zeros so the
    exported WebDataset always uses the 45D PCA layout.
    """
    pose = np.asarray(pose_coeff, dtype=np.float32).reshape(-1)
    if pose.shape[0] == 45:
        return pose
    if pose.shape[0] == 15:
        out = np.zeros((45,), dtype=np.float32)
        out[:15] = pose
        return out
    raise ValueError(f"Unsupported MANO pose_coeff dimension: {pose.shape[0]}")


def _load_video_with_decord(vid_path: str, backend: str) -> Optional[np.ndarray]:
    if not _HAS_DECORD:
        return None

    contexts = []
    if backend in ("auto", "decord"):
        try:
            contexts.append(("gpu", decord.gpu(0))) # type: ignore
        except Exception:
            pass
        try:
            contexts.append(("cpu", decord.cpu(0))) # type: ignore
        except Exception:
            pass

    for _, ctx in contexts:
        try:
            vr = decord.VideoReader(vid_path, ctx=ctx) # type: ignore
            if len(vr) > 0:
                return vr.get_batch(list(range(len(vr)))).asnumpy()
        except Exception:
            continue
    return None


def load_hoi4d_images_15hz(data_root: str, rel_key: str, no_resize:bool, img_size: int = 384, backend: str = "auto") -> np.ndarray:
    """Decode HOI4D RGB video at 15Hz and resize to [T, H, W, 3] uint8."""
    vid_path = os.path.join(data_root, "HOI4D_release", rel_key, "align_rgb", "image.mp4")
    if not os.path.isfile(vid_path):
        return np.zeros((0, img_size, img_size, 3), dtype=np.uint8)

    frames_nhwc: Optional[np.ndarray] = None
    use_decord = (backend in ("auto", "decord")) and _HAS_DECORD

    if use_decord:
        frames_nhwc = _load_video_with_decord(vid_path, backend)

    if frames_nhwc is None:
        cap = cv2.VideoCapture(vid_path)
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

    if no_resize:
        return np.stack(
            [frame for frame in frames_nhwc],
            axis=0,
        ).astype(np.uint8)
    else:
        return np.stack(
            [cv2.resize(frame, (img_size, img_size), interpolation=cv2.INTER_AREA) for frame in frames_nhwc],
            axis=0,
        ).astype(np.uint8)

def _resolve_hoi4d_path_with_wildcard(base_root: str, rel_key: str, tail: str) -> str:
    exact = os.path.join(base_root, rel_key, tail)
    if os.path.isfile(exact):
        return exact
    parts = rel_key.replace("\\", "/").split("/")
    tokens: Dict[str, Optional[str]] = {key: None for key in ["H", "C", "N", "S", "s", "T"]}
    for part in parts:
        for key in list(tokens.keys()):
            if part.startswith(key) and len(part) > 1 and part[1:].isdigit():
                tokens[key] = part[1:]
    pattern = os.path.join(base_root, "**", f"T{tokens['T']}", tail) if tokens["T"] else os.path.join(base_root, "**", tail)
    candidates = glob.glob(pattern, recursive=True)
    if not candidates:
        return ""

    def ok(path: str) -> bool:
        sp = path.replace("\\", "/")
        for key in ["H", "C", "N", "S", "s"]:
            value = tokens[key]
            if value is not None and f"/{key}{value}/" not in sp:
                return False
        return True

    filtered = [path for path in candidates if ok(path)]
    hits = filtered if filtered else candidates
    hits.sort(key=len)
    return hits[0] if hits else ""

def _episode_index_cache_dir() -> str:
    cache_dir = os.path.join(os.path.dirname(__file__), ".cache", "episode_dir_indices")
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def _episode_index_cache_path(root: str, kind: str) -> str:
    root_abs = os.path.abspath(root)
    digest = hashlib.md5(root_abs.encode("utf-8")).hexdigest()
    return os.path.join(_episode_index_cache_dir(), f"{kind}_{digest}.json")


def _load_episode_dir_index(root: str, kind: str) -> Optional[Dict[str, str]]:
    cache_path = _episode_index_cache_path(root, kind)
    if not os.path.isfile(cache_path):
        return None
    try:
        with open(cache_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("root") != os.path.abspath(root):
            return None
        mapping = payload.get("mapping")
        if not isinstance(mapping, dict):
            return None
        return {str(key): str(value) for key, value in mapping.items()}
    except Exception:
        return None


def _save_episode_dir_index(root: str, kind: str, mapping: Dict[str, str]) -> None:
    cache_path = _episode_index_cache_path(root, kind)
    payload = {
        "root": os.path.abspath(root),
        "kind": kind,
        "mapping": mapping,
    }
    try:
        with open(cache_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
    except Exception:
        pass


def collect_mano_episode_dirs(side_root: str) -> Dict[str, str]:
    cached = _load_episode_dir_index(side_root, "mano_episode_dirs")
    if cached is not None:
        return cached

    mapping: Dict[str, str] = {}
    for cur_root, _, files in os.walk(side_root):
        if any(filename.endswith("_mano.npy") for filename in files):
            rel = os.path.relpath(cur_root, side_root).replace("\\", "/")
            mapping[rel] = cur_root
    _save_episode_dir_index(side_root, "mano_episode_dirs", mapping)
    return mapping


def parse_frame_id_from_fname(fname: str) -> int:
    stem = os.path.splitext(fname)[0]
    try:
        return int(stem.split("_")[0])
    except Exception:
        return -1


def load_episode_from_mano_npys(ep_dir: str) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    files = [filename for filename in os.listdir(ep_dir) if filename.endswith("_mano.npy")]
    if not files:
        return (
            [],
            np.zeros((0, 45), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 10), dtype=np.float32),
        )
    files.sort(key=parse_frame_id_from_fname)

    frame_ids: List[int] = []
    pose_list: List[np.ndarray] = []
    aa3_list: List[np.ndarray] = []
    t3_list: List[np.ndarray] = []
    shape_list: List[np.ndarray] = []

    for filename in files:
        fid = parse_frame_id_from_fname(filename)
        if fid < 0:
            continue
        path = os.path.join(ep_dir, filename)
        try:
            data = np.load(path, allow_pickle=True).item()
        except Exception:
            continue
        if not all(key in data for key in ("pose_coeff", "global_rot", "trans", "beta")):
            continue
        try:
            pose = normalize_mano_pose_to_45d(data["pose_coeff"])
        except Exception:
            continue
        aa3 = np.asarray(data["global_rot"], dtype=np.float32).reshape(-1)
        t3 = np.asarray(data["trans"], dtype=np.float32).reshape(-1)
        shape10 = np.asarray(data["beta"], dtype=np.float32).reshape(-1)
        if pose.shape[0] != 45 or aa3.shape[0] != 3 or t3.shape[0] != 3 or shape10.shape[0] != 10:
            continue
        frame_ids.append(fid)
        pose_list.append(pose)
        aa3_list.append(aa3)
        t3_list.append(t3)
        shape_list.append(shape10)

    if len(frame_ids) == 0:
        return (
            [],
            np.zeros((0, 45), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 10), dtype=np.float32),
        )

    return (
        frame_ids,
        np.stack(pose_list, axis=0),
        np.stack(aa3_list, axis=0),
        np.stack(t3_list, axis=0),
        np.stack(shape_list, axis=0),
    )


def collect_annotation_episode_dirs(ann_root: str) -> Dict[str, str]:
    cached = _load_episode_dir_index(ann_root, "annotation_episode_dirs")
    if cached is not None:
        return cached

    mapping: Dict[str, str] = {}
    for cur_root, _, _ in os.walk(ann_root):
        base = os.path.basename(cur_root)
        if len(base) > 1 and base[0] == "T" and base[1:].isdigit():
            rel = os.path.relpath(cur_root, ann_root).replace("\\", "/")
            mapping[rel] = cur_root
    _save_episode_dir_index(ann_root, "annotation_episode_dirs", mapping)
    return mapping


def parse_open3d_output_log(output_log_path: str) -> Optional[np.ndarray]:
    try:
        with open(output_log_path, "r", encoding="utf-8") as handle:
            lines = [line.strip() for line in handle if line.strip()]
        edges: List[Tuple[int, np.ndarray]] = []
        i = 0
        while i < len(lines):
            header = lines[i].split()
            is_header = len(header) >= 3 and all(tok.lstrip("-").isdigit() for tok in header[:3])
            if not is_header:
                i += 1
                continue
            if i + 4 >= len(lines):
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
                edges.append((int(header[2]), np.array(rows, dtype=np.float32)))
                i += 5
            else:
                i += 1
        if not edges:
            return None
        edges.sort(key=lambda item: item[0])
        max_idx = max(idx for idx, _ in edges)
        poses = [np.eye(4, dtype=np.float32) for _ in range(max_idx)]
        have = [False] * max_idx
        for idx, mat in edges:
            if 1 <= idx <= max_idx:
                poses[idx - 1] = mat.astype(np.float32)
                have[idx - 1] = True
        for i in range(1, max_idx):
            if not have[i]:
                poses[i] = poses[i - 1]
                have[i] = True
        extrinsics: List[np.ndarray] = []
        for pose in poses:
            try:
                E = np.linalg.inv(pose.astype(np.float64)).astype(np.float32)
            except Exception:
                E = np.linalg.pinv(pose.astype(np.float64)).astype(np.float32)
            extrinsics.append(E)
        return np.stack(extrinsics, axis=0)
    except Exception:
        return None


def load_hoi4d_episode_extrinsics(data_root: str, rel_key: str, T: int) -> np.ndarray:
    tail = os.path.join("3Dseg", "output.log")
    output_log = _resolve_hoi4d_path_with_wildcard(os.path.join(data_root, "HOI4D_annotations"), rel_key, tail)
    if not output_log:
        return np.zeros((T, 16), dtype=np.float32)
    mats = parse_open3d_output_log(output_log)
    if mats is None or mats.ndim != 3 or mats.shape[1:] != (4, 4):
        return np.zeros((T, 16), dtype=np.float32)
    flat = mats.reshape(mats.shape[0], 16).astype(np.float32)
    if flat.shape[0] < T:
        pad = np.zeros((T - flat.shape[0], 16), dtype=np.float32)
        flat = np.concatenate([flat, pad], axis=0)
    elif flat.shape[0] > T:
        flat = flat[:T]
    return forward_fill_rows(flat)


def load_hoi4d_episode_intrinsics(data_root: str, rel_key: str, T: int, no_resize: bool) -> np.ndarray:
    """Load camera intrinsics for HOI4D episode from camera_params/{main_episode}/intrin_384x384.npy."""
    parts = rel_key.replace("\\", "/").split("/")
    main_episode = parts[0] if parts else ""
    if not main_episode:
        raise ValueError(f"Failed to extract main episode key from {rel_key}")

    if no_resize:
        intrinsics_path = os.path.join(data_root, "camera_params", main_episode, "intrin.npy")
    else:
        intrinsics_path = os.path.join(data_root, "camera_params", main_episode, "intrin_384x384.npy")

    try:
        if not os.path.exists(intrinsics_path):
            raise FileNotFoundError(intrinsics_path)

        intrinsics = np.load(intrinsics_path)
        if intrinsics.ndim == 1 and intrinsics.shape[0] == 4:
            fx, fy, cx, cy = intrinsics.astype(np.float32)
        elif intrinsics.ndim == 2 and intrinsics.shape == (3, 3):
            fx = np.float32(intrinsics[0, 0])
            fy = np.float32(intrinsics[1, 1])
            cx = np.float32(intrinsics[0, 2])
            cy = np.float32(intrinsics[1, 2])
        elif intrinsics.ndim == 2 and intrinsics.shape[1] == 4:
            fx, fy, cx, cy = intrinsics[0].astype(np.float32)
        else:
            raise ValueError(f"Unsupported intrinsics shape: {intrinsics.shape}")

        return np.full((T, 4), [fx, fy, cx, cy], dtype=np.float32)
    except Exception as exc:
        raise ValueError(f"Failed to load camera intrinsics from {intrinsics_path}: {exc}") from exc


def sanitize_key(text: str) -> str:
    # Keep keys stable and filesystem/tar friendly.
    return "".join(char if char.isalnum() or char in ("-", "_") else "_" for char in str(text))


def make_npy_bytes(array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def make_json_bytes(payload: Dict) -> bytes:
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")

def make_jpeg_bytes(image_rgb: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("Failed to encode image as JPEG")
    return encoded.tobytes()


def normalize_output_pattern(output: str) -> str:
    if "%" in output:
        parent = os.path.dirname(output)
        if parent:
            os.makedirs(parent, exist_ok=True)
        return output
    if output.endswith(os.sep) or os.path.isdir(output):
        os.makedirs(output, exist_ok=True)
        return os.path.join(output, "shard-%06d.tar")
    if output.endswith(".tar"):
        parent = os.path.dirname(output)
        if parent:
            os.makedirs(parent, exist_ok=True)
        return output[:-4] + "-%06d.tar"
    parent = os.path.dirname(output)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return output + "-%06d.tar"


def build_lowdim(
    state_hand: np.ndarray,
    state_wrist: np.ndarray,
    state_shape: np.ndarray,
    cam_extr: np.ndarray,
    cam_intr: np.ndarray
) -> np.ndarray:
    lowdim = np.concatenate([state_wrist, state_hand, state_shape, cam_extr, cam_intr], axis=0).astype(np.float32)

    assert lowdim.shape == (148, ), f"lowdim wrong shape: expected (148,), got {lowdim.shape}"
    return lowdim


def scalar_optional_int(value) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(np.asarray(value).reshape(-1)[0])
    except Exception:
        return None
    

def load_failed_episode_rules(jsonl_path: Path) -> Dict[str, Dict[str, object]]:
    failed_by_name: Dict[str, Dict[str, object]] = {}

    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue

            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"Expected object at {jsonl_path}:{line_number}")

            episode_name = str(payload.get("episode_name") or "").strip()
            if not episode_name:
                raise ValueError(f"episode_name is required at {jsonl_path}:{line_number}")

            record = failed_by_name.setdefault(episode_name, {"has_missing_idx": False, "episode_idxs": set()})
            episode_idx = scalar_optional_int(payload.get("episode_idx"))
            if episode_idx is None:
                record["has_missing_idx"] = True
            else:
                episode_idxs = record["episode_idxs"]
                assert isinstance(episode_idxs, set)
                episode_idxs.add(episode_idx)

    return failed_by_name


def is_failed_episode(
    episode_name: str,
    episode_idx: Optional[int],
    failed_rules: Dict[str, Dict[str, object]],
) -> bool:
    record = failed_rules.get(episode_name)
    if record is None:
        return False
    if episode_idx is None:
        return True
    if bool(record.get("has_missing_idx")):
        return True
    episode_idxs = record.get("episode_idxs", set())
    return episode_idx in episode_idxs # type: ignore


def build_hoi4d_wds(data_root: str, output: str, image_backend: str = "auto", no_resize: bool = False, maxcount: int = 10000, failed_rules = None) -> None:
    try:
        import webdataset as wds
    except ImportError as exc:
        raise ImportError("webdataset is required to build shards. Please install `webdataset`.") from exc

    right_root = os.path.join(data_root, "mano_hand_pose", "right_hand")
    left_root = os.path.join(data_root, "mano_hand_pose", "left_hand")
    if not os.path.isdir(right_root) and not os.path.isdir(left_root):
        raise FileNotFoundError(f"Neither right nor left hand roots found under {os.path.join(data_root, 'mano_hand_pose')}")

    right_eps = collect_mano_episode_dirs(right_root) if os.path.isdir(right_root) else {}
    left_eps = collect_mano_episode_dirs(left_root) if os.path.isdir(left_root) else {}
    ann_root = os.path.join(data_root, "HOI4D_annotations")
    episode_eps = collect_annotation_episode_dirs(ann_root) if os.path.isdir(ann_root) else {}
    left_right_keys = set(right_eps.keys()) | set(left_eps.keys())
    keys = sorted(left_right_keys & set(episode_eps.keys()))

    output_pattern = normalize_output_pattern(output)

    print(f"Collected: left={len(left_eps)}, right={len(right_eps)}, episode={len(episode_eps)}; intersection={len(keys)}")
    print(f"Writing WebDataset shards to: {output_pattern}")

    total_episodes = 0
    total_samples = 0

    with wds.ShardWriter(output_pattern, maxcount=maxcount) as sink: # type:ignore
        for rel_key in keys:
            episode_name = sanitize_key(rel_key)
            print(f"Processing episode: {episode_name}")
            
            if failed_rules and is_failed_episode(episode_name, total_episodes, failed_rules):
                print(f"  Skipping failed episode: {episode_name}")
                total_episodes += 1
                continue

            right_dir = right_eps.get(rel_key)
            left_dir = left_eps.get(rel_key)

            r_ids, r_pose45_all, r_aa3_all, r_t3_all, r_shape10_all = (
                [],
                np.zeros((0, 45), np.float32),
                np.zeros((0, 3), np.float32),
                np.zeros((0, 3), np.float32),
                np.zeros((0, 10), np.float32),
            )
            l_ids, l_pose45_all, l_aa3_all, l_t3_all, l_shape10_all = (
                [],
                np.zeros((0, 45), np.float32),
                np.zeros((0, 3), np.float32),
                np.zeros((0, 3), np.float32),
                np.zeros((0, 10), np.float32),
            )
            if right_dir:
                r_ids, r_pose45_all, r_aa3_all, r_t3_all, r_shape10_all = load_episode_from_mano_npys(right_dir)
            if left_dir:
                l_ids, l_pose45_all, l_aa3_all, l_t3_all, l_shape10_all = load_episode_from_mano_npys(left_dir)

            frame_ids = sorted(set(r_ids) | set(l_ids))
            T = len(frame_ids)
            if T == 0:
                print(f"  Skip empty episode: {rel_key}")
                continue

            min_frame_id = min(frame_ids) if frame_ids else 0
            if min_frame_id > 0:
                frame_ids = list(range(min_frame_id)) + frame_ids
                T = len(frame_ids)

            l_pose45 = np.zeros((T, 45), dtype=np.float32)
            r_pose45 = np.zeros((T, 45), dtype=np.float32)
            l_t3_cam = np.zeros((T, 3), dtype=np.float32)
            r_t3_cam = np.zeros((T, 3), dtype=np.float32)
            l_shape10 = np.zeros((T, 10), dtype=np.float32)
            r_shape10 = np.zeros((T, 10), dtype=np.float32)
            l_R_cam = np.zeros((T, 3, 3), dtype=np.float32)
            r_R_cam = np.zeros((T, 3, 3), dtype=np.float32)

            r_idx = {fid: i for i, fid in enumerate(r_ids)}
            l_idx = {fid: i for i, fid in enumerate(l_ids)}

            presence_15 = np.zeros((T,), dtype=np.int8)
            for ti, fid in enumerate(frame_ids):
                left_present = fid in l_idx
                right_present = fid in r_idx
                presence_15[ti] = np.int8((1 if left_present else 0) + (2 if right_present else 0))

                if right_present:
                    j = r_idx[fid]
                    r_pose45[ti] = r_pose45_all[j]
                    r_t3_cam[ti] = r_t3_all[j]
                    r_shape10[ti] = r_shape10_all[j]
                    r_R_cam[ti] = axis_angle_to_rotmat(r_aa3_all[j])
                elif min_frame_id > 0 and ti < min_frame_id and len(r_ids) > 0:
                    r_pose45[ti] = r_pose45_all[0]
                    r_t3_cam[ti] = r_t3_all[0]
                    r_shape10[ti] = r_shape10_all[0]
                    r_R_cam[ti] = axis_angle_to_rotmat(r_aa3_all[0])

                if left_present:
                    j = l_idx[fid]
                    l_pose45[ti] = l_pose45_all[j]
                    l_t3_cam[ti] = l_t3_all[j]
                    l_shape10[ti] = l_shape10_all[j]
                    l_R_cam[ti] = axis_angle_to_rotmat(l_aa3_all[j])
                elif min_frame_id > 0 and ti < min_frame_id and len(l_ids) > 0:
                    l_pose45[ti] = l_pose45_all[0]
                    l_t3_cam[ti] = l_t3_all[0]
                    l_shape10[ti] = l_shape10_all[0]
                    l_R_cam[ti] = axis_angle_to_rotmat(l_aa3_all[0])

            l_pose45 = forward_fill_rows(l_pose45)
            r_pose45 = forward_fill_rows(r_pose45)
            l_t3_cam = forward_fill_rows(l_t3_cam)
            r_t3_cam = forward_fill_rows(r_t3_cam)
            l_shape10 = forward_fill_rows(l_shape10)
            r_shape10 = forward_fill_rows(r_shape10)
            for i in range(1, T):
                if not l_R_cam[i].any():
                    l_R_cam[i] = l_R_cam[i - 1]
                if not r_R_cam[i].any():
                    r_R_cam[i] = r_R_cam[i - 1]

            cam_extr_flat_15 = load_hoi4d_episode_extrinsics(data_root, rel_key, T)
            cam_intr_15 = load_hoi4d_episode_intrinsics(data_root, rel_key, T, no_resize)
            imgs_15 = load_hoi4d_images_15hz(data_root, rel_key, no_resize, img_size=384, backend=image_backend)

            if min_frame_id > 0 and imgs_15.shape[0] > 0:
                expected_img_count = T
                if imgs_15.shape[0] != expected_img_count:
                    if imgs_15.shape[0] < expected_img_count:
                        pad_count = expected_img_count - imgs_15.shape[0]
                        imgs_15 = np.concatenate([np.repeat(imgs_15[0:1], pad_count, axis=0), imgs_15], axis=0)
                    else:
                        imgs_15 = imgs_15[:expected_img_count]
                else:
                    original_frame_count = len(set(r_ids) | set(l_ids))
                    if imgs_15.shape[0] == original_frame_count:
                        imgs_15 = np.concatenate([np.repeat(imgs_15[0:1], min_frame_id, axis=0), imgs_15], axis=0)

            def inv_extrinsic(flat16: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                M = flat16.reshape(4, 4)
                Rwc = M[:3, :3]
                twc = M[:3, 3]
                Rcw = Rwc.T
                tcw = -Rcw @ twc
                return Rcw.astype(np.float32), tcw.astype(np.float32)

            if imgs_15.shape[0] < T:
                if imgs_15.shape[0] > 0:
                    pad = np.repeat(imgs_15[-1:], T - imgs_15.shape[0], axis=0)
                    imgs_15 = np.concatenate([imgs_15, pad], axis=0)
                else:
                    imgs_15 = np.zeros((T, 384, 384, 3), dtype=np.uint8)
            elif imgs_15.shape[0] > T:
                imgs_15 = imgs_15[:T]

            l_t3_world = np.zeros((T, 3), dtype=np.float32)
            r_t3_world = np.zeros((T, 3), dtype=np.float32)
            l_R_world = np.zeros((T, 3, 3), dtype=np.float32)
            r_R_world = np.zeros((T, 3, 3), dtype=np.float32)
            for i in range(T):
                Rcw, tcw = inv_extrinsic(cam_extr_flat_15[i])
                l_t3_world[i] = Rcw @ l_t3_cam[i] + tcw
                r_t3_world[i] = Rcw @ r_t3_cam[i] + tcw
                l_R_world[i] = Rcw @ l_R_cam[i]
                r_R_world[i] = Rcw @ r_R_cam[i]

            l_rot6_world = np.stack([rotmat_to_rot6(R) for R in l_R_world], axis=0)
            r_rot6_world = np.stack([rotmat_to_rot6(R) for R in r_R_world], axis=0)
            state_hand = np.concatenate([l_pose45, r_pose45], axis=1).astype(np.float32)
            state_wrist = np.concatenate([l_t3_world, r_t3_world, l_rot6_world, r_rot6_world], axis=1).astype(np.float32)
            state_shape = np.concatenate([l_shape10, r_shape10], axis=1).astype(np.float32)

            if T <= 1:
                continue

            eff_T = T - 1
            state_hand_eff = state_hand[:-1]
            state_wrist_eff = state_wrist[:-1]
            state_shape_eff = state_shape[:-1]
            action_hand_eff = state_hand[1:]
            action_wrist_eff = state_wrist[1:]
            action_shape_eff = state_shape[1:]
            cam_extr_eff = cam_extr_flat_15[:-1].astype(np.float32)
            cam_intr_eff = cam_intr_15[:-1].astype(np.float32)
            image_eff = imgs_15[:-1]
            presence_eff = presence_15[:-1].astype(np.int8)

            h, w = image_eff.shape[1:3]

            episode_idx = total_episodes
            for frame_idx in range(eff_T):
                meta = {
                    "dataset_name": "hoi4d",
                    "episode_name": episode_name,
                    "frame_idx": frame_idx,
                    "episode_idx": episode_idx,
                    "presence": int(presence_eff[frame_idx]),
                    "h": int(h),
                    "w": int(w),
                    "source_left_dir": left_dir,
                    "source_right_dir": right_dir,
                }
                sink.write(
                    {
                        "__key__": f"{episode_name}_{frame_idx:06d}",
                        "image.jpg": make_jpeg_bytes(image_eff[frame_idx]),
                        "lowdim.npy": make_npy_bytes(build_lowdim(
                            state_hand_eff[frame_idx],
                            state_wrist_eff[frame_idx],
                            state_shape_eff[frame_idx],
                            cam_extr_eff[frame_idx],
                            cam_intr_eff[frame_idx]
                        )),
                        # "state_hand.npy": make_npy_bytes(state_hand_eff[frame_idx]),
                        # "state_wrist.npy": make_npy_bytes(state_wrist_eff[frame_idx]),
                        # "state_shape.npy": make_npy_bytes(state_shape_eff[frame_idx]),
                        # "action_hand.npy": make_npy_bytes(action_hand_eff[frame_idx]),
                        # "action_wrist.npy": make_npy_bytes(action_wrist_eff[frame_idx]),
                        # "action_shape.npy": make_npy_bytes(action_shape_eff[frame_idx]),
                        # "extrinsic.npy": make_npy_bytes(cam_extr_eff[frame_idx]),
                        # "intrinsic.npy": make_npy_bytes(cam_intr_eff[frame_idx]),
                        # "presence.npy": make_npy_bytes(np.asarray(presence_eff[frame_idx], dtype=np.int8)),
                        "meta.json": make_json_bytes(meta),
                    }
                )
                total_samples += 1

            total_episodes += 1
            print(
                f"Episode {total_episodes}: {rel_key} | samples={eff_T} | "
                f"presence unique={np.unique(presence_eff).tolist()}"
            )

    print(f"Done. Episodes: {total_episodes}, Total samples: {total_samples}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HOI4D 15 FPS WebDataset shards with frame-level hand presence labels")
    parser.add_argument("--data_root", type=str, default="/share_data/datasets/hoi4d", help="HOI4D root directory")
    parser.add_argument("--output", type=str, required=True, help="Output shard pattern, .tar prefix, or directory")
    parser.add_argument(
        "--image_backend",
        type=str,
        choices=["auto", "decord", "opencv"],
        default="auto",
        help="Video decoding backend",
    )
    parser.add_argument("--maxcount", type=int, default=10000, help="Maximum number of samples per output shard")
    parser.add_argument("--no_resize", action="store_true", help="Do not resize the original image")
    parser.add_argument("--failed_jsonl", type=str, required=False, help="JSONL file listing failed episodes to drop.")
    args = parser.parse_args()

    print(f"Using config: resize={not args.no_resize}, failed_jsonl={args.failed_jsonl}") 

    if args.failed_jsonl:
        failed_rules = load_failed_episode_rules(Path(args.failed_jsonl))
    else:
        failed_rules = None

    build_hoi4d_wds(
        data_root=args.data_root,
        output=args.output,
        image_backend=args.image_backend,
        no_resize=args.no_resize,
        maxcount=args.maxcount,
        failed_rules=failed_rules,
    )


if __name__ == "__main__":
    main()
