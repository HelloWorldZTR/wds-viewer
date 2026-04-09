rsync -avz --progress . zhangtingrui@124.222.194.84:/share_data/zhangtingrui/dataprocessing

# Build datasets

python build_taco_wds.py \
    --data_root /share_data/guantianrui/datasets/taco/ \
    --use_full_pose \
    --output /share_data/zhangtingrui/datasets/taco

python build_hoi4d_wds.py \
    --data_root /share_data/guantianrui/datasets/hoi4d/ \
    --use_full_pose \
    --output /share_data/zhangtingrui/datasets/hoi4d/hoi4d

python build_egodex_wds.py \
    --data_root /share_data/guantianrui/datasets/EgoDex/ \
    --output /share_data/zhangtingrui/datasets/egodex/egodex

python3 OakInk2/my-oakink2/build_oakink2_wds.py \
  --zarr_path /share_data/guantianrui/datasets/OakInk-v2/oakink2_train.zarr \
  --output /share_data/zhangtingrui/datasets/oakink2/oakink2


# visualization

python3 vis/render_wds_episode_windows.py \
  --input /share_data/zhangtingrui/datasets/taco  \
  --output ./debug_vis_windows \
  --window-size 30 \
  --stride 15 \
  --limit-windows 12

python3 vis/render_wds_samples.py \
    --input /share_data/zhangtingrui/datasets/taco_v3 \
    --samples-per-shard 4 \
    --output debug_vis_taco_v3

python3 vis/render_wds_samples.py \
    --input /share_data/zhangtingrui/datasets/oakink2_v2 \
    --samples-per-shard 4 \
    --output debug_vis_oakink2_v2

python vis/load_wds_episode_windows_lowdim.py \
    --input /share_data/zhangtingrui/datasets/taco_v2 \
    --output ./debug \
    --limit-windows 100

python vis/load_wds_episode_windows_lowdim.py \
    --input /share_data/zhangtingrui/datasets/hoi4d_v2 \
    --output ./debug \
    --limit-windows 100

python vis/load_wds_episode_windows_lowdim.py \
    --input /share_data/zhangtingrui/datasets/oakink2_v2 \
    --output ./debug \
    --limit-windows 100

# convert

python convert_wds_lowdim.py \
    --dataset-name taco \
    --input /share_data/zhangtingrui/datasets/taco \
    --output /share_data/zhangtingrui/datasets/taco_v3/taco

python convert_wds_lowdim.py \
    --dataset-name hoi4d \
    --input /share_data/zhangtingrui/datasets/hoi4d \
    --output /share_data/zhangtingrui/datasets/hoi4d_v3/hoi4d

python convert_wds_lowdim.py \
    --dataset-name oakink2 \
    --input /share_data/zhangtingrui/datasets/oakink2 \
    --output /share_data/zhangtingrui/datasets/oakink2_v3/oakink2

python OakInk2/my-oakink2/build_oakink2_wds.py \
    --data_root /share_data/guantianrui/datasets/OakInk-v2/ \
    --mano_dir /share_data/guantianrui/datasets/OakInk-v2/Mano_Poses \
    --output /share_data/zhangtingrui/datasets/oakink2_v5/oakink2 \
    --use_full_pose

python3 OakInk2/my-oakink2/fix_oakink2_presence_wds.py \
  --input /share_data/zhangtingrui/datasets/oakink2_v3 \
  --output /share_data/zhangtingrui/datasets/oakink2_v4/oakink2 \
  --visibility-threshold 20 \
  --debug \
  --debug-output-dir ./oakink2_presence_fixed_debug \
  --debug-limit 10

python3 filter_wds_by_review.py export-failed \
    --db path/to/wds_review.sqlite3 \
    --output failed.jsonl

python3 filter_wds_by_review.py filter-lowdim \
    --input /share_data/zhangtingrui/datasets/hoi4d_v3 \
    --failed-jsonl hoi4d_failed.jsonl \
    --output /share_data/zhangtingrui/datasets/hoi4d_v3_filtered/hoi4d \
    --maxcount 10000
