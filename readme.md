## 1. Dataset Reviewer

### Usage

1. create a conda env called egocls (/w python 3.10)
2. install dependencies from requirement.txt (chumpy may require --no-build-isolation)
3. install Manopt
```
cd /share_data/zhangtingrui/manopth/
pip install .
```
4. Run the web server
```
export WDS_REVIEW_AUTH_TOKEN='your-token' # as password
./run_web.sh path/to/dataset
```
Note that a cache will be build when the script is runned for the first time, and it will take around 20 mins. In the next run, the script will prompt you whether to overwrite the cache, please type **N** to skip the cache building process.

## 2. Dataset processing scripts

./HOI$D/build_hoi4d_wds.py # multi npy version
./OakInk2/my-oakink2/build_oakink2_wds.py # 148 lowdim version
./TACO-Instructions/build_taco_wds.py # multi npy version
./convert_wds_lowdim.py # convert multi npy to 148 lowdim version

## 3. Converted Lowdim WDS Format

The output sample contains only:

- `image.jpg`
- `lowdim.npy`
- `meta.json`

## 4. `lowdim.npy` Definition

- dtype: `float32`
- shape: `(128,)`

Exact construction:

```python
lowdim = concat([
    wrist,      # 18
    hand,       # 90
    extrinsic,  # 16
    intrinsic,  # 4
])
```

So the final layout is:

- `0:18`     = `state_wrist`
- `18:108`   = `state_hand`
- `108:124`  = `extrinsic`
- `124:128`  = `intrinsic`


## 5. Internal Layout of `lowdim.npy`

### 5.1 Wrist block: `lowdim[0:18]`

This block exactly preserves the original `state_wrist.npy` order:

- `0:3`    = left translation
- `3:6`    = right translation
- `6:12`   = left rotation 6D
- `12:18`  = right rotation 6D


### 5.2 Hand block: `lowdim[18:108]`

This block exactly preserves the original `state_hand.npy` order:

- `18:63`   = left hand 45D
- `63:108`  = right hand 45D


### 5.3 Extrinsic block: `lowdim[108:124]`

- flattened `4x4` `World2Cam`


### 5.4 Intrinsic block: `lowdim[124:128]`

- `[fx, fy, cx, cy]`


## 6. Single-Hand Handling Rule

Before concatenation, the converter must mask absent hands using `presence`.

This is required especially for HOI4D, because the upstream WDS builder may forward-fill the missing side.

### 6.1 If `presence == 1` (left only)

Keep:

- left hand `state_hand[0:45]`
- left translation `state_wrist[0:3]`
- left rotation `state_wrist[6:12]`

Zero-fill:

- right hand `state_hand[45:90]`
- right translation `state_wrist[3:6]`
- right rotation `state_wrist[12:18]`


### 6.2 If `presence == 2` (right only)

Keep:

- right hand `state_hand[45:90]`
- right translation `state_wrist[3:6]`
- right rotation `state_wrist[12:18]`

Zero-fill:

- left hand `state_hand[0:45]`
- left translation `state_wrist[0:3]`
- left rotation `state_wrist[6:12]`


### 6.3 If `presence == 3` (both)

Keep all state values unchanged.


### 6.4 If `presence == 0` (none)

Zero-fill both hands:

- `state_hand[:] = 0`
- `state_wrist[:] = 0`


## 7. Correct Reference Implementation

The correct logic is conceptually:

```python
state_hand = load("state_hand.npy")      # (90,)
state_wrist = load("state_wrist.npy")    # (18,)
extrinsic = load("extrinsic.npy")        # (16,)
intrinsic = load("intrinsic.npy")        # (4,)
presence = load_presence(...)

if presence == 1:
    state_hand[45:90] = 0
    state_wrist[3:6] = 0
    state_wrist[12:18] = 0
elif presence == 2:
    state_hand[0:45] = 0
    state_wrist[0:3] = 0
    state_wrist[6:12] = 0
elif presence == 0:
    state_hand[:] = 0
    state_wrist[:] = 0
elif presence == 3:
    pass
else:
    raise ValueError("presence must be 0/1/2/3")

lowdim = np.concatenate([state_wrist, state_hand, extrinsic, intrinsic], axis=0)
```


## 8. How to Recover Fields from `lowdim.npy`

To decode a converted sample:

```python
lowdim = np.asarray(lowdim, dtype=np.float32).reshape(128)

state_wrist = lowdim[0:18]
state_hand = lowdim[18:108]
extrinsic = lowdim[108:124]
intrinsic = lowdim[124:128]
```

Then the wrist sub-layout is still:

```python
left_t = state_wrist[0:3]
right_t = state_wrist[3:6]
left_rot6 = state_wrist[6:12]
right_rot6 = state_wrist[12:18]
```

and the hand sub-layout is:

```python
left_hand = state_hand[0:45]
right_hand = state_hand[45:90]
```


## 9. How Rendering Should Infer Presence for Lowdim Samples

If rendering a converted lowdim sample and no standalone `presence.npy` exists:

- first prefer `meta["presence"]` if present,
- but for robustness it is also valid to infer presence from zero-filled slices.

Robust inference rule:

- left is absent if:
  - `state_hand[0:45]` is all zero, and
  - `state_wrist[0:3]` is all zero, and
  - `state_wrist[6:12]` is all zero
- right is absent if:
  - `state_hand[45:90]` is all zero, and
  - `state_wrist[3:6]` is all zero, and
  - `state_wrist[12:18]` is all zero

This inference rule is only correct if the converter already applied the proper masking described above.

