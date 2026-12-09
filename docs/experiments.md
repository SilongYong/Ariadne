# Running the experiments

Run commands from the repository root after installing the dependencies and extracting `ariadne-data.tar.gz`. The archive contains the training data, evaluation data, checkpoints, and YAM scene resources.

## Maze

The medium and large loaders read D4RL HDF5 directly; these training commands do not need a running Gym/MuJoCo environment.

```bash
export D4RL_DATASET_DIR="$PWD/data/maze"
python experiments/maze/train.py \
  --env-id maze2d-medium-v1 \
  --lr 1e-4 --seed 42 --epochs 1000 --batch-size 512 \
  --out checkpoints/maze/medium_flow.pth
```

For large, change `--env-id` to `maze2d-large-v1` and choose a separate output. The offline loader retains the original first-100,000-samples training convention.

Evaluate using the original Gym/D4RL Maze2D environment. Start states and goals come from the environment; no `problems.npy` file is required.

```bash
python experiments/maze/evaluate.py \
  --env-id maze2d-medium-v1 \
  --checkpoint checkpoints/maze/medium_flow.pth \
  --maze-data data/maze/medium_train.hdf5 \
  --episodes 100 --out outputs/maze/medium
```

For large, use `maze2d-large-v1`, `checkpoints/maze/large_flow.pth`, and `data/maze/large_train.hdf5`. Evaluation plans from `env.reset()` to `env.get_target()`, executes waypoint actions with `env.step()`, sums the environment rewards, and computes `env.get_normalized_score(total_reward)`. It uses the environment horizon (600 steps for medium; 800 for large). `summary.json` records per-episode returns, normalized scores, and their means; both the raw normalized score and the conventional score multiplied by 100 are included. Each episode also saves planned and executed XY trajectories.

This evaluation requires the original D4RL/Gym `mujoco-py` environment. Use the same working D4RL environment as the original experiments; the modern `mujoco` dependency used for YAM does not replace it. Set `D4RL_DATASET_DIR` to a writable dataset directory before running. `experiments/maze/plan.py` remains available for exporting paths for custom start/goal pairs, but is not the scoring entry point.

## YAM

The flow uses the first six columns of `train_joint_states.npy`, with per-joint min/max normalization. The same training file must be provided at inference. Extra gripper columns are ignored.

```bash
python experiments/yam/train.py \
  --data data/yam/train_joint_states.npy \
  --epochs 10000 --batch-size 64 --lr 1e-4 --seed 42 \
  --out checkpoints/yam/flow.pth
python experiments/yam/plan.py \
  --checkpoint checkpoints/yam/flow.pth \
  --train-data data/yam/train_joint_states.npy \
  --problems data/yam/eval_start_goal.npy --out outputs/yam
```

Each path keeps its input problem index. Exceptions are recorded in `summary.json`, so failed problems do not shift the remaining paths' indices. The planner retains the original input clamping and unconstrained output endpoint; inspect `goal_error_l2`. Planning currently runs on CPU, as in the recovered YAM script.


## DualKUKA

Extract `ariadne-data.tar.gz` from the repository root. The archive contains the training data, evaluation problems, and pretrained checkpoints for all three paper settings:

| Paper setting / `--setting` | Obstacles | Obstacle half-extent |
|---|---:|---:|
| `nv5` | 5 | 0.14 m |
| `nv7` | 7 | 0.14 m |
| `hExt22` | 5 | 0.22 m |

For each setting, the archive provides four matching files. Replace `<setting>` below with `nv5`, `nv7`, or `hExt22`:

| File | What it contains |
|---|---|
| `data/dualkuka/<setting>_train_ee_euler.hdf5` | 25,000 feasible training states, with XYZ and roll/pitch/yaw for each arm (12 dimensions) |
| `data/dualkuka/<setting>_eval_ee_euler.hdf5` | 200 start/goal pairs in the same 12D representation, plus obstacle positions |
| `data/dualkuka/<setting>_eval_joints.hdf5` | Matching start/goal joint configurations (14 dimensions), used to initialize IK during evaluation |
| `checkpoints/dualkuka/<setting>_flow.pth` | Pretrained flow for that setting |

Run evaluation with the supplied checkpoints:

```bash
python scripts/evaluate_dualkuka.py --setting nv5 --out outputs/dualkuka/nv5
python scripts/evaluate_dualkuka.py --setting nv7 --out outputs/dualkuka/nv7
python scripts/evaluate_dualkuka.py --setting hExt22 --out outputs/dualkuka/hExt22
```

Each command reads its matching files automatically and evaluates 200 problems. Results are written to the specified output directory: trajectory `.npy` files and `iterative_refine_summary.json` / `.csv` with collision counts, IK errors, endpoint errors and timing. To try one problem first, add `--num-problems 1`.

To train a new model, for example on nv7:

```bash
python experiments/dualkuka/train.py \
  --path data/dualkuka/nv7_train_ee_euler.hdf5 \
  --type euler --repr ee --model XXXL --dim 1024 \
  --lr 2e-5 --batch_size 1024 --epoch 51000 --gamma 1.0 \
  --dataset_type sobol --size small --block_num 8 \
  --checkpoint_root outputs/training --seed 42
```

Use the supplied checkpoints for evaluation of the released models. Newly trained checkpoints are saved under the directory passed to `--checkpoint_root`.
