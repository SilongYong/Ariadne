# Maze

Extract `ariadne-data.tar.gz` from the repository root. It provides `data/maze/{medium,large}_train.hdf5` and `checkpoints/maze/{medium,large}_flow.pth`.

## D4RL evaluation

Run in an environment with the original D4RL Maze2D simulator, Gym and `mujoco-py`:

```bash
export D4RL_DATASET_DIR="$PWD/data/maze"
python experiments/maze/evaluate.py \
  --env-id maze2d-medium-v1 \
  --checkpoint checkpoints/maze/medium_flow.pth \
  --maze-data data/maze/medium_train.hdf5 \
  --episodes 100 --out outputs/maze/medium
```

For large, replace `medium` with `large` in the environment ID, checkpoint, training file and output directory. No saved problem-pair file is needed: evaluation uses the start state from `env.reset()` and the goal from `env.get_target()`.

The controller executes the planned waypoints through `env.step()`. Returns are the sum of the environment's actual rewards. Scores are calculated with `env.get_normalized_score(return)`; the summary reports both that value and its conventional 100× form. Default episode horizons are taken from D4RL (medium: 600; large: 800). Planning failures remain in the aggregate with zero return. Generated paths are not replaced by a path to the true goal.

`summary.json` contains episode results and means; `episode_XXXX.npz` contains planned and executed trajectories. Use `--episodes 1` for a quick check. See `--help` for controller and reference-curve parameters.

The original environment requires MuJoCo 2.1 binaries and `mujoco-py`, with its MuJoCo path/library configuration. The D4RL source is https://github.com/Farama-Foundation/d4rl. A working environment used for release validation was Python 3.8, Gym 0.18.0, mujoco-py 2.1.2.14, Cython 0.29.37, NumPy 1.24.4 and PyTorch 1.9.1. The modern `mujoco` package used by the YAM scene does not replace this simulator.

## Training

```bash
export D4RL_DATASET_DIR="$PWD/data/maze"
python experiments/maze/train.py \
  --env-id maze2d-medium-v1 --lr 1e-4 --seed 42 \
  --epochs 1000 --batch-size 512 --out outputs/training/maze_medium.pth
```

Only the normal offline training dataset is exposed. `plan.py` is an optional path-export utility for custom endpoint pairs; `evaluate.py` is the D4RL scoring entry point.

## Limitations

The models are effective only for certain specific complex layouts. The failure cases discussed in the paper remain unresolved.
