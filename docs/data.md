# Training data, evaluation data and checkpoints

[Download ariadne-data.tar.gz from Google Drive](https://drive.google.com/file/d/1vgYAR6J09qGVUYoWsx3HNNBJS8QqFUcV/view?usp=sharing) (313 MB).

The archive contains 13 data files, 6 model checkpoints, and the YAM scene resources.

Run the following from the **code repository root** (the directory containing `README.md`, `experiments/`, and `common/`). The downloaded archive can stay in your Downloads folder:

```bash
cd /path/to/Ariadne
tar -xzf ~/Downloads/ariadne-data.tar.gz
sha256sum -c data/SHA256SUMS
```

Replace `/path/to/Ariadne` with your cloned repository directory and `~/Downloads/ariadne-data.tar.gz` with the actual download path. Extraction creates `data/` and `checkpoints/` directly alongside `experiments/`:

```text
Ariadne/
├── README.md
├── experiments/
├── common/
├── data/
│   ├── README.md
│   ├── SHA256SUMS
│   ├── file_manifest.json
│   ├── maze/
│   ├── dualkuka/
│   └── yam/
│       └── scene/       # Alongside the YAM .npy files
└── checkpoints/
    ├── maze/
    ├── dualkuka/
    └── yam/
```

Do not extract into an extra `data/` or `ariadne-data/` subdirectory. If you already extracted elsewhere, move the resulting `data/` and `checkpoints/` directories into the repository root. Run the experiment commands from that same root directory.

## Maze

- `data/maze/medium_train.hdf5`: medium training dataset, 2,000,000 observations (4 columns; the flow uses XY).
- `data/maze/large_train.hdf5`: large training dataset, 4,000,000 observations (4 columns; the flow uses XY).
- `checkpoints/maze/medium_flow.pth` and `large_flow.pth`: matching 2D Flow_L checkpoints.

Evaluate with `python experiments/maze/evaluate.py --env-id maze2d-medium-v1 --checkpoint checkpoints/maze/medium_flow.pth --maze-data data/maze/medium_train.hdf5 --episodes 100 --out outputs/maze/medium`. Change medium to large for the large maze. The original Gym/D4RL environment supplies resets, goals, rewards and normalized scores; no separate evaluation-pair file is required.

## DualKUKA

| Setting | Obstacles | Half-extent |
|---|---:|---:|
| nv5 | 5 | 0.14 m |
| nv7 | 7 | 0.14 m |
| hExt22 | 5 | 0.22 m |

For each setting, replace `<setting>` below with nv5, nv7 or hExt22:

- `data/dualkuka/<setting>_train_ee_euler.hdf5`: 25,000 training states, 12D XYZ + roll/pitch/yaw for both arms.
- `data/dualkuka/<setting>_eval_ee_euler.hdf5`: 200 start/goal pairs and obstacle positions in the Euler EE representation.
- `data/dualkuka/<setting>_eval_joints.hdf5`: matching 14D joint configurations used for IK initialization.
- `checkpoints/dualkuka/<setting>_flow.pth`: matching Flow_XXXL checkpoint (12 inputs, width 1024).

Run `python scripts/evaluate_dualkuka.py --setting nv5 --out outputs/dualkuka/nv5` (or nv7 / hExt22). The script selects the matching files automatically.

## YAM

- `data/yam/train_joint_states.npy`: shape (3551, 8); six arm joints followed by two gripper columns. The model uses the first six columns with min/max normalization.
- `data/yam/eval_start_goal.npy`: shape (130, 2, 6); evaluation start/goal joint angles in radians.
- `checkpoints/yam/flow.pth`: matching 6D Flow_L checkpoint.
- `data/yam/scene/scene.json`: editable table and obstacle configuration.
- `data/yam/scene/yam.xml`, `assets/`, `LICENSE`: MuJoCo YAM model, meshes and license.

Generate paths with `python experiments/yam/plan.py --checkpoint checkpoints/yam/flow.pth --train-data data/yam/train_joint_states.npy --problems data/yam/eval_start_goal.npy --out outputs/yam`. Then run `python experiments/yam/evaluate.py --scene data/yam/scene/scene.json --paths outputs/yam`.

The YAM scene reconstructs the existing video table/block setup; it is usable for collision evaluation and rendering but is not claimed to be the original paper environment. See `data/yam/scene/USAGE.md` for checks and options.

## File integrity and limitations

`data/file_manifest.json` records each file's purpose, verified structure, size and SHA-256. Training data supplies the normalization needed by its corresponding checkpoint. The current models work only for certain specific complex layouts, and the failure cases in the paper remain unresolved.
