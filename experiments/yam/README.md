# YAM

The single `ariadne-data.tar.gz` archive contains YAM training states, start/goal pairs, the pretrained checkpoint, and a reconstructed MuJoCo scene with robot meshes. Extract it at the repository root.

```bash
pip install -r requirements.txt -r requirements-yam.txt
python experiments/yam/plan.py \
  --checkpoint checkpoints/yam/flow.pth \
  --train-data data/yam/train_joint_states.npy \
  --problems data/yam/eval_start_goal.npy --out outputs/yam
python experiments/yam/evaluate.py --paths outputs/yam --out outputs/yam/evaluation.json
```

Evaluation checks training states, query endpoints, straight-line reference paths, and the generated `path_0000.npy` etc. Missing/failed planned paths remain in the denominator. A planned path succeeds only when its sampled states and query endpoints are valid and both endpoint errors are at most 0.1 rad.

## Scene and obstacles

`configs/yam_scene.json` defines the robot, table, obstacle boxes, collision options, interpolation resolution, endpoint tolerance and camera. Change box `center` and `half_size` to edit the layout or add more boxes to `obstacles`.

| Item | Configuration |
|---|---|
| Robot | MuJoCo Menagerie i2rt_yam; six arm joints, gripper fixed at zero |
| Frame | Robot base and table top at z=0 |
| Table | Center (0.12, 0, -0.03), half-size (0.42, 0.55, 0.03) m |
| Block | x=[0.16, 0.36], y=[-0.06, 0.06], z=[0, 0.27] m |
| Dataset world frame | Add (0, 0, 0.75) to scene end-effector positions |

The block is reconstructed from the existing video setup. It is usable for evaluation and visualization but is not asserted to match the original paper scene exactly. Default validity checks include obstacle contacts, table contacts and joint limits. Self-contacts are reported separately and disabled as a validity condition by default because the closed gripper model has persistent finger contacts; enable `check_self_collision` only after calibrating the contact exclusions. Segments are checked by joint-linear interpolation with a maximum per-joint increment of 0.02 rad, not a continuous collision test.

A self-contained copy of the model and configuration is included in the data archive. To use it:

```bash
python experiments/yam/evaluate.py --scene data/yam/scene/scene.json --paths outputs/yam
```

To render an image (requires a working OpenGL/EGL driver):

```bash
MUJOCO_GL=egl python experiments/yam/evaluate.py \
  --num-problems 1 --render outputs/yam/scene.png
```

## Limitations

The current models work only for certain specific complex layouts. The failure cases described in the paper remain unresolved. Changing the obstacle configuration does not retrain the flow model.
