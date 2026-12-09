# Experiments

Run scripts directly from the repository root after installing `requirements.txt`. Download and extract the single `ariadne-data.tar.gz` archive for both datasets and pretrained checkpoints. See [data contents](../docs/data.md) and [training/evaluation commands](../docs/experiments.md).

| Experiment | Training | Planning / evaluation |
|---|---|---|
| Maze | `python experiments/maze/train.py --help` | `python experiments/maze/evaluate.py --help` |
| DualKUKA | `python experiments/dualkuka/train.py --help` | `python experiments/dualkuka/evaluate.py --help` |
| YAM | `python experiments/yam/train.py --help` | `python experiments/yam/plan.py --help`, `python experiments/yam/evaluate.py --help` |

## Limitations

The current models are effective only for certain specific complex layouts. Their performance should not be assumed to generalize to arbitrary layouts or environments. The failure cases discussed in the paper remain unresolved in this code release; the released code and checkpoints do not provide fixes for those cases.
