"""Expand a recorded DualKUKA configuration into the evaluation CLI."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--setting', choices=['nv5', 'nv7', 'hExt22'], required=True)
    p.add_argument('--data-dir', type=Path, default=Path('data/dualkuka'))
    p.add_argument('--checkpoint-dir', type=Path, default=Path('checkpoints'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--num-problems', type=int, default=None)
    p.add_argument('--device', default=None)
    p.add_argument('--skip-collision', action='store_true')
    args = p.parse_args()
    config = json.loads((Path(__file__).resolve().parents[1]/'configs/dualkuka.json').read_text())[args.setting]
    cmd = [sys.executable, str(Path(__file__).resolve().parents[1]/'experiments/dualkuka/evaluate.py')]
    for key in ['train_hdf5', 'eval_hdf5', 'joint_hdf5']:
        cmd += ['--'+key.replace('_','-'), str(args.data_dir/config[key])]
    cmd += ['--checkpoint', str(args.checkpoint_dir/config['checkpoint']), '--out-dir', str(args.out)]
    for key in ['proj_scale', 'norm_scale', 'wall_half_extent', 'arc_size', 'seed', 'num_refinements']:
        cmd += ['--'+key.replace('_','-'), str(config[key])]
    cmd += ['--num-problems', str(args.num_problems if args.num_problems is not None else config['num_problems'])]
    if args.device: cmd += ['--device', args.device]
    if args.skip_collision: cmd += ['--skip-collision']
    subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
