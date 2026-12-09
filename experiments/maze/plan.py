import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

"""Plan Maze or YAM start/goal pairs using the original experiment kernels.

Outputs retain input indices; failures are recorded instead of silently dropping pairs.
This command generates trajectories, not collision-success metrics.
"""
import argparse
import importlib
import json
from pathlib import Path
import numpy as np
import torch
from common.models import Flow_L
from common.datasets.robot import JointStateDataset6D


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.set_defaults(domain='maze')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--problems', type=Path, required=True, help='Numeric .npy array (N, 2, D), in raw coordinates.')
    p.add_argument('--train-data', type=Path, help='YAM training .npy used to recover min/max normalization.')
    p.add_argument('--maze-data', type=Path, help='Maze training HDF5 used to recover observation center.')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--max-steps', type=int, default=3000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--num-problems', type=int, default=None)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    dim = 2 if args.domain == 'maze' else 6
    if args.domain == 'yam':
        if args.train_data is None:
            p.error('--train-data is required for YAM')
        ds = JointStateDataset6D(np.load(args.train_data))
        offset, scale = ds.min, ds.max-ds.min+ds.eps
    else:
        if args.maze_data is None:
            p.error('--maze-data is required for Maze')
        import h5py
        with h5py.File(args.maze_data) as f:
            obs = f['observations'][:, :2]
        offset = torch.tensor((obs.max(0)+obs.min(0))/2, dtype=torch.float32)
        scale = torch.ones(2)
    problems = np.load(args.problems)
    if problems.ndim != 3 or problems.shape[1:] != (2, dim) or not np.isfinite(problems).all():
        p.error(f'expected finite problems with shape (N, 2, {dim})')
    if args.num_problems is not None and args.num_problems < 1:
        p.error('--num-problems must be positive')
    flow = Flow_L(dim=dim)
    flow.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    flow.eval()
    kernel = importlib.import_module(f'common.planning.{args.domain}').FlowEditUCG_ours_maze_fix_arc_normal
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, pair in enumerate(problems[:args.num_problems]):
        q = (torch.tensor(pair, dtype=torch.float32)-offset)/scale
        if args.domain == 'yam':
            q = q.clamp(0, 1)
        try:
            result = kernel(flow, q[0], q[1], T_steps=50, n_max=50,
                            normal_timestep=torch.full((50,), -2), max_steps=args.max_steps)
            trajectory = torch.stack([x.reshape(dim) for x in result[1]]) * scale + offset
            if not torch.isfinite(trajectory).all():
                raise ValueError('planner returned non-finite states')
            np.save(args.out/f'path_{index:04d}.npy', trajectory.detach().numpy())
            rows.append({'problem_index': index, 'status': 'generated',
                         'goal_error_l2': float(torch.linalg.vector_norm(trajectory[-1]-torch.tensor(pair[1])))})
        except Exception as exc:
            rows.append({'problem_index': index, 'status': 'failed', 'error': str(exc)})
        (args.out/'summary.json').write_text(json.dumps({'domain': args.domain, 'seed': args.seed,
            'collision_checked': False, 'problems': rows}, indent=2)+'\n')
    print(f'Generated {sum(r["status"] == "generated" for r in rows)}/{len(rows)} trajectories; see {args.out}')


if __name__ == '__main__':
    main()
