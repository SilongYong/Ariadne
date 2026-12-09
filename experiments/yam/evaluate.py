"""Evaluate states and saved trajectories in the configurable YAM scene."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse
import json
import hashlib
import numpy as np
from common.yam_scene import YamScene, DEFAULT_CONFIG


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--train-data', type=Path, default=Path('data/yam/train_joint_states.npy'))
    p.add_argument('--problems', type=Path, default=Path('data/yam/eval_start_goal.npy'))
    p.add_argument('--paths', type=Path, help='Directory produced by plan.py, with path_0000.npy etc.')
    p.add_argument('--out', type=Path, default=Path('outputs/yam/evaluation.json'))
    p.add_argument('--max-joint-step', type=float, default=None)
    p.add_argument('--num-problems', type=int, default=None)
    p.add_argument('--render', type=Path, help='Optional PNG of an evaluation start state; use MUJOCO_GL=egl on a headless server.')
    p.add_argument('--problem-index', type=int, default=0, help='Start-state index for --render.')
    args = p.parse_args()
    scene = YamScene(args.scene)
    train = np.load(args.train_data, allow_pickle=False)
    problems = np.load(args.problems, allow_pickle=False)
    if train.ndim != 2 or train.shape[1] < 6 or not np.isfinite(train).all(): p.error('Training states must have at least six finite columns')
    if problems.ndim != 3 or problems.shape[1:] != (2, 6) or not np.isfinite(problems).all(): p.error('Problems must be finite (N, 2, 6)')
    if args.num_problems is not None and args.num_problems < 1: p.error('--num-problems must be positive')
    flags = [scene.check_state(q[:6]) for q in train]
    training = {'states': len(flags), **{k: sum(int(f[k]) for f in flags) for k in flags[0]}}
    rows = []
    for index, pair in enumerate(problems[:args.num_problems]):
        row = {'problem_index': index, 'start': scene.check_state(pair[0]), 'goal': scene.check_state(pair[1]),
               'straight_line': scene.check_path(pair, args.max_joint_step)}
        if args.paths is not None:
            path = args.paths/f'path_{index:04d}.npy'
            if not path.exists():
                row['planned'] = {'status': 'missing', 'success': False}
            else:
                try:
                    trajectory = np.load(path, allow_pickle=False)
                    checks = scene.check_path(trajectory, args.max_joint_step)
                    error = float(max(np.max(np.abs(trajectory[0]-pair[0])), np.max(np.abs(trajectory[-1]-pair[1]))))
                    checks.update(status='evaluated', endpoint_error_linf_rad=error,
                        success=bool(checks['valid'] and row['start']['valid'] and row['goal']['valid'] and error <= scene.config['endpoint_tolerance_rad']))
                    row['planned'] = checks
                except (ValueError, OSError) as exc:
                    row['planned'] = {'status': 'error', 'error': str(exc), 'success': False}
        rows.append(row)
    summary = {'scene': scene.config, 'scene_config_sha256': hashlib.sha256(args.scene.read_bytes()).hexdigest(),
               'collision_method': 'MuJoCo contacts at joint-linearly interpolated states; finite sampling, not continuous collision certification',
               'training': training, 'num_problems': len(rows), 'problems': rows}
    if args.paths is not None:
        summary['planned_successes'] = sum(int(row['planned']['success']) for row in rows)
        summary['planned_success_rate'] = summary['planned_successes']/len(rows) if rows else None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2)+'\n')
    if args.render:
        if not 0 <= args.problem_index < len(problems): p.error('--problem-index out of range')
        scene.render(problems[args.problem_index, 0], args.render)
    print(json.dumps({'training': training, 'problems': len(rows), 'planned_successes': summary.get('planned_successes'), 'output': str(args.out)}))


if __name__ == '__main__':
    main()
