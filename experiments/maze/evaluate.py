"""Plan and execute in the original Gym/D4RL Maze2D environment, then report its score."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse
import inspect
import json
import random
import numpy as np
import torch
import h5py
from common.models import Flow_L
from common.planning.maze_rollout import FlowEditUCG_ours_maze_fix_arc_normal, waypoint_controller


def rollout(env, obs, path, max_steps, gain, waypoint_radius):
    """Keep the same reset state used for planning; sum actual environment rewards."""
    wp = 0
    total_reward = 0.0
    executed = [np.asarray(obs[:2]).copy()]
    for step in range(max_steps):
        while wp < len(path)-1 and np.linalg.norm(obs[:2]-path[wp]) < waypoint_radius:
            wp += 1
        action = waypoint_controller(obs, path[wp], K=gain).squeeze()
        obs, reward, done, info = env.step(action)
        total_reward += float(reward)
        executed.append(np.asarray(obs[:2]).copy())
        if done: break
    normalized = float(env.get_normalized_score(total_reward))
    return {'return': total_reward, 'normalized_score': normalized,
            'normalized_score_100': 100*normalized, 'steps': step+1}, np.asarray(executed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env-id', choices=['maze2d-medium-v1', 'maze2d-large-v1'], required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--maze-data', type=Path, required=True)
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max-steps', type=int, default=None, help='Default: original environment episode horizon.')
    p.add_argument('--planner-max-steps', type=int, default=3000)
    p.add_argument('--controller-gain', type=float, default=5.0)
    p.add_argument('--waypoint-radius', type=float, default=0.35)
    p.add_argument('--arc-size', type=float, default=0.02)
    p.add_argument('--reference-m', type=int, default=0)
    p.add_argument('--reference-c', type=float, default=0.0)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.episodes <= 0 or (args.max_steps is not None and args.max_steps <= 0): p.error('episodes and max-steps must be positive')
    # Import only when running evaluation so --help works without the legacy simulator.
    import gym
    import d4rl  # registers the original Maze2D environments
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    with h5py.File(args.maze_data) as f: observations = f['observations'][:, :2]
    center = torch.tensor((observations.max(0)+observations.min(0))/2, dtype=torch.float32).reshape(1, 2)
    flow = Flow_L(dim=2)
    load_options = {'map_location': 'cpu'}
    if 'weights_only' in inspect.signature(torch.load).parameters:
        load_options['weights_only'] = True
    flow.load_state_dict(torch.load(args.checkpoint, **load_options))
    flow.eval()
    env = gym.make(args.env_id)
    env.seed(args.seed)
    max_steps = args.max_steps or env.spec.max_episode_steps
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        for episode in range(args.episodes):
            obs = env.reset()
            start = np.asarray(obs[:2]).copy()
            goal = np.asarray(env.get_target()).copy()
            src = torch.tensor(start, dtype=torch.float32).reshape(1, 2)-center
            tar = torch.tensor(goal, dtype=torch.float32).reshape(1, 2)-center
            row = {'episode': episode, 'start': start.tolist(), 'goal': goal.tolist()}
            try:
                result = FlowEditUCG_ours_maze_fix_arc_normal(flow, src, tar, T_steps=50, n_max=50,
                    normal_timestep=torch.full((50,), -2), m=args.reference_m, c=args.reference_c,
                    arc_size=args.arc_size, max_steps=args.planner_max_steps)
                path = torch.stack([q.reshape(2).detach() for q in result[1]]).numpy()+center.numpy()
                if not np.isfinite(path).all(): raise ValueError('Non-finite planner output')
            except (RuntimeError, ValueError) as exc:
                row.update(status='planning_failed', error=str(exc), **{'return':0.0},
                    normalized_score=float(env.get_normalized_score(0.0)),
                    normalized_score_100=100*float(env.get_normalized_score(0.0)), steps=0)
            else:
                metrics, executed = rollout(env, obs, path, max_steps, args.controller_gain, args.waypoint_radius)
                row.update(status='evaluated', **metrics)
                np.savez(args.out/f'episode_{episode:04d}.npz', planned_xy=path, executed_xy=executed, start=start, goal=goal)
            rows.append(row)
            summary = {'env_id':args.env_id, 'seed':args.seed, 'max_steps':max_steps,
                'reward':'sum of env.step rewards', 'score':'env.get_normalized_score(return)',
                'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                'episodes':rows, 'mean_return':float(np.mean([r['return'] for r in rows])),
                'mean_normalized_score':float(np.mean([r['normalized_score'] for r in rows])),
                'mean_normalized_score_100':float(np.mean([r['normalized_score_100'] for r in rows]))}
            (args.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
            print(json.dumps(row), flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
