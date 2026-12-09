import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

#!/usr/bin/env python3
"""Iteratively refine DualKuka Euler-EE paths.

This experiment starts from the straight-line reference path, applies the
Euler-space refinement once, then feeds the previous output path back as the
next reference path for several rounds.
"""

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import torch


from common.models import Flow_XXXL
from common.planning.curves import SineNormalTrajectoryTorch
from common.datasets.dualkuka import DualKukaDataset, DualKukaEvalDataset
from common.planning.dualkuka import FlowEditUCG_ours_maze_fix_arc_normal as FLOWEDIT_OURS_EXACT

class ArrayTrajectory:
    """Piecewise-linear trajectory wrapper with finite-difference velocity."""

    def __init__(self, points: np.ndarray):
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2:
            raise ValueError(f"Expected trajectory shape (T, D), got {points.shape}")
        if points.shape[0] < 2:
            raise ValueError("Trajectory must have at least two points")
        self.points = torch.from_numpy(points)

    def pos_vel_acc(self, x_src: torch.Tensor, x_tar: torch.Tensor, t) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del x_src, x_tar
        if torch.is_tensor(t):
            t_float = float(t.detach().cpu().item())
            device = t.device
        else:
            t_float = float(t)
            device = None
        t_float = min(max(t_float, 0.0), 1.0)
        scaled = t_float * (self.points.shape[0] - 1)
        lo = int(math.floor(scaled))
        hi = min(lo + 1, self.points.shape[0] - 1)
        alpha = scaled - lo
        pts = self.points.to(device=device) if device is not None else self.points
        pos = (1.0 - alpha) * pts[lo] + alpha * pts[hi]
        vel = (pts[hi] - pts[lo]) * (self.points.shape[0] - 1)
        acc = torch.zeros_like(vel)
        return pos, vel, acc, torch.as_tensor(t_float, device=device)

    def velocity_at_point(self, point: torch.Tensor) -> torch.Tensor:
        """Return tangent of closest reference segment to the current point."""
        pts = self.points.to(device=point.device, dtype=point.dtype)
        point = point.reshape(-1)
        seg_start = pts[:-1]
        seg_end = pts[1:]
        seg = seg_end - seg_start
        denom = torch.sum(seg * seg, dim=1).clamp_min(1e-12)
        alpha = torch.sum((point[None, :] - seg_start) * seg, dim=1) / denom
        alpha = alpha.clamp(0.0, 1.0)
        closest = seg_start + alpha[:, None] * seg
        best = int(torch.argmin(torch.sum((closest - point[None, :]) ** 2, dim=1)).detach().cpu().item())
        return seg[best] * (self.points.shape[0] - 1)


class PreviousPathVelocityTable:
    def __init__(
        self,
        paths: Dict[int, np.ndarray],
        device: torch.device,
        parameterization: str = "arc_length",
        eps: float = 1e-8,
    ):
        if parameterization not in {"arc_length", "index"}:
            raise ValueError(f"Unknown parameterization: {parameterization}")
        self.parameterization = parameterization
        self.eps = eps
        self.paths = {
            int(k): torch.from_numpy(np.asarray(v, dtype=np.float32)).to(device)
            for k, v in paths.items()
        }
        self.segment_velocities: Dict[int, torch.Tensor] = {}
        self.segment_breaks: Dict[int, torch.Tensor] = {}
        for key, pts in self.paths.items():
            if pts.ndim != 2 or pts.shape[0] < 2:
                raise ValueError(f"Expected path shape (T, D) with T>=2, got {tuple(pts.shape)}")
            seg = pts[1:] - pts[:-1]
            if parameterization == "index":
                self.segment_breaks[key] = torch.linspace(
                    0.0, 1.0, pts.shape[0], device=pts.device, dtype=pts.dtype
                )
                self.segment_velocities[key] = seg * (pts.shape[0] - 1)
                continue

            lengths = torch.linalg.norm(seg, dim=1)
            total = lengths.sum()
            if float(total.detach().cpu().item()) <= eps:
                self.segment_breaks[key] = torch.linspace(
                    0.0, 1.0, pts.shape[0], device=pts.device, dtype=pts.dtype
                )
                self.segment_velocities[key] = torch.zeros_like(seg)
                continue
            tau_steps = lengths / total
            breaks = torch.cat([torch.zeros(1, device=pts.device, dtype=pts.dtype), torch.cumsum(tau_steps, dim=0)])
            breaks[-1] = 1.0
            denom = tau_steps.clamp_min(eps).unsqueeze(1)
            self.segment_breaks[key] = breaks
            self.segment_velocities[key] = seg / denom

    def query_velocity(self, index: int, t) -> torch.Tensor:
        key = int(index)
        if torch.is_tensor(t):
            t_float = float(t.detach().cpu().item())
        else:
            t_float = float(t)
        t_float = min(max(t_float, 0.0), 1.0)
        breaks = self.segment_breaks[key]
        velocities = self.segment_velocities[key]
        if t_float >= 1.0:
            return velocities[-1].clone()
        t_tensor = torch.tensor(t_float, device=breaks.device, dtype=breaks.dtype)
        segment_idx = int(torch.searchsorted(breaks, t_tensor, right=True).detach().cpu().item()) - 1
        segment_idx = min(max(segment_idx, 0), velocities.shape[0] - 1)
        while (
            segment_idx + 1 < velocities.shape[0]
            and torch.linalg.norm(velocities[segment_idx]).detach().cpu().item() <= self.eps
        ):
            segment_idx += 1
        return velocities[segment_idx].clone()


def velocity_to_goal(current: torch.Tensor, goal: torch.Tensor, t: float) -> torch.Tensor:
    """Velocity of the straight segment from current state to final endpoint."""
    remaining = max(1.0 - float(t), 1e-6)
    return (goal - current) / remaining


def xyzrpy_to_xyzquat(ee_traj: np.ndarray) -> np.ndarray:
    import pybullet as p

    ee_traj = np.asarray(ee_traj, dtype=np.float32)
    if ee_traj.ndim != 2 or ee_traj.shape[1] != 12:
        raise ValueError(f"Expected xyz+rpy trajectory shape (T, 12), got {ee_traj.shape}")
    flat = ee_traj.reshape(-1, 2, 6)
    out = np.empty((flat.shape[0], 2, 7), dtype=np.float32)
    out[:, :, :3] = flat[:, :, :3]
    for i in range(flat.shape[0]):
        for arm_idx in range(2):
            out[i, arm_idx, 3:7] = np.asarray(
                p.getQuaternionFromEuler(flat[i, arm_idx, 3:6].tolist()),
                dtype=np.float32,
            )
    return out.reshape(-1, 14)


def load_problem_hdf5(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as f:
        problems = np.asarray(f["problems"], dtype=np.float32)
        walls = np.asarray(f["infos/wall_locations"], dtype=np.float32)
    if problems.ndim == 4:
        problems = problems.reshape(-1, problems.shape[-2], problems.shape[-1])
    if walls.ndim == 4:
        walls = walls.reshape(-1, walls.shape[-2], walls.shape[-1])
    return problems, walls


def load_joint_problems(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as f:
        key = "curated_joint_solutions" if "curated_joint_solutions" in f else "problems"
        data = np.asarray(f[key], dtype=np.float32)
    if data.ndim == 4:
        data = data.reshape(-1, data.shape[-2], data.shape[-1])
    return data


def collision_count_for_ee_traj(
    ee_traj: np.ndarray,
    wall_xyz: np.ndarray,
    wall_half_extent: float,
    initial_rest_pose: Optional[np.ndarray],
) -> Tuple[int, int, float, float, float]:
    from common.planning.kinematics import DualKukaKinematics

    ee_quat = xyzrpy_to_xyzquat(ee_traj)
    rest_pose = (
        np.zeros(14, dtype=np.float32)
        if initial_rest_pose is None
        else np.asarray(initial_rest_pose, dtype=np.float32).reshape(14)
    )
    collision_count = 0
    pos_errors = []
    orn_errors = []
    with DualKukaKinematics(wall_locations=wall_xyz, wall_half_extent=wall_half_extent, gui=False) as kin:
        for ee_pose in ee_quat:
            result = kin.ee_pose_to_joint(ee_pose, rest_pose=rest_pose)
            rest_pose = result.joint_state
            kin.set_config(rest_pose)
            if not kin.no_collision():
                collision_count += 1
            pos_errors.append(float(np.max(result.position_errors)))
            orn_errors.append(float(np.max(result.orientation_errors_rad)))
    n = int(len(ee_quat))
    return (
        int(collision_count),
        n,
        float(collision_count / n) if n else 0.0,
        float(max(pos_errors)) if pos_errors else 0.0,
        float(max(orn_errors)) if orn_errors else 0.0,
    )


def path_length(path: np.ndarray) -> float:
    path = np.asarray(path, dtype=np.float32)
    if path.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())


def endpoint_error(path: np.ndarray, problem: np.ndarray) -> float:
    return float(max(np.max(np.abs(path[0] - problem[0])), np.max(np.abs(path[-1] - problem[1]))))


def refine_once(
    flow,
    dataset,
    x_src_raw: np.ndarray,
    x_tar_raw: np.ndarray,
    reference_raw: np.ndarray,
    device: torch.device,
    norm_scale: float,
    proj_scale: float,
    arc_size: float,
    max_steps: int,
    reference_velocity_mode: str,
    use_previous_path_reference: bool,
    previous_path_parameterization: str,
) -> np.ndarray:
    x_src = torch.from_numpy(x_src_raw.astype(np.float32)).to(device)
    x_tar = torch.from_numpy(x_tar_raw.astype(np.float32)).to(device)
    data_min = dataset.min.to(device)
    data_range = (dataset.max - dataset.min + dataset.eps).to(device)
    x_src_norm = (x_src - data_min) / data_range
    x_tar_norm = (x_tar - data_min) / data_range
    x_src_norm = x_src_norm.clamp(0.0, 1.0)
    x_tar_norm = x_tar_norm.clamp(0.0, 1.0)
    reference_path = None
    if use_previous_path_reference:
        ref_norm = (reference_raw.astype(np.float32) - dataset.min.numpy()) / (
            dataset.max.numpy() - dataset.min.numpy() + dataset.eps
        )
        ref_norm[0] = x_src_norm.detach().cpu().numpy()
        ref_norm[-1] = x_tar_norm.detach().cpu().numpy()
        table = PreviousPathVelocityTable(
            {0: ref_norm},
            device=device,
            parameterization=previous_path_parameterization,
        )
        FLOWEDIT_OURS_EXACT.__globals__["slerp_table"] = table
        reference_path = [
            SineNormalTrajectoryTorch(m=0, c=0, time_warp=True, decay_p=2.0),
            0,
            torch.ones_like(data_range),
        ]

    normal_timestep = torch.tensor([-2 for _ in range(50)], device=device)
    FLOWEDIT_OURS_EXACT.__globals__["arc_size_override"] = arc_size
    _, intermediate_states, _, _, _, _, _ = FLOWEDIT_OURS_EXACT(
        flow,
        x_src_norm,
        x_tar_norm,
        n_max=50,
        T_steps=50,
        n_avg=1,
        normal_timestep=normal_timestep,
        proj_scale=proj_scale,
        norm_scale=norm_scale,
        reference_path=reference_path,
        max_steps=max_steps,
    )

    states = torch.stack(intermediate_states)
    raw = states * data_range + data_min
    raw_np = raw.detach().cpu().numpy().astype(np.float32)
    return raw_np


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-hdf5", type=Path, required=True)
    parser.add_argument("--eval-hdf5", type=Path, required=True)
    parser.add_argument("--joint-hdf5", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/dualkuka"))
    parser.add_argument(
        "--initial-path-dir",
        type=Path,
        default=None,
        help="Optional folder of existing paths to use as the input reference instead of the straight line.",
    )
    parser.add_argument(
        "--initial-path-pattern",
        default="ours_iter1_{problem_idx}.npy",
        help="Filename pattern inside --initial-path-dir. It may use {problem_idx}.",
    )
    parser.add_argument(
        "--initial-label",
        default="initial",
        help="Kind label for the loaded initial paths in the summary.",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--num-problems", type=int, default=3)
    parser.add_argument("--num-refinements", type=int, default=5)
    parser.add_argument("--num-ref-points", type=int, default=51)
    parser.add_argument("--norm-scale", type=float, default=-30.0)
    parser.add_argument("--proj-scale", type=float, default=0.8)
    parser.add_argument("--arc-size", type=float, default=0.02)
    parser.add_argument(
        "--reference-velocity-mode",
        choices=("time",),
        default="time",
        help=(
            "Use the reference tangent at the same path parameter t."
        ),
    )
    parser.add_argument(
        "--previous-path-parameterization",
        choices=("arc_length", "index"),
        default="arc_length",
        help="How to parameterize loaded previous paths when using them as the reference velocity table.",
    )
    parser.add_argument("--wall-half-extent", type=float, default=0.14)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-collision", action="store_true")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Write only summary JSON/CSV and skip per-problem trajectory .npy files.",
    )
    parser.add_argument(
        "--require-nonincreasing-collision",
        action="store_true",
        help="Accept a refined path only if both collision count and collision ratio do not increase.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    device = torch.device(args.device)
    dataset = DualKukaDataset.from_hdf5(str(args.train_hdf5), dim=12)
    eval_dataset = DualKukaEvalDataset.from_hdf5(str(args.eval_hdf5), dim=12)
    problems, walls = load_problem_hdf5(args.eval_hdf5)
    joint_problems = load_joint_problems(args.joint_hdf5)

    flow = Flow_XXXL(dim=12, h=1024).to(device)
    state = torch.load(str(args.checkpoint), map_location=device, weights_only=True)
    flow.load_state_dict(state)
    flow.eval()

    rows: List[Dict[str, object]] = []
    metadata = {
        "train_hdf5": str(args.train_hdf5),
        "eval_hdf5": str(args.eval_hdf5),
        "joint_hdf5": str(args.joint_hdf5),
        "checkpoint": str(args.checkpoint),
        "start_index": args.start_index,
        "num_problems": args.num_problems,
        "num_refinements": args.num_refinements,
        "initial_path_dir": str(args.initial_path_dir) if args.initial_path_dir else None,
        "initial_path_pattern": args.initial_path_pattern,
        "initial_label": args.initial_label,
        "norm_scale": args.norm_scale,
        "proj_scale": args.proj_scale,
        "arc_size": args.arc_size,
        "reference_velocity_mode": args.reference_velocity_mode,
        "previous_path_parameterization": args.previous_path_parameterization,
        "endpoint_constraint": "unconstrained_output; report endpoint_linf_error",
        "require_nonincreasing_collision": args.require_nonincreasing_collision,
        "wall_half_extent": args.wall_half_extent,
        "seed": args.seed,
        "device": str(device),
    }

    for problem_idx in range(args.start_index, args.start_index + args.num_problems):
        problem_start_time = time.perf_counter()
        problem = eval_dataset[problem_idx].numpy()
        raw_problem = problems[problem_idx]
        ref = np.linspace(problem[0], problem[1], args.num_ref_points, dtype=np.float32)
        if not args.summary_only:
            np.save(args.out_dir / f"ref_{problem_idx}.npy", ref)
        if args.initial_path_dir is None:
            prev = ref
            initial_kind = "ref"
            initial_file = f"ref_{problem_idx}.npy"
        else:
            initial_path = args.initial_path_dir / args.initial_path_pattern.format(problem_idx=problem_idx)
            prev = np.load(initial_path).astype(np.float32, copy=False)
            initial_kind = args.initial_label
            initial_file = initial_path.name
            if not args.summary_only:
                np.save(args.out_dir / f"{args.initial_label}_{problem_idx}.npy", prev)

        candidates = [(initial_kind, 0, prev, initial_file)]
        accepted_by_refinement = {0: True}
        if args.require_nonincreasing_collision and args.skip_collision:
            raise ValueError("--require-nonincreasing-collision cannot be used with --skip-collision")
        current_collision_count: Optional[int] = None
        current_collision_ratio: Optional[float] = None
        if args.require_nonincreasing_collision:
            current_collision_count, _, current_collision_ratio, _, _ = collision_count_for_ee_traj(
                ref,
                wall_xyz=walls[problem_idx],
                wall_half_extent=args.wall_half_extent,
                initial_rest_pose=joint_problems[problem_idx, 0],
            )
        for refinement_idx in range(1, args.num_refinements + 1):
            print(f"problem {problem_idx}: refinement {refinement_idx}", flush=True)
            refine_start_time = time.perf_counter()
            candidate = refine_once(
                flow=flow,
                dataset=dataset,
                x_src_raw=problem[0],
                x_tar_raw=problem[1],
                reference_raw=prev,
                device=device,
                norm_scale=args.norm_scale,
                proj_scale=args.proj_scale,
                arc_size=args.arc_size,
                max_steps=args.max_steps,
                reference_velocity_mode=args.reference_velocity_mode,
                use_previous_path_reference=(args.initial_path_dir is not None or refinement_idx > 1),
                previous_path_parameterization=args.previous_path_parameterization,
            )
            refine_elapsed_s = time.perf_counter() - refine_start_time
            refined = candidate
            accepted = True
            monotonic_collision_elapsed_s = 0.0
            if args.require_nonincreasing_collision:
                monotonic_collision_start_time = time.perf_counter()
                cand_count, _, cand_ratio, _, _ = collision_count_for_ee_traj(
                    candidate,
                    wall_xyz=walls[problem_idx],
                    wall_half_extent=args.wall_half_extent,
                    initial_rest_pose=joint_problems[problem_idx, 0],
                )
                monotonic_collision_elapsed_s = time.perf_counter() - monotonic_collision_start_time
                assert current_collision_count is not None
                assert current_collision_ratio is not None
                accepted = (
                    cand_count <= current_collision_count
                    and cand_ratio <= current_collision_ratio + 1e-12
                )
                if accepted:
                    current_collision_count = cand_count
                    current_collision_ratio = cand_ratio
                    print(
                        "  accepted: "
                        f"collision_count={cand_count}, collision_ratio={cand_ratio:.6f}",
                        flush=True,
                    )
                else:
                    if not args.summary_only:
                        np.save(args.out_dir / f"candidate_iter{refinement_idx}_{problem_idx}.npy", candidate)
                    refined = prev.copy()
                    print(
                        "  rejected: "
                        f"candidate collision_count={cand_count}, collision_ratio={cand_ratio:.6f}; "
                        f"keeping collision_count={current_collision_count}, "
                        f"collision_ratio={current_collision_ratio:.6f}",
                        flush=True,
                    )
            if not args.summary_only:
                np.save(args.out_dir / f"ours_iter{refinement_idx}_{problem_idx}.npy", refined)
            candidates.append(("ours", refinement_idx, refined, f"ours_iter{refinement_idx}_{problem_idx}.npy"))
            accepted_by_refinement[refinement_idx] = accepted
            accepted_by_refinement[f"{refinement_idx}_refine_elapsed_s"] = refine_elapsed_s
            accepted_by_refinement[f"{refinement_idx}_monotonic_collision_elapsed_s"] = monotonic_collision_elapsed_s
            prev = refined

        for kind, refinement_idx, traj, file_name in candidates:
            row: Dict[str, object] = {
                "problem_index": problem_idx,
                "kind": kind,
                "refinement": refinement_idx,
                "file": file_name,
                "num_points": int(len(traj)),
                "path_length": path_length(traj),
                "endpoint_linf_error": endpoint_error(traj, raw_problem),
                "accepted": accepted_by_refinement.get(refinement_idx, True),
            }
            if kind == "ours":
                row["refine_elapsed_s"] = accepted_by_refinement.get(f"{refinement_idx}_refine_elapsed_s")
                row["monotonic_collision_elapsed_s"] = accepted_by_refinement.get(
                    f"{refinement_idx}_monotonic_collision_elapsed_s"
                )
            if not args.skip_collision:
                validation_start_time = time.perf_counter()
                c_count, c_total, c_ratio, ik_pos, ik_orn = collision_count_for_ee_traj(
                    traj,
                    wall_xyz=walls[problem_idx],
                    wall_half_extent=args.wall_half_extent,
                    initial_rest_pose=joint_problems[problem_idx, 0],
                )
                validation_elapsed_s = time.perf_counter() - validation_start_time
                row.update(
                    {
                        "collision_count": c_count,
                        "collision_total": c_total,
                        "collision_ratio": c_ratio,
                        "ik_max_position_error": ik_pos,
                        "ik_max_orientation_error_rad": ik_orn,
                        "validation_elapsed_s": validation_elapsed_s,
                    }
                )
            row["problem_elapsed_s_so_far"] = time.perf_counter() - problem_start_time
            rows.append(row)

    summary = {"metadata": metadata, "rows": rows}
    with (args.out_dir / "iterative_refine_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    fieldnames = sorted({key for row in rows for key in row.keys()})
    with (args.out_dir / "iterative_refine_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"saved outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
