"""Planning kernel extracted from the research implementation."""
import torch
import numpy as np
from .curves import SineNormalTrajectoryTorch
arc_size_override = None

def FlowEditUCG_ours_maze_fix_arc_normal(flow, x_src, x_tar, T_steps: int=100, n_avg: int=1, n_min: int=0, n_max: int=66, normal_timestep: list=[-2], norm_scale: float=-10, proj_scale: float=0.8, reference_path=None, max_steps=None):
    if reference_path is not None:
        traj = reference_path[0]
    else:
        traj = SineNormalTrajectoryTorch(m=0, c=0, time_warp=True, decay_p=2.0)
    device = x_src.device
    zt_edit = x_src.clone()
    zt_edit_previous = zt_edit.clone()
    zt_edit_proj = zt_edit.clone()
    intermediate_states = []
    projs = []
    srcs = []
    tars = []
    normal_directions = []
    phis = []
    V_delta_avg = 0
    last_projection = torch.zeros_like(x_src).to(torch.float32)
    projection = torch.zeros_like(x_src).to(torch.float32)
    normal = torch.zeros_like(x_src).to(torch.float32)
    timesteps = torch.linspace(0, 1.0, T_steps + 1)
    integral_phi_list = []
    q_list = []
    q_idx = 1
    arc_size = arc_size_override if arc_size_override is not None else 0.02
    param_t = 0
    dt = arc_size
    xs_prev = zt_edit_previous.clone()
    intermediate_states.append(zt_edit)
    while abs(1.0 - param_t) > 0.001:
        if max_steps is not None and len(intermediate_states) > max_steps:
            raise RuntimeError(f"Planner exceeded {max_steps} steps")
        t_i = param_t
        dt = arc_size / (zt_edit - xs_prev).norm() * dt if (zt_edit - xs_prev).norm() > 0 else arc_size
        dt = min(dt, 1 - param_t)
        t_ip1 = param_t + dt
        V_delta_avg = 0
        normal = 0
        global_mag = 0
        for k in range(n_avg):
            fwd_noise = torch.randn_like(x_src).to(x_src.device)
            zt_src = (1 - t_i) * fwd_noise + t_i * x_src
            zt_tar = (1 - t_i) * fwd_noise + t_i * x_tar
            model_input = torch.cat([zt_src.view(1, -1), zt_tar.view(1, -1)])
            model_input_uncond = torch.cat([zt_edit.view(1, -1), zt_edit.view(1, -1)])
            model_input_uncond = model_input_uncond.clone().detach().requires_grad_(True)
            Vt_tar = x_tar - fwd_noise
            Vt_src = x_src - fwd_noise
            grad_E_edit_src = x_src - zt_edit
            grad_E_edit_tar = x_tar - zt_edit
            (grad_E_uncond, _) = flow(x_t=model_input_uncond, t=torch.ones((len(model_input), 1), device=model_input.device) * timesteps[-2] + (timesteps[-1] - timesteps[-2]) / 2, c=None)
            to_mag = min(grad_E_edit_src.norm(), grad_E_edit_tar.norm())
            mag = (to_mag ** 2).mean().sqrt()
            if mag > 2.3:
                mag = 10.0
            else:
                mag = torch.exp(mag)
            global_mag += 1 / n_avg * mag
            normal += 1 / n_avg * grad_E_uncond
            if reference_path is not None:
                vel = slerp_table.query_velocity(index=reference_path[1], t=param_t) / reference_path[2]
            else:
                (_, vel, _, _) = traj.pos_vel_acc(x_src, x_tar, param_t)
            vel = vel.to(grad_E_uncond.device)
            V_delta_avg += 1 / n_avg * vel
        jac_uncond = []
        for j in range(grad_E_uncond.shape[-1]):
            grad_y_i = torch.autograd.grad(grad_E_uncond[j], model_input_uncond, retain_graph=j < grad_E_uncond.shape[-1] - 1, create_graph=False)
            grad_y_i = grad_y_i[0][0]
            jac_uncond.append(grad_y_i)
        jac_uncond = torch.stack(jac_uncond)
        jac_uncond = (jac_uncond + jac_uncond.T) / 2
        (eigenvalues, eigenvectors) = torch.linalg.eig(jac_uncond)
        all_normal = []
        all_negative_ev = []
        eigenvalues = eigenvalues.real
        step_size_eigen = 0
        pos_cnt = 0
        for idx in range(eigenvalues.shape[0]):
            if eigenvalues[idx] < norm_scale:
                all_normal.append(eigenvectors[:, idx].real)
                all_negative_ev.append(eigenvalues[idx].abs())
            elif eigenvalues[idx] > 0 and eigenvalues[idx].abs() < 0.001:
                step_size_eigen += 1
            elif eigenvalues[idx] >= norm_scale and eigenvalues[idx] < 0.0:
                pass
            else:
                pos_cnt += 1
                step_size_eigen += eigenvalues[idx]
        ratio = 1.0
        if len(all_negative_ev) != 0:
            ratio = all_negative_ev[0] ** 2 / step_size_eigen ** 2
        xs_prev = zt_edit.clone()
        update_direction = zt_edit - zt_edit_previous
        dominant_flag = False
        for ni in range(len(all_normal)):
            normal = all_normal[ni]
            normal = normal / global_mag
            cos = torch.nn.functional.cosine_similarity(update_direction.squeeze(), normal, dim=0)
            last_projection = projection.clone()
            cos = torch.nn.functional.cosine_similarity(update_direction.squeeze(), normal, dim=0)
            projection = torch.sum(update_direction * normal).to(torch.float32) / torch.sum(normal * normal).to(torch.float32) * global_mag * normal.to(torch.float32)
            if update_direction.norm() < 1e-05:
                a = torch.zeros_like(projection)
            else:
                a = torch.sum(update_direction * normal).to(torch.float32) / torch.sum(update_direction * update_direction).to(torch.float32) * update_direction.to(torch.float32)
            a = a.squeeze()
            zt_edit = zt_edit.to(torch.float32)
            if t_i == 0 or t_i == 1:
                integral_phi_list.append(torch.zeros_like(projection))
            elif all_negative_ev[ni] > 1.0:
                integral_phi_list.append(projection / global_mag / ((1 - t_i) * t_i * 2) * step_size_eigen ** (1.0 / all_negative_ev[ni]) * proj_scale)
            else:
                integral_phi_list.append(projection / global_mag / ((1 - t_i) * t_i * 2) * step_size_eigen ** all_negative_ev[ni] * proj_scale)
            if all_negative_ev[ni] > 1.0:
                zt_edit = zt_edit - projection / global_mag * step_size_eigen ** (1.0 / all_negative_ev[ni]) * proj_scale
            else:
                zt_edit = zt_edit - projection / global_mag * step_size_eigen ** all_negative_ev[ni] * proj_scale
        zt_edit_previous = zt_edit.clone()
        phi = sum(integral_phi_list)
        phis.append(phi * (1 - 2 * t_i) * 2 * (t_ip1 - t_i))
        zt_edit = zt_edit - phi * (1 - 2 * t_i) * 2 * (t_ip1 - t_i)
        projs.append(zt_edit)
        zt_edit = zt_edit + (t_ip1 - t_i) * V_delta_avg
        zt_edit = zt_edit.to(V_delta_avg.dtype)
        param_t += dt
        intermediate_states.append(zt_edit)
    return (zt_edit if n_min == 0 else xt_tar, intermediate_states, srcs, tars, normal_directions, projs, phis)
