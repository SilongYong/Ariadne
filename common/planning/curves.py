import torch
from typing import Dict, Tuple

def _safe_norm(x: torch.Tensor, dim: int=-1, eps: float=1e-12) -> torch.Tensor:
    return torch.clamp(torch.linalg.norm(x, dim=dim), min=eps)

def _unit(x: torch.Tensor, dim: int=-1, eps: float=1e-12) -> torch.Tensor:
    return x / _safe_norm(x, dim=dim, eps=eps).unsqueeze(dim)

def _one_perp_unit(u: torch.Tensor, eps: float=1e-12) -> torch.Tensor:
    d = u.shape[-1]
    if d < 2:
        raise ValueError('Need dimension d>=2 for a perpendicular direction.')
    if d == 2:
        v = torch.stack((-u[..., 1], u[..., 0]), dim=-1)
        return _unit(v, dim=-1, eps=eps)
    eye = torch.eye(d, device=u.device, dtype=u.dtype)
    dots = torch.abs(u)
    idx = torch.argmin(dots, dim=-1)
    a = eye.index_select(0, idx.reshape(-1)).reshape(*idx.shape, d)
    au = torch.sum(a * u, dim=-1, keepdim=True)
    v = a - au * u
    return _unit(v, dim=-1, eps=eps)

class SineNormalTrajectoryTorch(torch.nn.Module):
    """
    gamma(t) = (1-t)p0 + t p1 + (sum_{k=1}^m alpha_k sin(k pi * phi(t))) * v

    alpha_k = (c * ||p1-p0||) / k^decay_p

    Special case:
      - if m == 0: gamma(t) is exactly the straight line (no bulge), regardless of time_warp.
    """

    def __init__(self, m: int=5, c: float=0.1, decay_p: float=1.5, time_warp: bool=False, eps: float=1e-12):
        super().__init__()
        if m < 0:
            raise ValueError('m must be >= 0.')
        self.m = int(m)
        self.c = float(c)
        self.decay_p = float(decay_p)
        self.time_warp = bool(time_warp)
        self.eps = float(eps)
        ks = torch.arange(1, self.m + 1, dtype=torch.float32)
        self.register_buffer('ks', ks, persistent=False)

    def _alpha_k(self, dp: torch.Tensor) -> torch.Tensor:
        L = _safe_norm(dp, dim=-1, eps=self.eps)
        if self.m == 0:
            return L[..., None].new_zeros((*L.shape, 0))
        ks = self.ks.to(dp.dtype)[None, :]
        alpha = (self.c * L)[..., None] / ks ** self.decay_p
        return alpha

    def _phi(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns phi(t), phi'(t), phi''(t).
        If time_warp=True and m>0:
            phi(t) = (exp(a t) - 1) / (exp(a) - 1),  a = m
        If m==0 (or time_warp=False): identity warp.
        """
        if not self.time_warp or self.m == 0:
            ones = torch.ones_like(t)
            zeros = torch.zeros_like(t)
            return (t, ones, zeros)
        t0 = torch.clamp(t, self.eps, 1.0 - self.eps)
        a = float(self.m)
        a_t = torch.as_tensor(a, device=t0.device, dtype=t0.dtype)
        ea = torch.exp(a_t)
        denom = torch.clamp(ea - 1.0, min=self.eps)
        e_at = torch.exp(a_t * t0)
        phi = (e_at - 1.0) / denom
        phi_p = a_t * e_at / denom
        phi_pp = a_t * a_t * e_at / denom
        return (phi, phi_p, phi_pp)

    def pos_vel_acc(self, p0: torch.Tensor, p1: torch.Tensor, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        p0 = torch.as_tensor(p0)
        p1 = torch.as_tensor(p1)
        t = torch.as_tensor(t, device=p0.device, dtype=p0.dtype)
        if p0.shape != p1.shape:
            raise ValueError('p0 and p1 must have the same shape.')
        d = p0.shape[-1]
        if d < 2:
            raise ValueError('Need dimension d>=2.')
        batch_shape = p0.shape[:-1]
        t = t.expand(batch_shape)
        dp = p1 - p0
        u = _unit(dp, dim=-1, eps=self.eps)
        v = _one_perp_unit(u, eps=self.eps)
        if self.m == 0:
            base = (1 - t)[..., None] * p0 + t[..., None] * p1
            pos = base
            vel = dp.expand_as(pos)
            acc = torch.zeros_like(pos)
            info = {'u': u, 'v': v, 'alpha_k': torch.zeros((*batch_shape, 0), device=p0.device, dtype=p0.dtype), 'decay_p': torch.tensor(self.decay_p, device=p0.device, dtype=p0.dtype), 'time_warp': torch.tensor(float(self.time_warp), device=p0.device, dtype=p0.dtype)}
            return (pos, vel, acc, info)
        alpha_k = self._alpha_k(dp)
        ks = self.ks.to(dtype=p0.dtype, device=p0.device)
        (phi, phi_p, phi_pp) = self._phi(t)
        phase = torch.pi * phi[..., None] * ks[None, :]
        s = torch.sin(phase)
        cc = torch.cos(phase)
        offset = torch.sum(alpha_k * s, dim=-1)
        phase_p = torch.pi * phi_p[..., None] * ks[None, :]
        offset_dot = torch.sum(alpha_k * cc * phase_p, dim=-1)
        phase_pp = torch.pi * phi_pp[..., None] * ks[None, :]
        offset_ddot = torch.sum(alpha_k * (-s * phase_p ** 2 + cc * phase_pp), dim=-1)
        base = (1 - t)[..., None] * p0 + t[..., None] * p1
        pos = base + offset[..., None] * v
        vel = dp + offset_dot[..., None] * v
        acc = offset_ddot[..., None] * v
        info = {'u': u, 'v': v, 'alpha_k': alpha_k, 'decay_p': torch.tensor(self.decay_p, device=p0.device, dtype=p0.dtype), 'time_warp': torch.tensor(float(self.time_warp), device=p0.device, dtype=p0.dtype)}
        return (pos, vel, acc, info)

    def forward(self, p0: torch.Tensor, p1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        (pos, _, _, _) = self.pos_vel_acc(p0, p1, t)
        return pos
