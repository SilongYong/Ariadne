import torch
import torch.nn as nn
from torch import Tensor
import math


class ResidualBlock(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(h),
            nn.SiLU(),
            nn.Linear(h, h),
            nn.SiLU(),
            nn.Linear(h, h),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x) / math.sqrt(2.0)


class Flow_ResXXXXL(nn.Module):
    def __init__(self, dim: int = 2, h: int = 256, blocks: int = 7):
        super().__init__()
        self.in_proj = nn.Linear(dim + 2, h)
        self.blocks = nn.Sequential(*[ResidualBlock(h) for _ in range(blocks)])
        self.out_norm = nn.LayerNorm(h)
        self.out = nn.Linear(h, dim)

    def forward(self, t: Tensor, c: Tensor, x_t: Tensor) -> Tensor:
        if c is None:
            c = torch.zeros((x_t.shape[0], 1)).to(x_t.device)
        x = self.in_proj(torch.cat((t, c, x_t), -1))
        x = self.blocks(x)
        return self.out(torch.nn.functional.silu(self.out_norm(x)))

    def step(self, x_t: Tensor, t_start: Tensor, t_end: Tensor, c: Tensor) -> Tensor:
        t_start = t_start.view(1, 1).expand(x_t.shape[0], 1)

        return x_t + (t_end - t_start) * self(t=t_start + (t_end - t_start) / 2, c = c, x_t= x_t + self(c = c, x_t=x_t, t=t_start) * (t_end - t_start) / 2)

class Flow(nn.Module):
    def __init__(self, dim: int = 2, h: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 2, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, dim))

    def forward(self, t: Tensor, c: Tensor, x_t: Tensor ) -> Tensor:
        if c is None:
            c = torch.zeros((x_t.shape[0], 1)).to(x_t.device)
        return self.net(torch.cat((t, c, x_t), -1))

    def step(self, x_t: Tensor, t_start: Tensor, t_end: Tensor, c: Tensor) -> Tensor:
        t_start = t_start.view(1, 1).expand(x_t.shape[0], 1)

        return x_t + (t_end - t_start) * self(t=t_start + (t_end - t_start) / 2, c = c, x_t= x_t + self(c = c, x_t=x_t, t=t_start) * (t_end - t_start) / 2)



class Flow_L(nn.Module):
    def __init__(self, dim: int = 2, h: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 2, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, dim))

    def forward(self, t: Tensor, c: Tensor, x_t: Tensor ) -> Tensor:
        if c is None:
            c = torch.zeros((x_t.shape[0], 1)).to(x_t.device)
        
        return self.net(torch.cat((t, c, x_t), -1))

    def step(self, x_t: Tensor, t_start: Tensor, t_end: Tensor, c: Tensor) -> Tensor:
        t_start = t_start.view(1, 1).expand(x_t.shape[0], 1)

        return x_t + (t_end - t_start) * self(t=t_start + (t_end - t_start) / 2, c = c, x_t= x_t + self(c = c, x_t=x_t, t=t_start) * (t_end - t_start) / 2)
    

class Flow_XL(nn.Module):
    def __init__(self, dim: int = 2, h: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 2, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, dim))

    def forward(self, t: Tensor, c: Tensor, x_t: Tensor ) -> Tensor:
        if c is None:
            c = torch.zeros((x_t.shape[0], 1)).to(x_t.device)
        
        return self.net(torch.cat((t, c, x_t), -1))

    def step(self, x_t: Tensor, t_start: Tensor, t_end: Tensor, c: Tensor) -> Tensor:
        t_start = t_start.view(1, 1).expand(x_t.shape[0], 1)

        return x_t + (t_end - t_start) * self(t=t_start + (t_end - t_start) / 2, c = c, x_t= x_t + self(c = c, x_t=x_t, t=t_start) * (t_end - t_start) / 2)



class Flow_XXL(nn.Module):
    def __init__(self, dim: int = 2, h: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 2, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, dim))

    def forward(self, t: Tensor, c: Tensor, x_t: Tensor ) -> Tensor:
        if c is None:
            c = torch.zeros((x_t.shape[0], 1)).to(x_t.device)
        
        return self.net(torch.cat((t, c, x_t), -1))

    def step(self, x_t: Tensor, t_start: Tensor, t_end: Tensor, c: Tensor) -> Tensor:
        t_start = t_start.view(1, 1).expand(x_t.shape[0], 1)

        return x_t + (t_end - t_start) * self(t=t_start + (t_end - t_start) / 2, c = c, x_t= x_t + self(c = c, x_t=x_t, t=t_start) * (t_end - t_start) / 2)



class Flow_XXXL(nn.Module):
    def __init__(self, dim: int = 2, h: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 2, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, dim))

    def forward(self, t: Tensor, c: Tensor, x_t: Tensor ) -> Tensor:
        if c is None:
            c = torch.zeros((x_t.shape[0], 1)).to(x_t.device)
        
        return self.net(torch.cat((t, c, x_t), -1))

    def step(self, x_t: Tensor, t_start: Tensor, t_end: Tensor, c: Tensor) -> Tensor:
        t_start = t_start.view(1, 1).expand(x_t.shape[0], 1)

        return x_t + (t_end - t_start) * self(t=t_start + (t_end - t_start) / 2, c = c, x_t= x_t + self(c = c, x_t=x_t, t=t_start) * (t_end - t_start) / 2)
    

class Flow_XXXXL(nn.Module):
    def __init__(self, dim: int = 2, h: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 2, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, h), nn.ELU(),
            nn.Linear(h, dim))

    def forward(self, t: Tensor, c: Tensor, x_t: Tensor ) -> Tensor:
        if c is None:
            c = torch.zeros((x_t.shape[0], 1)).to(x_t.device)
        
        return self.net(torch.cat((t, c, x_t), -1))

    def step(self, x_t: Tensor, t_start: Tensor, t_end: Tensor, c: Tensor) -> Tensor:
        t_start = t_start.view(1, 1).expand(x_t.shape[0], 1)

        return x_t + (t_end - t_start) * self(t=t_start + (t_end - t_start) / 2, c = c, x_t= x_t + self(c = c, x_t=x_t, t=t_start) * (t_end - t_start) / 2)
