import argparse
import os

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class DualKukaDataset(Dataset):
    def __init__(self, data, dim: int = 14, eps: float = 1e-6):
        """
        data: np.ndarray or list[np.ndarray] with shape (N, D)
        Each sample is normalized independently per dimension to [0, 1].
        """
        if isinstance(data, list):
            data = np.stack(data, axis=0)

        data = np.asarray(data)
        if data.ndim != 2:
            raise ValueError(f"Expected data with shape (N, D), got {data.shape}")
        if data.shape[1] < dim:
            raise ValueError(f"Expected at least {dim} dims, got {data.shape}")

        data = data[:, :dim].astype(np.float32, copy=False)

        self.dim = dim
        self.eps = eps
        self.min = torch.from_numpy(data.min(axis=0)).float()
        self.max = torch.from_numpy(data.max(axis=0)).float()

        normalized = (data - self.min.numpy()) / (self.max.numpy() - self.min.numpy() + eps)
        self.data = torch.from_numpy(normalized).float()

    @classmethod
    def from_hdf5(cls, path: str, key: str = "observations", dim: int = 14, eps: float = 1e-6):
        with h5py.File(path, "r") as f:
            if key not in f:
                raise KeyError(f"Dataset key '{key}' not found in {path}")
            data = f[key][:]
        return cls(data=data, dim=dim, eps=eps)

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]


class DualKukaEvalDataset(Dataset):
    def __init__(self, data, dim: int = 14):
        """
        data: np.ndarray with shape (num_envs, num_problems, 2, D) or (N, 2, D)
        Each sample is one planning problem: [start, goal].
        """
        data = np.asarray(data)
        if data.ndim == 4:
            data = data.reshape(-1, data.shape[-2], data.shape[-1])
        if data.ndim != 3:
            raise ValueError(
                f"Expected data with shape (N, 2, D) or (num_envs, num_problems, 2, D), got {data.shape}"
            )
        if data.shape[1] != 2:
            raise ValueError(f"Expected each problem to have shape (2, D), got {data.shape}")
        if data.shape[2] < dim:
            raise ValueError(f"Expected at least {dim} dims, got {data.shape}")

        self.dim = dim
        self.data = torch.from_numpy(data[:, :, :dim].astype(np.float32, copy=False)).float()

    @classmethod
    def from_hdf5(cls, path: str, key: str = "problems", dim: int = 14):
        with h5py.File(path, "r") as f:
            if key not in f:
                raise KeyError(f"Dataset key '{key}' not found in {path}")
            data = f[key][:]
        return cls(data=data, dim=dim)

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]


