import torch
from torch.utils.data import Dataset
import numpy as np

class JointStateDataset6D(Dataset):
    def __init__(self, data, eps: float = 1e-6):
        """
        data: list[np.ndarray] or np.ndarray of shape (N, 8)
        """
        # Stack if needed
        if isinstance(data, list):
            data = np.stack(data, axis=0)

        assert data.shape[1] >= 6, f"Expected at least 6 dims, got {data.shape}"

        # Keep only first 6 dims
        data6 = data[:, :6]

        # Compute per-dimension min / max
        self.min = torch.from_numpy(data6.min(axis=0)).float()
        self.max = torch.from_numpy(data6.max(axis=0)).float()
        self.eps = eps

        # Min-max normalization: [0, 1]
        data6 = (data6 - self.min.numpy()) / (self.max.numpy() - self.min.numpy() + eps)

        self.data = torch.from_numpy(data6).float()

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, idx):
        return self.data[idx]
