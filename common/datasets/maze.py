import numpy as np
import torch
import os
import h5py
try:
    from omegaconf import DictConfig
except Exception:
    DictConfig = object
import matplotlib.pyplot as plt
from tqdm import tqdm


def convert_maze_string_to_grid(maze_string):
    lines = maze_string.split("\\")
    grid = [line[1:-1] for line in lines]
    return grid[1:-1]


MAZE2D_HDF5 = {
    "maze2d-medium-v1": {
        "filename": "medium_train.hdf5",
        "maze": (
            "########\\"
            "#OO##OO#\\"
            "#OO#OOO#\\"
            "##OOO###\\"
            "#OO#OOO#\\"
            "#O#OO#O#\\"
            "#OOO#OG#\\"
            "########"
        ),
    },
    "maze2d-large-v1": {
        "filename": "large_train.hdf5",
        "maze": (
            "############\\"
            "#OOOO#OOOOO#\\"
            "#O##O#O#O#O#\\"
            "#OOOOOO#OOO#\\"
            "#O####O###O#\\"
            "#OO#O#OOOOO#\\"
            "##O#O#O#O###\\"
            "#OO#OOO#OGO#\\"
            "############"
        ),
    },
}


class LocalMaze2DEnv:
    def __init__(self, env_id):
        spec = MAZE2D_HDF5[env_id]
        self.env_id = env_id
        self.str_maze_spec = spec["maze"]
        self.dataset_path = os.path.join(
            os.environ.get("D4RL_DATASET_DIR", os.path.expanduser("~/.d4rl/datasets")),
            spec["filename"],
        )

    def get_dataset(self):
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"missing maze2d dataset: {self.dataset_path}")
        dataset = {}
        with h5py.File(self.dataset_path, "r") as f:
            for key in ["observations", "actions", "rewards", "terminals", "timeouts"]:
                dataset[key] = f[key][:]
        return dataset


def load_maze2d_env(env_id):
    if env_id in MAZE2D_HDF5:
        return LocalMaze2DEnv(env_id)
    import gym
    import d4rl

    return gym.make(env_id)

class Maze2dOfflineTrajRLDataset(torch.utils.data.Dataset):
    def __init__(self, cfg: DictConfig, split: str = "training"):
        super().__init__()
        self.cfg = cfg

        self.dataset = load_maze2d_env(cfg.env_id).get_dataset()
        self.gamma = cfg.gamma
        self.n_frames = cfg.episode_len
        self.total_steps = len(self.dataset["observations"])
        self.dataset["values"] = self.compute_value(self.dataset["rewards"]) * (1 - self.gamma) * 4 - 1

    def compute_value(self, reward):
        # numerical stable way to compute value
        value = np.copy(reward)
        for i in range(len(reward) - 2, -1, -1):
            value[i] += self.gamma * value[i + 1]
        return value

    def __len__(self):
        return self.total_steps - self.n_frames + 1

    def __getitem__(self, idx):
        observation = torch.from_numpy(self.dataset["observations"][idx : idx + self.n_frames]).float()
        action = torch.from_numpy(self.dataset["actions"][idx : idx + self.n_frames]).float()
        reward = torch.from_numpy(self.dataset["rewards"][idx : idx + self.n_frames]).float()
        value = torch.from_numpy(self.dataset["values"][idx : idx + self.n_frames]).float()

        done = np.zeros(self.n_frames, dtype=bool)
        done[-1] = True
        nonterminal = torch.from_numpy(~done)

        goal = torch.zeros((self.n_frames, 0))

        return observation, action, reward, nonterminal





class Maze2dOfflineRLDataset(torch.utils.data.Dataset):
    def __init__(self, cfg: DictConfig, split: str = "training"):
        super().__init__()
        self.cfg = cfg

        self.dataset = load_maze2d_env(cfg.env_id).get_dataset()
        self.gamma = cfg.gamma
        self.n_frames = cfg.episode_len
        self.total_steps = len(self.dataset["observations"])
        self.dataset["values"] = self.compute_value(self.dataset["rewards"]) * (1 - self.gamma) * 4 - 1
        self.center = torch.from_numpy((self.dataset['observations'][:, :2].max(axis=0) + self.dataset['observations'][:, :2].min(axis=0)) / 2.0).unsqueeze(0)
        print(self.total_steps, "total steps in dataset")
    def compute_value(self, reward):
        # numerical stable way to compute value
        value = np.copy(reward)
        for i in range(len(reward) - 2, -1, -1):
            value[i] += self.gamma * value[i + 1]
        return value

    def __len__(self):
        return 100000# int(self.total_steps / 2)# - self.n_frames + 1

    def __getitem__(self, idx):
        # observation = torch.from_numpy(self.dataset["observations"][idx : idx + self.n_frames]).float()
        # action = torch.from_numpy(self.dataset["actions"][idx : idx + self.n_frames]).float()
        # reward = torch.from_numpy(self.dataset["rewards"][idx : idx + self.n_frames]).float()
        # value = torch.from_numpy(self.dataset["values"][idx : idx + self.n_frames]).float()


        # done = np.zeros(self.n_frames, dtype=bool)
        # done[-1] = True
        # nonterminal = torch.from_numpy(~done)

        # goal = torch.zeros((self.n_frames, 0))
        observation = torch.from_numpy(self.dataset["observations"][idx:idx+1]).float()
        action = torch.from_numpy(self.dataset["actions"][idx:idx+1]).float()
        reward = torch.from_numpy(self.dataset["rewards"][idx:idx+1]).float()
        value = torch.from_numpy(self.dataset["values"][idx:idx+1]).float()
        # normalize observation to be centered at (0,0)
        # return observation, action, reward, nonterminal

        return observation[:, :2] - self.center.unsqueeze(0), action, reward





class Maze2dConditionalOfflineRLDataset(torch.utils.data.Dataset):
    def __init__(self, cfg: DictConfig, split: str = "training"):
        super().__init__()
        self.cfg = cfg

        self.dataset = load_maze2d_env(cfg.env_id).get_dataset()
        self.gamma = cfg.gamma
        self.n_frames = cfg.episode_len
        self.total_steps = len(self.dataset["observations"])
        self.dataset["values"] = self.compute_value(self.dataset["rewards"]) * (1 - self.gamma) * 4 - 1
        self.center = torch.from_numpy((self.dataset['observations'][:, :2].max(axis=0) + self.dataset['observations'][:, :2].min(axis=0)) / 2.0).unsqueeze(0)
        print(self.total_steps, "total steps in dataset")
        self.label = torch.tensor([2] * self.total_steps)
        self.label[:30] = 0
        self.label[585:615] = 1
    def compute_value(self, reward):
        # numerical stable way to compute value
        value = np.copy(reward)
        for i in range(len(reward) - 2, -1, -1):
            value[i] += self.gamma * value[i + 1]
        return value

    def __len__(self):
        if self.cfg.env_id == "maze2d-umaze-v1":
            return 50000# int(self.total_steps / 2)# - self.n_frames + 1
        elif self.cfg.env_id == "maze2d-medium-v1":
            return 100000# int(self.total_steps / 2)# - self.n_frames + 1
        elif self.cfg.env_id == "maze2d-large-v1":
            return 200000# int(self.total_steps / 2)# - self.n_frames + 1

    def __getitem__(self, idx):
        # observation = torch.from_numpy(self.dataset["observations"][idx : idx + self.n_frames]).float()
        # action = torch.from_numpy(self.dataset["actions"][idx : idx + self.n_frames]).float()
        # reward = torch.from_numpy(self.dataset["rewards"][idx : idx + self.n_frames]).float()
        # value = torch.from_numpy(self.dataset["values"][idx : idx + self.n_frames]).float()


        # done = np.zeros(self.n_frames, dtype=bool)
        # done[-1] = True
        # nonterminal = torch.from_numpy(~done)

        # goal = torch.zeros((self.n_frames, 0))
        observation = torch.from_numpy(self.dataset["observations"][idx:idx+1]).float()
        action = torch.from_numpy(self.dataset["actions"][idx:idx+1]).float()
        reward = torch.from_numpy(self.dataset["rewards"][idx:idx+1]).float()
        value = torch.from_numpy(self.dataset["values"][idx:idx+1]).float()
        # normalize observation to be centered at (0,0)
        # return observation, action, reward, nonterminal

        # i want to return label for the observations, specifically, the idx from 0 to 200 is label 0, 500 to 700 is label 1, and the rest is label 2

        return observation[:, :2] - self.center.unsqueeze(0), action, reward, self.label[idx:idx+1]




