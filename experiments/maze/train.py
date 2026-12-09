import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from types import SimpleNamespace
from torch import Tensor, nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from common.datasets.maze import Maze2dOfflineRLDataset
from common.models import Flow_L


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-id", required=True, choices=["maze2d-medium-v1", "maze2d-large-v1"])
    parser.add_argument("--lr", required=True, type=float)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--epochs", default=1000, type=int)
    parser.add_argument("--batch-size", default=512, type=int)
    parser.add_argument("--save-every", default=100, type=int)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        device = "cuda:0"
        print("Using gpu")
    else:
        device = "cpu"
        print("Using cpu.")

    cfg = SimpleNamespace(env_id=args.env_id, gamma=1.0, episode_len=1)

    dataset = Maze2dOfflineRLDataset(cfg)

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    flow = Flow_L(dim=2).to(device)
    optimizer = torch.optim.Adam(flow.parameters(), args.lr)
    loss_fn = nn.MSELoss()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint_path(epoch: int) -> Path:
        return out.with_name(f"{out.stem}_epoch_{epoch}{out.suffix}")

    for ep in tqdm(range(args.epochs)):
        for i, batch in enumerate(dataloader):
            observation = batch[0].squeeze(1).to(device).to(torch.float32)

            x_1 = Tensor(observation).squeeze(1)
            x_0 = torch.randn_like(x_1).to(device)
            t = torch.rand(len(x_1), 1).to(device)
            x_t = (1 - t) * x_0 + t * x_1
            dx_t = x_1 - x_0

            optimizer.zero_grad()
            loss = loss_fn(flow(t=t, x_t=x_t, c=None), dx_t)
            loss.backward()
            optimizer.step()

            if i % 100 == 0:
                print(f"epoch={ep} batch={i} loss={loss.item()}")

        epoch = ep + 1
        if args.save_every > 0 and epoch % args.save_every == 0 and epoch < args.epochs:
            ckpt = checkpoint_path(epoch)
            torch.save(flow.state_dict(), ckpt)
            print(f"saved checkpoint: {ckpt}")

    torch.save(flow.state_dict(), out)
    print(f"saved final checkpoint: {out}")


if __name__ == "__main__":
    main()
