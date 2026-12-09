import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

"""Train the original six-joint YAM flow on feasible states."""
import argparse
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import trange
from common.models import Flow_L
from common.datasets.robot import JointStateDataset6D


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=10000)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    torch.manual_seed(args.seed)
    data = JointStateDataset6D(np.load(args.data))
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True)
    flow = Flow_L(dim=6).to(args.device)
    opt = torch.optim.Adam(flow.parameters(), lr=args.lr)
    for _ in trange(args.epochs):
        for x1 in loader:
            x1 = x1.to(args.device)
            x0 = torch.randn_like(x1)
            t = torch.rand(len(x1), 1, device=args.device)
            loss = torch.nn.functional.mse_loss(flow(t=t, x_t=(1-t)*x0+t*x1, c=None), x1-x0)
            opt.zero_grad()
            loss.backward()
            opt.step()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(flow.state_dict(), args.out)


if __name__ == '__main__':
    main()
