import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import time
import torch
from tqdm import tqdm
from torch import nn, Tensor
from easydict import EasyDict
# import dataloader
from torch.utils.data import DataLoader

# visualization
import matplotlib.pyplot as plt

from matplotlib import cm
import numpy as np
from pathlib import Path
import random

from common.models import Flow, Flow_L, Flow_XL, Flow_XXL, Flow_XXXL, Flow_XXXXL, Flow_ResXXXXL
from common.datasets.dualkuka import DualKukaDataset
import argparse


# To avoid meshgrid warning
import warnings

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument('--model', choices=['ResXXXXL', 'XXXXL', 'XXXL', 'XXL', 'XL'], default='XXL')
    parser.add_argument('--dim', type=int, default=256)
    parser.add_argument('--epoch', default=10000, type=int)
    parser.add_argument('--gamma', default=0.1, type=float)
    parser.add_argument('--step_size', default=15000, type=int)
    parser.add_argument('--optimizer', choices=['adam', 'adamw'], default='adam')
    parser.add_argument('--weight_decay', default=0.0, type=float)
    parser.add_argument('--scheduler', choices=['step', 'cosine', 'warmup_cosine'], default='step')
    parser.add_argument('--warmup_epochs', default=2000, type=int)
    parser.add_argument('--min_lr_ratio', default=0.05, type=float)
    parser.add_argument('--path', required=True)
    parser.add_argument('--type', default='xq', choices=['xq', 'euler'])
    parser.add_argument('--repr', choices=['ja', 'ee'], default='ja')
    parser.add_argument('--size', choices=['small', 'original'], default='original')
    parser.add_argument('--loss', choices=['l1', 'l2'], default='l2')
    parser.add_argument('--block_num', default=5, type=int)
    parser.add_argument('--dataset_type', default='original')
    parser.add_argument('--save_every', default=2500, type=int)
    parser.add_argument('--dense_save_start', default=20000, type=int)
    parser.add_argument('--dense_save_every', default=1000, type=int)
    parser.add_argument('--checkpoint_root', default=None, type=str)
    parser.add_argument('--seed', default=42, type=int)

    args = parser.parse_args()
    if args.type =='xq':
        input_dim = 14
    else:
        input_dim = 12
    dataset = DualKukaDataset.from_hdf5(args.path, dim=input_dim)

    
    warnings.filterwarnings("ignore", category=UserWarning, module='torch')


    if torch.cuda.is_available():
        device = 'cuda:0'
        print('Using gpu')
    else:
        device = 'cpu'
        print('Using cpu.')


    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    if args.model == 'ResXXXXL':
        flow = Flow_ResXXXXL(dim=input_dim, h=args.dim, blocks=args.block_num)
    elif args.model == 'XXXL':
        flow = Flow_XXXL(dim=input_dim, h=args.dim)
    elif args.model == 'XXL':
        flow = Flow_XXL(dim=input_dim, h=args.dim)
    elif args.model == 'XXXXL':
        flow = Flow_XXXXL(dim=input_dim, h=args.dim)
    else:
        flow = Flow_XL(dim=input_dim, h=args.dim)
    

    flow.to(device)

    if args.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(flow.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.Adam(flow.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    if args.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epoch, eta_min=args.lr * args.min_lr_ratio
        )
    elif args.scheduler == 'warmup_cosine':
        warmup_epochs = max(1, args.warmup_epochs)
        min_lr_ratio = args.min_lr_ratio

        def lr_lambda(ep):
            if ep < warmup_epochs:
                return max((ep + 1) / warmup_epochs, min_lr_ratio)
            progress = (ep - warmup_epochs) / max(1, args.epoch - warmup_epochs)
            cosine = 0.5 * (1.0 + torch.cos(torch.tensor(progress * np.pi))).item()
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    print(
        f'Using optimizer={args.optimizer} weight_decay={args.weight_decay} '
        f'scheduler={args.scheduler} step_size={args.step_size} gamma={args.gamma} '
        f'warmup_epochs={args.warmup_epochs} min_lr_ratio={args.min_lr_ratio}'
    )

    run_name = (
        f'{args.dataset_type}_{args.loss}_{args.size}_{args.type}_{args.repr}_flow_'
        f'{args.model}_{args.dim}_dualkuka_{args.lr}_gamma_{args.gamma}_'
        f'{args.batch_size}_{args.block_num}'
    )
    checkpoint_root = Path(args.checkpoint_root) if args.checkpoint_root else Path("checkpoints")
    checkpoint_dir = checkpoint_root / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print(f'Saving checkpoints to {checkpoint_dir}')


    # XL
    # 1e-4 -> 224/1000 collision
    # 1e-5 -> 367/1000
    # 1e-3 -> 356 / 1000
    # 5e-5 -> 258 / 1000, 702 / 1000, 423 / 1000, 355 / 1000, 327 / 1000, 340 / 1000, 262 / 1000, 305 / 1000, 277, 247, 265
    # 384, 1e-4 -> 203
    # 512, 1e-4 -> 188
    # 768, 1e-4 -> 123
    # 1024, 1e-4 -> 136, 8e-5 -> 128
    # 1152, 1e-4 -> 148
    
    # XXL
    # 1e-4 -> 223/1000 collision, 665 / 1000, 308, 267, 267, 218, 220, 222, 255, 258, 238
    # 1e-5 -> 318/1000 collision
    # 5e-5 -> 236/1000
    # 5e-4 -> 405/1000
    # 7e-5 -> 234, 686, 301, 304, 274, 254, 249, 239, 230, 266, 255
    # 8e-5 -> 209, 685, 308, 262, 279, 249, 252, 269, 205, 267, 215
    # 384, 1e-4 -> 182
    # 512, 1e-4 -> 140, 5e-5 -> 147, 1e-5 -> 198, 8e-5 -> 155, 0.0003 -> 791
    # 768, 1e-4 -> 117， 8e-5 -> 104
    # 1024, 8e-5 -> 94, 1e-4 -> 101, 91 (20000)
    # 1152 1e-4 -> 112, 8e-5 -> 101
    # 1280 1e-4 -> 446
    # 1408, 1e-4 -> 409
    # 
    # XXXL
    # 1024 8e-5 -> 453, 70 (15000), 88 (10000) 1e-4 -> 170 (20000), 107 (10000), 73 (15000) 145 (25000) 81（125）83 175, 80 225, 
    # 65 15000, 5e-5 gamma 1, 63 17500, 86 10000, 68 12500, 66 20000, 64 22500, 52 25000, 58 27500, 50 30000,  42 32500, 50 35000, 50 37500, 46  40000
    if args.loss == 'l2':
        loss_fn = nn.MSELoss()
    else:
        loss_fn = nn.L1Loss()

    # load dataset
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    epoch = args.epoch 

    def checkpoint_path(epoch_tag: str) -> Path:
        return checkpoint_dir / (
            f'{args.dataset_type}_{args.loss}_{args.size}_{args.type}_{args.repr}_flow_'
            f'{args.model}_{args.dim}_dualkuka_{args.lr}_{epoch_tag}_gamma_{args.gamma}_'
            f'{args.batch_size}_{args.block_num}.pth'
        )

    for ep in tqdm(range(epoch)):
        # for i, (observation, _, _) in enumerate(dataloader):
        for i, observation in enumerate(dataloader):
            observation = observation.squeeze(1).to(device).to(torch.float32)

            x_1 = observation  # use observation as target
            x_1 = Tensor(x_1).squeeze(1)


            # x_1 = augment_ucg(x_1, INJECTIVE)  # project to 3D
            x_0 = torch.randn_like(x_1).to(device)
            t = torch.rand(len(x_1), 1).to(device)
            
            x_t = (1 - t) * x_0 + t * x_1
            dx_t = x_1 - x_0

            optimizer.zero_grad()
            # i want to log loss
            loss = loss_fn(flow(t=t, x_t=x_t, c=None), dx_t)
            loss.backward()
            if i % 100 == 0:
                print(f'loss: {loss.item()}')
            # loss_fn(flow(t=t, x_t=x_t, c=None), dx_t).backward()

            optimizer.step()
        scheduler.step()
        should_save_regular = args.save_every > 0 and ep > 0 and ep % args.save_every == 0
        should_save_dense = (
            args.dense_save_every > 0
            and ep >= args.dense_save_start
            and ep % args.dense_save_every == 0
        )
        if should_save_regular or should_save_dense:
            ckpt_path = checkpoint_path(f'epoch_{ep}')
            torch.save(flow.state_dict(), ckpt_path)
            print(f'saved checkpoint: {ckpt_path}')

    final_ckpt_path = checkpoint_path(f'ep_total_{args.epoch}')
    torch.save(flow.state_dict(), final_ckpt_path)
    print(f'saved final checkpoint: {final_ckpt_path}')
