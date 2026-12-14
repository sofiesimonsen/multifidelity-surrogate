"""Train the existing HFSurrogate architecture from scratch on HF data only.

Run from the multigrid project root, with this file in scripts/.
No LF pretrained weights or transfer checkpoints are loaded.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hf_reservoir_dataset import HFReservoirDataset, GRIDS
from hf_surrogate_model import HFSurrogate

ROOT = Path(__file__).resolve().parent.parent


def run_epoch(model, dataset, optimizer, device, training, chunk_size):
    model.train(training)
    total_loss = 0.0
    total_steps = 0
    for i in range(len(dataset)):
        geology, target_p, target_s = dataset[i]
        geology = geology.unsqueeze(0).to(device)
        n_times = target_p.shape[0]
        hidden = None
        cell = None

        for start in range(0, n_times, chunk_size):
            end = min(start + chunk_size, n_times)
            # Truncate recurrent gradients between chunks.
            if hidden is not None:
                hidden = hidden.detach()
                cell = cell.detach()

            with torch.set_grad_enabled(training):
                # Recompute encoder features per chunk: the encoder is trainable.
                lf = model.lf_model
                lf_input = model.prepare_lf_input(geology)
                features = lf.encoder2(
                    torch.relu(lf.downsample(lf.encoder1(lf_input)))
                )
                if tuple(features.shape[-3:]) != (5, 20, 20):
                    raise ValueError(f"Unexpected feature shape: {features.shape}")
                if hidden is None:
                    b, _, d, h, w = features.shape
                    hidden = features.new_zeros((b, 32, d, h, w))
                    cell = torch.zeros_like(hidden)

                losses = []
                for t in range(start, end):
                    hidden, cell = lf.convlstm(features, hidden, cell)
                    coarse = torch.cat(
                        [lf.pressure_head(hidden), lf.swat_head(hidden)], dim=1
                    )
                    prediction = model.predict_step(geology, coarse)
                    target = torch.stack(
                        [target_p[t], target_s[t]], dim=0
                    ).unsqueeze(0).to(device)
                    losses.append(F.mse_loss(prediction, target))
                loss = torch.stack(losses).mean()
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=1.0,
                    )
                    optimizer.step()

            total_loss += loss.item() * (end - start)
            total_steps += end - start
        print(f"  {'Train' if training else 'Val'} realization {i+1}/{len(dataset)}", flush=True)
    return total_loss / total_steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--grid', choices=GRIDS, default='hf60')
    parser.add_argument('--train-count', type=int, default=10)
    parser.add_argument('--val-count', type=int, default=20)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--chunk-size', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.train_count, args.val_count, args.epochs, args.chunk_size, args.patience) < 1:
        parser.error('Counts, epochs, chunk size, and patience must be positive')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'Grid: {args.grid} | Device: {device} | HF-only (scratch)', flush=True)

    with np.load(ROOT / 'dataset_split_1000.npz') as split:
        train_seeds = split['train'][:args.train_count].copy()
        val_seeds = split['val'][:args.val_count].copy()
        if len(train_seeds) != args.train_count or len(val_seeds) != args.val_count:
            raise ValueError('Not enough seeds in split')
    train_data = HFReservoirDataset(train_seeds, grid=args.grid)
    val_data = HFReservoirDataset(val_seeds, grid=args.grid)

    model = HFSurrogate(n_timesteps=100).to(device)
    # Do NOT load LF weights or freeze any part of the model.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    out_dir = ROOT / 'models'
    out_dir.mkdir(exist_ok=True)
    stem = f'{args.grid}_only_{args.train_count}seeds'
    best_path = out_dir / f'{stem}_best.pt'
    history_path = out_dir / f'{stem}_history.csv'
    if best_path.exists() or history_path.exists():
        raise FileExistsError(f'HF-only results already exist for {stem}; choose a new run name')

    best_val = float('inf')
    no_improve = 0
    with history_path.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'val_loss'])
        for epoch in range(1, args.epochs + 1):
            print(f'\nEpoch {epoch}/{args.epochs}', flush=True)
            train_loss = run_epoch(model, train_data, optimizer, device, True, args.chunk_size)
            val_loss = run_epoch(model, val_data, optimizer, device, False, args.chunk_size)
            writer.writerow([epoch, train_loss, val_loss])
            f.flush()
            print(f'Train loss: {train_loss:.6f} | Val loss: {val_loss:.6f}', flush=True)
            if val_loss < best_val:
                best_val = val_loss
                no_improve = 0
                torch.save(model.state_dict(), best_path)
                print('Saved best HF-only model.', flush=True)
            else:
                no_improve += 1
            if no_improve >= args.patience:
                print('Early stopping triggered.')
                break
    print(f'Best validation loss: {best_val:.6f}')


if __name__ == '__main__':
    main()
