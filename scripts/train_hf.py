
"""Train HF refinement with frozen pretrained LF surrogate."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hf_reservoir_dataset import HFReservoirDataset, GRIDS
from hf_surrogate_model import HFSurrogate


ROOT = Path(__file__).resolve().parent.parent


def paths(output_dir, grid, count):

    # Preserve original HF60 filenames
    if grid == "hf60":
        stem = f"hf_transfer_{count}seeds"
    else:
        stem = f"{grid}_transfer_{count}seeds"

    return (
        output_dir / f"{stem}_best.pt",
        output_dir / f"{stem}_checkpoint.pt",
        output_dir / f"{stem}_history.csv",
    )


def run_epoch(
    model,
    dataset,
    optimizer,
    device,
    training,
    chunk_size,
):

    model.train(training)
    model.lf_model.eval()

    total = 0.0
    steps = 0

    for i in range(len(dataset)):

        geology, target_p, target_s = dataset[i]

        geology = geology.unsqueeze(0).to(device)

        # LF model is frozen
        with torch.no_grad():

            lf_input = model.prepare_lf_input(geology)

            lf_p, lf_s = model.lf_model(lf_input)

        n_times = lf_p.shape[1]

        for start in range(0, n_times, chunk_size):

            end = min(start + chunk_size, n_times)

            with torch.set_grad_enabled(training):

                losses = []

                for t in range(start, end):

                    coarse = torch.stack(
                        [lf_p[:, t], lf_s[:, t]],
                        dim=1,
                    )

                    prediction = model.predict_step(
                        geology,
                        coarse,
                    )

                    target = torch.stack(
                        [
                            target_p[t],
                            target_s[t],
                        ],
                        dim=0,
                    ).unsqueeze(0).to(device)

                    # Normalized pressure and SWAT MSE
                    losses.append(
                        F.mse_loss(prediction, target)
                    )

                loss = torch.stack(losses).mean()

                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()

            total += loss.item() * (end - start)
            steps += end - start

        print(
            f"  {'Train' if training else 'Val'} "
            f"realization {i + 1}/{len(dataset)}",
            flush=True,
        )

    return total / steps


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--grid",
        choices=GRIDS,
        default="hf60",
    )

    parser.add_argument("--train-count", type=int, default=10)
    parser.add_argument("--val-count", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--resume", action="store_true")

    args = parser.parse_args()

    if min(
        args.train_count,
        args.val_count,
        args.epochs,
        args.chunk_size,
        args.patience,
    ) < 1:
        parser.error(
            "Counts, epochs, chunk size and patience must be positive"
        )

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print(
        f"Grid: {args.grid} | Device: {device}",
        flush=True,
    )

    # Load reproducible data split
    with np.load(ROOT / "dataset_split_1000.npz") as split:

        if (
            args.train_count > len(split["train"])
            or args.val_count > len(split["val"])
        ):
            raise ValueError(
                "Requested more seeds than available in split"
            )

        train_seeds = split["train"][:args.train_count].copy()
        val_seeds = split["val"][:args.val_count].copy()

    train_data = HFReservoirDataset(
        train_seeds,
        grid=args.grid,
    )

    val_data = HFReservoirDataset(
        val_seeds,
        grid=args.grid,
    )

    # Initialize model
    model = HFSurrogate(n_timesteps=100).to(device)

    # Load pretrained LF model
    weights = torch.load(
        ROOT / "models/lf_1000seeds_100timesteps_10epochs.pt",
        map_location="cpu",
        weights_only=True,
    )

    model.lf_model.load_state_dict(weights)

    # Freeze LF model
    for param in model.lf_model.parameters():
        param.requires_grad = False

    optimizer = torch.optim.Adam(
        model.refinement.parameters(),
        lr=args.lr,
    )

    output_dir = ROOT / "models"
    output_dir.mkdir(exist_ok=True)

    best_path, checkpoint_path, history_path = paths(
        output_dir,
        args.grid,
        args.train_count,
    )

    # Protect existing experiments
    if not args.resume and any(
        p.exists()
        for p in (best_path, checkpoint_path, history_path)
    ):
        raise FileExistsError(
            f"Existing results: {best_path}. "
            "Use --resume if appropriate."
        )

    best_val = float("inf")
    no_improve = 0
    start_epoch = 1

    # Resume training if requested
    if args.resume:

        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)

        ckpt = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )

        model.load_state_dict(
            ckpt["model_state_dict"]
        )

        optimizer.load_state_dict(
            ckpt["optimizer_state_dict"]
        )

        best_val = float(ckpt["best_val"])
        no_improve = int(
            ckpt["epochs_without_improvement"]
        )
        start_epoch = int(ckpt["epoch"]) + 1

        print(f"Resuming epoch {start_epoch}")

    # Training
    for epoch in range(start_epoch, args.epochs + 1):

        print(
            f"\nEpoch {epoch}/{args.epochs}",
            flush=True,
        )

        train_loss = run_epoch(
            model,
            train_data,
            optimizer,
            device,
            True,
            args.chunk_size,
        )

        val_loss = run_epoch(
            model,
            val_data,
            optimizer,
            device,
            False,
            args.chunk_size,
        )

        print(
            f"Train loss: {train_loss:.6f} | "
            f"Val loss: {val_loss:.6f}",
            flush=True,
        )

        # Save history
        with history_path.open("a", newline="") as f:

            writer = csv.writer(f)

            if f.tell() == 0:
                writer.writerow(
                    ["epoch", "train_loss", "val_loss"]
                )

            writer.writerow(
                [epoch, train_loss, val_loss]
            )

        # Save best model
        if val_loss < best_val:

            best_val = val_loss
            no_improve = 0

            torch.save(
                model.state_dict(),
                best_path,
            )

            print("Saved best model.", flush=True)

        else:
            no_improve += 1

        # Save checkpoint
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val": best_val,
                "epochs_without_improvement": no_improve,
            },
            checkpoint_path,
        )

        if no_improve >= args.patience:
            print("Early stopping triggered.")
            break

    print(
        f"\nBest validation loss: {best_val:.6f}"
    )


if __name__ == "__main__":
    main()
