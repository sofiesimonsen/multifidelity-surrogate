
from pathlib import Path
import argparse
import random

import numpy as np
import torch
import torch.nn.functional as F

from reservoir_dataset import ReservoirDataset
from surrogate_model import LFSurrogate

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--timesteps", type=int, default=100)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--resume", action="store_true")
parser.add_argument("--init-weights", type=str, default=None)
args = parser.parse_args()

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

output = Path("models")
output.mkdir(exist_ok=True)

checkpoint_path = output / "lf_training_checkpoint.pt"
best_model_path = output / "lf_best_model.pt"

with np.load("dataset_split.npz") as split:
    train_seeds = split["train"].tolist()
    val_seeds = split["val"].tolist()
    test_seeds = split["test"].tolist()

print("Device:", device)
print("Training:", len(train_seeds))
print("Validation:", len(val_seeds))
print("Test:", len(test_seeds))
print("Timesteps:", args.timesteps)

train_dataset = ReservoirDataset(train_seeds)
val_dataset = ReservoirDataset(val_seeds)
test_dataset = ReservoirDataset(test_seeds)

model = LFSurrogate(n_timesteps=args.timesteps).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

start_epoch = 1
best_val_loss = float("inf")

if args.resume:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    if checkpoint["timesteps"] != args.timesteps:
        raise ValueError("Checkpoint timestep count does not match.")

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    start_epoch = checkpoint["epoch"] + 1
    best_val_loss = checkpoint["best_val_loss"]

    print(f"Resuming from epoch {start_epoch}")

elif args.init_weights:
    model.load_state_dict(
        torch.load(
            args.init_weights,
            map_location=device,
            weights_only=True
        )
    )
    print(f"Initialized from {args.init_weights}")


def calculate_loss(dataset, training=False):
    total_loss = 0.0

    for i in range(len(dataset)):
        x, pressure, swat = dataset[i]

        x = x.unsqueeze(0).to(device)
        pressure = pressure[:args.timesteps].unsqueeze(0).to(device)
        swat = swat[:args.timesteps].unsqueeze(0).to(device)

        if training:
            optimizer.zero_grad()

        pred_pressure, pred_swat = model(x)

        loss = (
            F.mse_loss(pred_pressure, pressure)
            + F.mse_loss(pred_swat, swat)
        )

        if training:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataset)


for epoch in range(start_epoch, args.epochs + 1):
    model.train()
    train_loss = calculate_loss(train_dataset, training=True)

    model.eval()
    with torch.no_grad():
        val_loss = calculate_loss(val_dataset)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), best_model_path)

    torch.save(
        {
            "epoch": epoch,
            "timesteps": args.timesteps,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
        },
        checkpoint_path
    )

    print(
        f"Epoch {epoch:3d}/{args.epochs} | "
        f"Train loss: {train_loss:.6f} | "
        f"Val loss: {val_loss:.6f} | "
        f"Best val: {best_val_loss:.6f}",
        flush=True
    )

print(f"\nBest validation loss: {best_val_loss:.6f}")
print("Saved checkpoint:", checkpoint_path)
print("Saved best model:", best_model_path)
