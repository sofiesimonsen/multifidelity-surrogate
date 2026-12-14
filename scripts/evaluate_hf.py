
"""Evaluate LF baseline, HF refinement and HF fine-tuning.

Examples:
    python scripts/evaluate_hf.py --grid hf80 --split test --count 20 --train-count 100
    python scripts/evaluate_hf.py --grid hf60 --split test --count 20 --train-count 100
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


def model_path(grid, train_count, stage):
    # Preserve original HF60 filenames
    if grid == "hf60":
        stem = f"hf_{stage}_{train_count}seeds"
    else:
        stem = f"{grid}_{stage}_{train_count}seeds"

    return ROOT / "models" / f"{stem}_best.pt"


def load_model(path, device):
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    model = HFSurrogate(n_timesteps=100).to(device)

    weights = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(weights)
    model.eval()

    return model


def update_metrics(
    results,
    name,
    prediction,
    target_p,
    target_s,
    p_std,
    s_std,
):
    # Convert normalized errors to physical units
    p_error = (prediction[0, 0] - target_p) * p_std
    s_error = (prediction[0, 1] - target_s) * s_std

    results[name]["p_abs"] += p_error.abs().sum().item()
    results[name]["p_sq"] += p_error.square().sum().item()

    results[name]["s_abs"] += s_error.abs().sum().item()
    results[name]["s_sq"] += s_error.square().sum().item()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--grid",
        choices=GRIDS,
        default="hf60",
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test",
    )

    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--train-count", type=int, default=100)

    args = parser.parse_args()

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print(f"Grid: {args.grid}")
    print(f"Device: {device}")
    print(f"Evaluation split: {args.split}")
    print(f"Evaluation realizations: {args.count}")
    print(f"HF training realizations: {args.train_count}")

    # ---------------------------------------
    # Load evaluation dataset
    # ---------------------------------------
    with np.load(ROOT / "dataset_split_1000.npz") as split:
        available_seeds = split[args.split]

        if not 1 <= args.count <= len(available_seeds):
            raise ValueError("Invalid evaluation count.")

        seeds = available_seeds[:args.count].copy()

    dataset = HFReservoirDataset(
        seeds,
        grid=args.grid,
    )

    # ---------------------------------------
    # Load trained models
    # ---------------------------------------
    transfer_path = model_path(
        args.grid,
        args.train_count,
        "transfer",
    )

    frozen_model = load_model(
        transfer_path,
        device,
    )

    finetune_path = model_path(
        args.grid,
        args.train_count,
        "finetune",
    )

    if finetune_path.exists():
        finetuned_model = load_model(
            finetune_path,
            device,
        )
    else:
        finetuned_model = None
        print(
            f"No fine-tuned model found: {finetune_path}"
        )
        print("Evaluating LF baseline and HF refinement only.")

    # ---------------------------------------
    # Normalization
    # ---------------------------------------
    with np.load(
        ROOT / "normalization_stats_1000.npz"
    ) as stats:
        p_std = float(stats["pressure_std"])
        s_std = float(stats["swat_std"])

    model_names = ["lf", "frozen"]

    if finetuned_model is not None:
        model_names.append("finetuned")

    results = {
        name: {
            "p_abs": 0.0,
            "p_sq": 0.0,
            "s_abs": 0.0,
            "s_sq": 0.0,
        }
        for name in model_names
    }

    total_elements = 0

    # ---------------------------------------
    # Evaluation
    # ---------------------------------------
    with torch.inference_mode():

        for i in range(len(dataset)):
            geology, target_p, target_s = dataset[i]

            geology = geology.unsqueeze(0).to(device)

            target_p = target_p.to(device)
            target_s = target_s.to(device)

            # Prepare LF input using the same
            # preprocessing as during HF training
            lf_input = frozen_model.prepare_lf_input(
                geology
            )

            lf_p, lf_s = frozen_model.lf_model(
                lf_input
            )

            if finetuned_model is not None:
                ft_input = finetuned_model.prepare_lf_input(
                    geology
                )

                ft_p, ft_s = finetuned_model.lf_model(
                    ft_input
                )

            # Evaluate every timestep
            for t in range(lf_p.shape[1]):

                # ----------------------------
                # LF baseline interpolated
                # ----------------------------
                lf_coarse = torch.stack(
                    [lf_p[:, t], lf_s[:, t]],
                    dim=1,
                )

                lf_upsampled = F.interpolate(
                    lf_coarse,
                    size=geology.shape[-3:],
                    mode="trilinear",
                    align_corners=False,
                )

                # ----------------------------
                # HF refinement (frozen LF)
                # ----------------------------
                frozen_prediction = frozen_model.predict_step(
                    geology,
                    lf_coarse,
                )

                predictions = {
                    "lf": lf_upsampled,
                    "frozen": frozen_prediction,
                }

                # ----------------------------
                # HF fine-tuned
                # ----------------------------
                if finetuned_model is not None:

                    ft_coarse = torch.stack(
                        [ft_p[:, t], ft_s[:, t]],
                        dim=1,
                    )

                    finetuned_prediction = (
                        finetuned_model.predict_step(
                            geology,
                            ft_coarse,
                        )
                    )

                    predictions["finetuned"] = (
                        finetuned_prediction
                    )

                # ----------------------------
                # Accumulate errors
                # ----------------------------
                for name, prediction in predictions.items():
                    update_metrics(
                        results,
                        name,
                        prediction,
                        target_p[t],
                        target_s[t],
                        p_std,
                        s_std,
                    )

                total_elements += target_p[t].numel()

            print(
                f"Evaluated {i + 1}/{len(dataset)} "
                f"(seed {seeds[i]})",
                flush=True,
            )

    # ---------------------------------------
    # Calculate final metrics
    # ---------------------------------------
    labels = {
        "lf": "LF interpolated",
        "frozen": "HF refinement (frozen LF)",
        "finetuned": "HF fine-tuned",
    }

    final_results = []

    print(
        f"\nHF {args.grid.upper()} {args.split.upper()} results "
        f"({args.count} realizations, "
        f"{args.train_count} HF training samples)"
    )

    print("=" * 85)

    print(
        f"{'Model':<28}"
        f"{'P MAE (bar)':>13}"
        f"{'P RMSE (bar)':>15}"
        f"{'SWAT MAE':>13}"
        f"{'SWAT RMSE':>14}"
    )

    print("-" * 85)

    for name in model_names:
        r = results[name]

        p_mae = r["p_abs"] / total_elements
        p_rmse = (r["p_sq"] / total_elements) ** 0.5

        s_mae = r["s_abs"] / total_elements
        s_rmse = (r["s_sq"] / total_elements) ** 0.5

        print(
            f"{labels[name]:<28}"
            f"{p_mae:>13.4f}"
            f"{p_rmse:>15.4f}"
            f"{s_mae:>13.4f}"
            f"{s_rmse:>14.4f}"
        )

        final_results.append({
            "grid": args.grid,
            "split": args.split,
            "train_count": args.train_count,
            "eval_count": args.count,
            "model": name,
            "pressure_mae": p_mae,
            "pressure_rmse": p_rmse,
            "swat_mae": s_mae,
            "swat_rmse": s_rmse,
        })

    print("=" * 85)

    # ---------------------------------------
    # Save results to CSV
    # ---------------------------------------
    output_dir = ROOT / "models"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir
        / f"{args.grid}_evaluation_{args.split}_"
          f"{args.train_count}seeds_{args.count}eval.csv"
    )

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(final_results[0].keys()),
        )

        writer.writeheader()
        writer.writerows(final_results)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
