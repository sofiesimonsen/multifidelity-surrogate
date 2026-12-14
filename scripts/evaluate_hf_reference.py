"""Evaluate a HF-only reference surrogate."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from hf_reservoir_dataset import HFReservoirDataset, GRIDS
from hf_surrogate_model import HFSurrogate

from evaluate_hf_only import (
    load_model,
    initialize_metrics,
    update_metrics,
    calculate_metrics,
    save_csv,
)

ROOT = Path(__file__).resolve().parent.parent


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

    parser.add_argument(
        "--count",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--train-count",
        type=int,
        default=800,
    )

    args = parser.parse_args()

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    print(f"Grid: {args.grid}")
    print(f"Device: {device}")
    print(f"Evaluation split: {args.split}")
    print(f"Evaluation realizations: {args.count}")
    print(f"HF training realizations: {args.train_count}")

    # Load evaluation dataset

    with np.load(ROOT / "dataset_split_1000.npz") as split:

        available_seeds = split[args.split]

        if not 1 <= args.count <= len(available_seeds):
            raise ValueError("Invalid evaluation count.")

        seeds = available_seeds[:args.count].copy()

    dataset = HFReservoirDataset(
        seeds,
        grid=args.grid,
    )

    # Load HF-only checkpoint

    only_path = (
        ROOT
        / "models"
        / f"{args.grid}_only_{args.train_count}seeds_best.pt"
    )

    only_model = load_model(
        only_path,
        device,
    )

    print(f"Loaded model: {only_path}")

    # Normalization

    with np.load(
        ROOT / "normalization_stats_1000.npz"
    ) as stats:

        p_std = float(stats["pressure_std"])
        s_std = float(stats["swat_std"])

    # Initialize metrics

    model_names = ["only"]

    results = initialize_metrics(model_names)

    total_elements = 0

    per_seed_results = []

    # Evaluation

    with torch.inference_mode():

        for i in range(len(dataset)):

            seed_results = initialize_metrics(model_names)

            seed_elements = 0

            geology, target_p, target_s = dataset[i]

            geology = geology.unsqueeze(0).to(device)

            target_p = target_p.to(device)
            target_s = target_s.to(device)

            # HF-only model predictions

            only_input = only_model.prepare_lf_input(
                geology
            )

            only_p, only_s = only_model.lf_model(
                only_input
            )

            # Evaluate each timestep

            for t in range(only_p.shape[1]):

                only_coarse = torch.stack(
                    [only_p[:, t], only_s[:, t]],
                    dim=1,
                )

                prediction = only_model.predict_step(
                    geology,
                    only_coarse,
                )

                update_metrics(
                    seed_results,
                    "only",
                    prediction,
                    target_p[t],
                    target_s[t],
                    p_std,
                    s_std,
                )

                seed_elements += target_p[t].numel()

            # Accumulate global errors

            total_elements += seed_elements

            r = seed_results["only"]

            for key in r:
                results["only"][key] += r[key]

            # Individual realization metrics

            metrics = calculate_metrics(
                r,
                seed_elements,
            )

            per_seed_results.append({
                "grid": args.grid,
                "split": args.split,
                "train_count": args.train_count,
                "eval_count": args.count,
                "seed": int(seeds[i]),
                "model": "only",
                **metrics,
            })

            print(
                f"Evaluated {i + 1}/{len(dataset)} "
                f"(seed {seeds[i]}) | "
                f"P RMSE: {metrics['pressure_rmse']:.4f} bar | "
                f"SWAT RMSE: {metrics['swat_rmse']:.4f}",
                flush=True,
            )

    # Calculate global metrics

    metrics = calculate_metrics(
        results["only"],
        total_elements,
    )

    final_results = [{
        "grid": args.grid,
        "split": args.split,
        "train_count": args.train_count,
        "eval_count": args.count,
        "model": "only",
        **metrics,
    }]

    print("\n" + "=" * 60)

    print(
        f"HF-only reference: {args.grid.upper()} "
        f"({args.train_count} training realizations)"
    )

    print(f"Evaluation realizations: {args.count}")
    print(f"Evaluated elements: {total_elements:,}")

    print("-" * 60)

    print(f"Pressure MAE:  {metrics['pressure_mae']:.4f} bar")
    print(f"Pressure RMSE: {metrics['pressure_rmse']:.4f} bar")
    print(f"SWAT MAE:      {metrics['swat_mae']:.4f}")
    print(f"SWAT RMSE:     {metrics['swat_rmse']:.4f}")

    print("=" * 60)

    # Save results

    output_dir = ROOT / "models"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / f"{args.grid}_evaluation_with_only_{args.split}_"
          f"{args.train_count}seeds_{args.count}eval.csv"
    )

    save_csv(
        output_path,
        final_results,
    )

    per_seed_path = (
        output_dir
        / f"{args.grid}_evaluation_per_seed_{args.split}_"
          f"{args.train_count}seeds_{args.count}eval.csv"
    )

    save_csv(
        per_seed_path,
        per_seed_results,
    )

    print(f"\nAggregated results saved to: {output_path}")
    print(f"Per-seed results saved to: {per_seed_path}")


if __name__ == "__main__":
    main()