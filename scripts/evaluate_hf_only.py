
"""Evaluate LF baseline, HF refinement, HF fine-tuning and HF-only.

Saves both aggregated metrics and individual realization metrics.

Run from the multigrid project root.

Example:

    python scripts/evaluate_hf_only.py \
        --grid hf60 \
        --split test \
        --count 20 \
        --train-count 50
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

    # Preserve existing HF60 checkpoint naming.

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


def initialize_metrics(model_names):

    return {
        name: {
            "p_abs": 0.0,
            "p_sq": 0.0,
            "s_abs": 0.0,
            "s_sq": 0.0,
        }
        for name in model_names
    }


def update_metrics(
    results,
    name,
    prediction,
    target_p,
    target_s,
    p_std,
    s_std,
):

    # prediction: [1, 2, D, H, W]
    # targets: [D, H, W]

    # Convert normalized errors to physical units.

    p_error = (prediction[0, 0] - target_p) * p_std
    s_error = (prediction[0, 1] - target_s) * s_std

    results[name]["p_abs"] += p_error.abs().sum().item()
    results[name]["p_sq"] += p_error.square().sum().item()

    results[name]["s_abs"] += s_error.abs().sum().item()
    results[name]["s_sq"] += s_error.square().sum().item()


def calculate_metrics(results, n_elements):

    return {
        "pressure_mae": results["p_abs"] / n_elements,
        "pressure_rmse": (
            results["p_sq"] / n_elements
        ) ** 0.5,
        "swat_mae": results["s_abs"] / n_elements,
        "swat_rmse": (
            results["s_sq"] / n_elements
        ) ** 0.5,
    }


def save_csv(path, rows):

    if not rows:
        raise ValueError(f"No results to save: {path}")

    with open(path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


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
        default=10,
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

        print(f"No fine-tuned model found: {finetune_path}")

    # HF-only checkpoint

    only_path = (
        ROOT
        / "models"
        / f"{args.grid}_only_{args.train_count}seeds_best.pt"
    )

    if only_path.exists():

        only_model = load_model(
            only_path,
            device,
        )

    else:

        only_model = None

        print(f"No HF-only model found: {only_path}")

    # ---------------------------------------
    # Normalization
    # ---------------------------------------

    with np.load(
        ROOT / "normalization_stats_1000.npz"
    ) as stats:

        p_std = float(stats["pressure_std"])
        s_std = float(stats["swat_std"])

    # ---------------------------------------
    # Initialize metrics
    # ---------------------------------------

    model_names = ["lf", "frozen"]

    if finetuned_model is not None:
        model_names.append("finetuned")

    if only_model is not None:
        model_names.append("only")

    results = initialize_metrics(model_names)

    total_elements = 0

    per_seed_results = []

    labels = {
        "lf": "LF interpolated",
        "frozen": "HF refinement (frozen LF)",
        "finetuned": "HF fine-tuned",
        "only": "HF-only (from scratch)",
    }

    # ---------------------------------------
    # Evaluation
    # ---------------------------------------

    with torch.inference_mode():

        for i in range(len(dataset)):

            # Initialize metrics for this realization.

            seed_results = initialize_metrics(model_names)

            seed_elements = 0

            geology, target_p, target_s = dataset[i]

            geology = geology.unsqueeze(0).to(device)

            target_p = target_p.to(device)
            target_s = target_s.to(device)

            # -----------------------------------
            # LF model predictions
            # -----------------------------------

            lf_input = frozen_model.prepare_lf_input(
                geology
            )

            lf_p, lf_s = frozen_model.lf_model(
                lf_input
            )

            # -----------------------------------
            # Fine-tuned model predictions
            # -----------------------------------

            if finetuned_model is not None:

                ft_input = finetuned_model.prepare_lf_input(
                    geology
                )

                ft_p, ft_s = finetuned_model.lf_model(
                    ft_input
                )

            # -----------------------------------
            # HF-only model predictions
            # -----------------------------------

            if only_model is not None:

                only_input = only_model.prepare_lf_input(
                    geology
                )

                only_p, only_s = only_model.lf_model(
                    only_input
                )

            # -----------------------------------
            # Evaluate each timestep
            # -----------------------------------

            for t in range(lf_p.shape[1]):

                # -------------------------------
                # LF baseline (interpolated)
                # -------------------------------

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

                # -------------------------------
                # HF refinement (frozen LF)
                # -------------------------------

                frozen_prediction = frozen_model.predict_step(
                    geology,
                    lf_coarse,
                )

                predictions = {
                    "lf": lf_upsampled,
                    "frozen": frozen_prediction,
                }

                # -------------------------------
                # HF fine-tuned
                # -------------------------------

                if finetuned_model is not None:

                    ft_coarse = torch.stack(
                        [ft_p[:, t], ft_s[:, t]],
                        dim=1,
                    )

                    predictions["finetuned"] = (
                        finetuned_model.predict_step(
                            geology,
                            ft_coarse,
                        )
                    )

                # -------------------------------
                # HF-only (trained from scratch)
                # -------------------------------

                if only_model is not None:

                    only_coarse = torch.stack(
                        [only_p[:, t], only_s[:, t]],
                        dim=1,
                    )

                    predictions["only"] = (
                        only_model.predict_step(
                            geology,
                            only_coarse,
                        )
                    )

                # -------------------------------
                # Accumulate per-seed errors
                # -------------------------------

                for name, prediction in predictions.items():

                    update_metrics(
                        seed_results,
                        name,
                        prediction,
                        target_p[t],
                        target_s[t],
                        p_std,
                        s_std,
                    )

                seed_elements += target_p[t].numel()

            # -----------------------------------
            # Calculate individual seed metrics
            # -----------------------------------

            total_elements += seed_elements

            print(
                f"\nEvaluated {i + 1}/{len(dataset)} "
                f"(seed {seeds[i]})",
                flush=True,
            )

            for name in model_names:

                r = seed_results[name]

                # Add individual errors to global metrics.

                for key in r:
                    results[name][key] += r[key]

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
                    "model": name,
                    **metrics,
                })

                print(
                    f"  {labels[name]:<28}"
                    f"P RMSE: {metrics['pressure_rmse']:.4f} bar | "
                    f"SWAT RMSE: {metrics['swat_rmse']:.4f}",
                    flush=True,
                )

    # ---------------------------------------
    # Calculate final aggregated metrics
    # ---------------------------------------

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

        metrics = calculate_metrics(
            results[name],
            total_elements,
        )

        p_mae = metrics["pressure_mae"]
        p_rmse = metrics["pressure_rmse"]

        s_mae = metrics["swat_mae"]
        s_rmse = metrics["swat_rmse"]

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
            **metrics,
        })

    print("=" * 85)

    # ---------------------------------------
    # Save aggregated results
    # ---------------------------------------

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

    print(f"\nAggregated results saved to: {output_path}")

    # ---------------------------------------
    # Save individual realization results
    # ---------------------------------------

    per_seed_path = (
        output_dir
        / f"{args.grid}_evaluation_per_seed_{args.split}_"
          f"{args.train_count}seeds_{args.count}eval.csv"
    )

    save_csv(
        per_seed_path,
        per_seed_results,
    )

    print(f"Per-seed results saved to: {per_seed_path}")

    print(
        f"Saved {len(per_seed_results)} individual "
        "realization results."
    )


if __name__ == "__main__":
    main()
