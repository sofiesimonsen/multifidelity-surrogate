
"""Compare LF20 and HF60 geology as inputs to the pretrained LF surrogate."""

from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

from surrogate_model import LFSurrogate

ROOT = Path(__file__).resolve().parent.parent
REALIZATIONS = ROOT / "realizations"
MODEL_PATH = ROOT / "models" / "lf_1000seeds_100timesteps_10epochs.pt"
STATS_PATH = ROOT / "normalization_stats_1000.npz"
SPLIT_PATH = ROOT / "dataset_split_1000.npz"
OUTPUT = ROOT / "results"

N_TIMESTEPS = 100
DEVICE = torch.device("cpu")
torch.set_num_threads(2)


def load_geology(seed, grid, stats):
    path = REALIZATIONS / f"seed_{seed}" / grid / "geomodel.npz"

    with np.load(path) as data:
        poro = data["poro"].astype(np.float32)
        perm = data["perm"].astype(np.float32)

    expected = {
        "lf20": (5, 20, 20),
        "hf60": (15, 60, 60),
    }[grid]

    if poro.shape != expected or perm.shape != expected:
        raise ValueError(f"Unexpected geology shape in {path}")

    if np.any(perm <= 0):
        raise ValueError(f"Nonpositive permeability in {path}")

    poro = (poro - stats["poro_mean"]) / stats["poro_std"]
    logperm = (
        np.log10(perm) - stats["logperm_mean"]
    ) / stats["logperm_std"]

    x = np.stack([poro, logperm], axis=0)

    return torch.from_numpy(x).unsqueeze(0).to(DEVICE)


def load_reference(seed, stats):
    path = (
        REALIZATIONS / f"seed_{seed}"
        / "lf20" / "dynamic_data.npz"
    )

    with np.load(path) as data:
        pressure = data["lf_pressure"].astype(np.float32)
        swat = data["lf_swat"].astype(np.float32)

    expected = (N_TIMESTEPS, 5, 20, 20)
    if pressure.shape != expected or swat.shape != expected:
        raise ValueError(f"Unexpected LF targets in {path}")

    pressure = (
        pressure - stats["pressure_mean"]
    ) / stats["pressure_std"]

    swat = (
        swat - stats["swat_mean"]
    ) / stats["swat_std"]

    return pressure, swat


def calculate_metrics(errors):
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
    }


def main():
    with np.load(SPLIT_PATH) as data:
        test_seeds = [int(s) for s in data["test"]]

    with np.load(STATS_PATH) as data:
        stats = {k: float(data[k]) for k in data.files}

    model = LFSurrogate(n_timesteps=N_TIMESTEPS).to(DEVICE)
    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True,
        )
    )
    model.eval()

    errors = {
        "lf20": {"pressure": [], "swat": []},
        "hf60": {"pressure": [], "swat": []},
        "difference": {"pressure": [], "swat": []},
    }

    print(f"Device: {DEVICE}")
    print(f"Test realizations: {len(test_seeds)}")

    with torch.inference_mode():
        for i, seed in enumerate(test_seeds, start=1):
            print(f"Seed {seed} ({i}/{len(test_seeds)})", flush=True)

            x_lf = load_geology(seed, "lf20", stats)
            x_hf = load_geology(seed, "hf60", stats)

            # Test A: LF20 geology as input
            p_a, s_a = model(x_lf)
            # Test B: HF60 geology as input
            p_b, s_b = model(x_hf)

            p_ref, s_ref = load_reference(seed, stats)

            # Convert predictions to physical units.
            p_a = (
                p_a.squeeze(0).cpu().numpy()
                * stats["pressure_std"]
                + stats["pressure_mean"]
            )
            p_b = (
                p_b.squeeze(0).cpu().numpy()
                * stats["pressure_std"]
                + stats["pressure_mean"]
            )
            s_a = (
                s_a.squeeze(0).cpu().numpy()
                * stats["swat_std"]
                + stats["swat_mean"]
            )
            s_b = (
                s_b.squeeze(0).cpu().numpy()
                * stats["swat_std"]
                + stats["swat_mean"]
            )

            p_ref = (
                p_ref * stats["pressure_std"]
                + stats["pressure_mean"]
            )
            s_ref = (
                s_ref * stats["swat_std"]
                + stats["swat_mean"]
            )

            errors["lf20"]["pressure"].append(p_a - p_ref)
            errors["lf20"]["swat"].append(s_a - s_ref)

            errors["hf60"]["pressure"].append(p_b - p_ref)
            errors["hf60"]["swat"].append(s_b - s_ref)

            errors["difference"]["pressure"].append(p_a - p_b)
            errors["difference"]["swat"].append(s_a - s_b)

    results = {}

    print("\n=== LF INPUT RESOLUTION COMPARISON ===")

    for name, quantities in errors.items():
        results[name] = {}

        print(f"\n{name.upper()}")

        for quantity, arrays in quantities.items():
            # All test realizations have the same shape.
            combined = np.stack(arrays, axis=0)
            metrics = calculate_metrics(combined)
            results[name][quantity] = metrics

            print(
                f"  {quantity:8s} "
                f"MAE: {metrics['mae']:.5f} | "
                f"RMSE: {metrics['rmse']:.5f}"
            )

    OUTPUT.mkdir(exist_ok=True)

    np.savez(
        OUTPUT / "lf_input_resolution_comparison_1000.npz",
        test_seeds=np.array(test_seeds),
        lf20_pressure_rmse=results["lf20"]["pressure"]["rmse"],
        lf20_swat_rmse=results["lf20"]["swat"]["rmse"],
        hf60_pressure_rmse=results["hf60"]["pressure"]["rmse"],
        hf60_swat_rmse=results["hf60"]["swat"]["rmse"],
        difference_pressure_rmse=results["difference"]["pressure"]["rmse"],
        difference_swat_rmse=results["difference"]["swat"]["rmse"],
    )

    print(
        "\nSaved: results/lf_input_resolution_comparison.npz"
    )


if __name__ == "__main__":
    main()
