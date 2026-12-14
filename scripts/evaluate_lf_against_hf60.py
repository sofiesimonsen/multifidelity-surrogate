"""Evaluate LF simulation and LF surrogate against HF60."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from reservoir_dataset import ReservoirDataset
from surrogate_model import LFSurrogate
from hf_reservoir_dataset import HFReservoirDataset


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    ROOT / "models/lf_1000seeds_100timesteps_10epochs.pt"
)

STATS_PATH = ROOT / "normalization_stats_1000.npz"
SPLIT_PATH = ROOT / "dataset_split_1000.npz"

REALIZATIONS = ROOT / "realizations"
RESULTS = ROOT / "results"

RESULTS.mkdir(exist_ok=True)

N_TIMESTEPS = 100
EVAL_COUNT = 20

device = torch.device("cpu")
torch.set_num_threads(2)

# --------------------------------------------------
# Load common test realizations
# --------------------------------------------------

with np.load(SPLIT_PATH) as split:
    test_seeds = split["test"][:EVAL_COUNT].tolist()

# --------------------------------------------------
# Load normalization statistics
# --------------------------------------------------

with np.load(STATS_PATH) as stats:

    p_mean = float(stats["pressure_mean"])
    p_std = float(stats["pressure_std"])

    s_mean = float(stats["swat_mean"])
    s_std = float(stats["swat_std"])

# --------------------------------------------------
# Load LF dataset and pretrained surrogate
# --------------------------------------------------

dataset = ReservoirDataset(
    test_seeds,
    stats_path=STATS_PATH,
)
hf_dataset = HFReservoirDataset(
    test_seeds,
    grid="hf60",
)

model = LFSurrogate(
    n_timesteps=N_TIMESTEPS
).to(device)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )
)

model.eval()

# --------------------------------------------------
# Nearest-neighbor projection
# --------------------------------------------------

def project_lf_to_hf60(field):

    expected_shape = (100, 5, 20, 20)

    if field.shape != expected_shape:
        raise ValueError(
            f"Unexpected LF shape: {field.shape}"
        )

    field = np.repeat(field, 3, axis=-3)
    field = np.repeat(field, 3, axis=-2)
    field = np.repeat(field, 3, axis=-1)

    return field



# --------------------------------------------------
# Calculate error metrics
# --------------------------------------------------

def calculate_metrics(prediction, reference):

    if prediction.shape != reference.shape:
        raise ValueError(
            f"Shape mismatch: {prediction.shape} "
            f"vs {reference.shape}"
        )

    error = (
        prediction.astype(np.float64)
        - reference.astype(np.float64)
    )

    if not np.isfinite(error).all():
        raise ValueError("Non-finite prediction errors")

    mae = np.mean(np.abs(error))
    rmse = np.sqrt(np.mean(error ** 2))

    return mae, rmse


# --------------------------------------------------
# Evaluate LF simulation and LF surrogate
# --------------------------------------------------

results = []

print(f"Device: {device}")
print(f"Model: {MODEL_PATH.name}")
print(f"Test realizations: {len(test_seeds)}")
print("Reference: HF60 simulation")
print("Projection: nearest neighbor")

with torch.inference_mode():

    for i, seed in enumerate(test_seeds):

        # LF geology and normalized LF simulation
        x, pressure_lf, swat_lf = dataset[i]

        # Predict LF responses
        x = x.unsqueeze(0).to(device)

        pred_pressure, pred_swat = model(x)

        # Convert LF surrogate predictions
        # to physical units

        pred_pressure = (
            pred_pressure.squeeze(0).cpu().numpy()
            * p_std + p_mean
        )

        pred_swat = (
            pred_swat.squeeze(0).cpu().numpy()
            * s_std + s_mean
        )

        # Convert LF simulation responses
        # to physical units

        pressure_lf = (
            pressure_lf[:N_TIMESTEPS].numpy()
            * p_std + p_mean
        )

        swat_lf = (
            swat_lf[:N_TIMESTEPS].numpy()
            * s_std + s_mean
        )

        # Load HF60 reference responses

        _, pressure_hf, swat_hf = hf_dataset[i]

        # Convert normalized HF responses to physical units
        pressure_hf = (
            pressure_hf[:N_TIMESTEPS].cpu().numpy()
            * p_std + p_mean
        )

        swat_hf = (
            swat_hf[:N_TIMESTEPS].cpu().numpy()
            * s_std + s_mean
        )

        # Evaluate both LF approaches

        predictions = [
            (
                "lf_simulation",
                pressure_lf,
                swat_lf,
            ),
            (
                "lf_surrogate",
                pred_pressure,
                pred_swat,
            ),
        ]

        for name, pressure, swat in predictions:

            # Project LF20 responses to HF60

            pressure_projected = (
                project_lf_to_hf60(pressure)
            )

            swat_projected = (
                project_lf_to_hf60(swat)
            )

            # Evaluate against HF60 simulation

            p_mae, p_rmse = calculate_metrics(
                pressure_projected,
                pressure_hf,
            )

            s_mae, s_rmse = calculate_metrics(
                swat_projected,
                swat_hf,
            )

            results.append({
                "seed": seed,
                "grid": "hf60",
                "model": name,
                "pressure_mae": p_mae,
                "pressure_rmse": p_rmse,
                "swat_mae": s_mae,
                "swat_rmse": s_rmse,
            })

            print(
                f"[{i + 1}/{EVAL_COUNT}] "
                f"Seed {seed} | {name} | "
                f"P RMSE: {p_rmse:.4f} bar | "
                f"SWAT RMSE: {s_rmse:.4f}",
                flush=True,
            )

# --------------------------------------------------
# Save results
# --------------------------------------------------

df = pd.DataFrame(results)

output = (
    RESULTS / "lf_against_hf60_nearest_per_seed.csv"
)

df.to_csv(output, index=False)

print(f"\nSaved: {output}")

# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\n=== SUMMARY ===")

for name, subset in df.groupby("model"):

    p_rmse = np.sqrt(
        np.mean(subset["pressure_rmse"] ** 2)
    )

    s_rmse = np.sqrt(
        np.mean(subset["swat_rmse"] ** 2)
    )

    print(f"\n{name}")
    print(f"Overall pressure RMSE: {p_rmse:.4f} bar")
    print(f"Overall SWAT RMSE: {s_rmse:.4f}")

print("\n=== PER-REALIZATION STATISTICS ===")

summary = df.groupby("model")[
    ["pressure_rmse", "swat_rmse"]
].agg(
    ["mean", "median", "std", "min", "max"]
)

print(summary.round(4).to_string())