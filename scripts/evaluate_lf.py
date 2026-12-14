
from pathlib import Path
import csv

import numpy as np
import torch
import matplotlib.pyplot as plt

from reservoir_dataset import ReservoirDataset
from surrogate_model import LFSurrogate


# ==========================================
# Configuration
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models/lf_1000seeds_100timesteps_10epochs.pt"
STATS_PATH = ROOT / "normalization_stats_1000.npz"
SPLIT_PATH = ROOT / "dataset_split_1000.npz"

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

N_TIMESTEPS = 100
DT = 10

# Use CPU to avoid competing with HF160 training
device = torch.device("cpu")
torch.set_num_threads(2)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 10,
    "savefig.dpi": 300,
})


# ==========================================
# Load test seeds
# ==========================================

with np.load(SPLIT_PATH) as split:
    test_seeds = split["test"].tolist()


# ==========================================
# Load normalization statistics
# ==========================================

with np.load(STATS_PATH) as stats:
    pressure_std = float(stats["pressure_std"])
    swat_std = float(stats["swat_std"])


# ==========================================
# Load dataset and trained LF surrogate
# ==========================================

dataset = ReservoirDataset(
    test_seeds,
    stats_path=STATS_PATH,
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


# ==========================================
# Initialize error accumulators
# ==========================================

pressure_abs_sum = np.zeros(N_TIMESTEPS)
pressure_sq_sum = np.zeros(N_TIMESTEPS)

swat_abs_sum = np.zeros(N_TIMESTEPS)
swat_sq_sum = np.zeros(N_TIMESTEPS)

n_elements = np.zeros(N_TIMESTEPS, dtype=np.int64)

per_seed_results = []

print(f"Device: {device}")
print(f"Model: {MODEL_PATH.name}")
print(f"Evaluating {len(dataset)} test realizations...")


# ==========================================
# Evaluate LF surrogate
# ==========================================

with torch.inference_mode():

    for i, seed in enumerate(test_seeds):

        x, pressure, swat = dataset[i]

        x = x.unsqueeze(0).to(device)

        pred_pressure, pred_swat = model(x)

        pred_pressure = (
            pred_pressure.squeeze(0).cpu().numpy()
        )

        pred_swat = (
            pred_swat.squeeze(0).cpu().numpy()
        )

        pressure = pressure[:N_TIMESTEPS].numpy()
        swat = swat[:N_TIMESTEPS].numpy()

        if pred_pressure.shape != pressure.shape:
            raise ValueError(
                f"Pressure shape mismatch for seed {seed}: "
                f"{pred_pressure.shape} vs {pressure.shape}"
            )

        if pred_swat.shape != swat.shape:
            raise ValueError(
                f"SWAT shape mismatch for seed {seed}: "
                f"{pred_swat.shape} vs {swat.shape}"
            )

        # Convert normalized errors to physical units
        pressure_error = (
            pred_pressure - pressure
        ).astype(np.float64) * pressure_std

        swat_error = (
            pred_swat - swat
        ).astype(np.float64) * swat_std

        # Accumulate errors for each timestep
        pressure_abs_sum += np.abs(
            pressure_error
        ).sum(axis=(1, 2, 3))

        pressure_sq_sum += (
            pressure_error ** 2
        ).sum(axis=(1, 2, 3))

        swat_abs_sum += np.abs(
            swat_error
        ).sum(axis=(1, 2, 3))

        swat_sq_sum += (
            swat_error ** 2
        ).sum(axis=(1, 2, 3))

        n_elements += np.prod(
            pressure_error.shape[1:]
        )

        # Metrics for individual realization
        seed_pressure_mae = np.abs(
            pressure_error
        ).mean()

        seed_pressure_rmse = np.sqrt(
            (pressure_error ** 2).mean()
        )

        seed_swat_mae = np.abs(
            swat_error
        ).mean()

        seed_swat_rmse = np.sqrt(
            (swat_error ** 2).mean()
        )

        per_seed_results.append([
            seed,
            seed_pressure_mae,
            seed_pressure_rmse,
            seed_swat_mae,
            seed_swat_rmse,
        ])

        print(
            f"Evaluated {i + 1}/{len(dataset)} "
            f"| Seed {seed} "
            f"| Pressure RMSE: {seed_pressure_rmse:.4f} bar "
            f"| SWAT RMSE: {seed_swat_rmse:.4f}",
            flush=True,
        )


# ==========================================
# Calculate metrics for each timestep
# ==========================================

pressure_mae = pressure_abs_sum / n_elements

pressure_rmse = np.sqrt(
    pressure_sq_sum / n_elements
)

swat_mae = swat_abs_sum / n_elements

swat_rmse = np.sqrt(
    swat_sq_sum / n_elements
)


# ==========================================
# Calculate overall test metrics
# ==========================================

total_elements = n_elements.sum()

overall_pressure_mae = (
    pressure_abs_sum.sum() / total_elements
)

overall_pressure_rmse = np.sqrt(
    pressure_sq_sum.sum() / total_elements
)

overall_swat_mae = (
    swat_abs_sum.sum() / total_elements
)

overall_swat_rmse = np.sqrt(
    swat_sq_sum.sum() / total_elements
)

print("\n=== OVERALL LF TEST RESULTS ===")

print(f"Test realizations: {len(test_seeds)}")
print(f"Total evaluated elements: {total_elements:,}")

print(f"Pressure MAE:  {overall_pressure_mae:.6f} bar")
print(f"Pressure RMSE: {overall_pressure_rmse:.6f} bar")
print(f"SWAT MAE:      {overall_swat_mae:.6f}")
print(f"SWAT RMSE:     {overall_swat_rmse:.6f}")


# ==========================================
# Save numerical results
# ==========================================

days = np.arange(1, N_TIMESTEPS + 1) * DT

np.savez(
    RESULTS / "lf_test_metrics.npz",
    days=days,
    pressure_mae=pressure_mae,
    pressure_rmse=pressure_rmse,
    swat_mae=swat_mae,
    swat_rmse=swat_rmse,
    overall_pressure_mae=overall_pressure_mae,
    overall_pressure_rmse=overall_pressure_rmse,
    overall_swat_mae=overall_swat_mae,
    overall_swat_rmse=overall_swat_rmse,
    test_seeds=np.array(test_seeds),
)

# Overall metrics
with open(
    RESULTS / "lf_test_summary.csv",
    "w",
    newline="",
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "Variable",
        "MAE",
        "RMSE",
    ])

    writer.writerow([
        "Pressure (bar)",
        overall_pressure_mae,
        overall_pressure_rmse,
    ])

    writer.writerow([
        "Water saturation (-)",
        overall_swat_mae,
        overall_swat_rmse,
    ])


# Metrics for each test realization
with open(
    RESULTS / "lf_test_per_seed.csv",
    "w",
    newline="",
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "seed",
        "pressure_mae",
        "pressure_rmse",
        "swat_mae",
        "swat_rmse",
    ])

    writer.writerows(per_seed_results)


# Metrics for each simulation day
with open(
    RESULTS / "lf_test_per_timestep.csv",
    "w",
    newline="",
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "day",
        "pressure_mae",
        "pressure_rmse",
        "swat_mae",
        "swat_rmse",
    ])

    writer.writerows(zip(
        days,
        pressure_mae,
        pressure_rmse,
        swat_mae,
        swat_rmse,
    ))


# ==========================================
# Figure: Prediction error over time
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(11, 4.2),
    constrained_layout=True,
)

# Pressure
axes[0].plot(
    days,
    pressure_rmse,
    label="RMSE",
    color="#0072B2",
    linewidth=2,
)

axes[0].plot(
    days,
    pressure_mae,
    label="MAE",
    color="#E69F00",
    linewidth=2,
    linestyle="--",
)

axes[0].set_title("Pressure")
axes[0].set_ylabel("Prediction error (bar)")


# Water saturation
axes[1].plot(
    days,
    swat_rmse,
    label="RMSE",
    color="#0072B2",
    linewidth=2,
)

axes[1].plot(
    days,
    swat_mae,
    label="MAE",
    color="#E69F00",
    linewidth=2,
    linestyle="--",
)

axes[1].set_title("Water saturation")
axes[1].set_ylabel("Prediction error (-)")


# Common formatting
for ax in axes:

    ax.set_xlabel("Simulation time (days)")
    ax.set_xlim(0, 1000)
    ax.set_ylim(bottom=0)

    ax.set_xticks([
        0, 200, 400, 600, 800, 1000
    ])

    ax.grid(alpha=0.25)
    ax.legend()

for extension in ["png", "pdf"]:

    path = FIGURES / f"lf_error_over_time.{extension}"

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    print(f"Saved: {path}")

plt.close(fig)


# ==========================================
# Figure: Distribution of test errors
# ==========================================

seed_results = np.asarray(
    per_seed_results,
    dtype=np.float64,
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(8, 4.5),
    constrained_layout=True,
)

metrics = [
    (
        seed_results[:, 2],
        "Pressure",
        "RMSE (bar)",
    ),
    (
        seed_results[:, 4],
        "Water saturation",
        "RMSE (-)",
    ),
]

rng = np.random.default_rng(42)

for ax, (values, title, ylabel) in zip(
    axes, metrics
):

    ax.boxplot(
        values,
        widths=0.4,
        patch_artist=True,
        showfliers=False,
        boxprops={
            "facecolor": "#DCEAF5",
            "edgecolor": "#0072B2",
        },
        medianprops={
            "color": "#0072B2",
            "linewidth": 2,
        },
    )

    jitter = rng.uniform(
        -0.12,
        0.12,
        size=len(values),
    )

    ax.scatter(
        1 + jitter,
        values,
        color="#0072B2",
        alpha=0.45,
        s=15,
    )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks([1])
    ax.set_xticklabels(["LF surrogate"])
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)

for extension in ["png", "pdf"]:

    path = FIGURES / f"lf_test_boxplots.{extension}"

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    print(f"Saved: {path}")

plt.close(fig)


# ==========================================
# Identify representative test realizations
# ==========================================

pressure_median = np.median(seed_results[:, 2])
swat_median = np.median(seed_results[:, 4])

# Distance from median performance for both variables
distance = (
    (
        (seed_results[:, 2] - pressure_median)
        / max(pressure_median, 1e-12)
    ) ** 2
    +
    (
        (seed_results[:, 4] - swat_median)
        / max(swat_median, 1e-12)
    ) ** 2
)

representative_index = np.argmin(distance)

representative_seed = int(
    seed_results[representative_index, 0]
)

print("\n=== REPRESENTATIVE TEST REALIZATION ===")
print(f"Seed: {representative_seed}")

print(
    f"Pressure RMSE: "
    f"{seed_results[representative_index, 2]:.6f} bar"
)

print(
    f"SWAT RMSE: "
    f"{seed_results[representative_index, 4]:.6f}"
)

print("\n=== EVALUATION COMPLETED ===")
