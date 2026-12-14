
"""HF geology and dynamic targets for hf60, hf80 and hf100."""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


ROOT = Path(__file__).resolve().parent.parent

GRIDS = {
    "hf60": (15, 60, 60),
    "hf80": (20, 80, 80),
    "hf100": (25, 100, 100),
    "hf160": (40, 160, 160),
}


class HFReservoirDataset(Dataset):

    def __init__(
        self,
        seeds,
        grid="hf60",
        root=ROOT / "realizations",
        stats_path=ROOT / "normalization_stats_1000.npz",
    ):
        if grid not in GRIDS:
            raise ValueError(
                f"Unsupported grid {grid!r}; choose {list(GRIDS)}"
            )

        self.seeds = [int(s) for s in seeds]
        self.grid = grid
        self.shape = GRIDS[grid]
        self.root = Path(root)

        with np.load(stats_path) as stats:
            self.stats = {
                key: float(stats[key]) for key in stats.files
            }

        for name in ("poro", "logperm", "pressure", "swat"):
            for suffix in ("mean", "std"):
                key = f"{name}_{suffix}"

                if key not in self.stats:
                    raise ValueError(
                        f"Missing normalization statistic: {key}"
                    )

            if self.stats[f"{name}_std"] <= 0:
                raise ValueError(
                    f"Invalid standard deviation: {name}"
                )

    def __len__(self):
        return len(self.seeds)

    def __getitem__(self, index):

        seed = self.seeds[index]

        folder = (
            self.root
            / f"seed_{seed}"
            / self.grid
        )

        # Load HF geology
        with np.load(folder / "geomodel.npz") as geo:
            poro = geo["poro"].astype(np.float32)
            perm = geo["perm"].astype(np.float32)

        if poro.shape != self.shape or perm.shape != self.shape:
            raise ValueError(
                f"Seed {seed}: geology shapes "
                f"{poro.shape}, {perm.shape}; "
                f"expected {self.shape}"
            )

        if (
            not np.isfinite(poro).all()
            or not np.isfinite(perm).all()
            or np.any(perm <= 0)
        ):
            raise ValueError(
                f"Seed {seed}: invalid porosity or permeability"
            )

        # Load HF simulation targets
        with np.load(folder / "dynamic_data.npz") as dyn:
            pressure = dyn[
                f"{self.grid}_pressure"
            ].astype(np.float32)

            swat = dyn[
                f"{self.grid}_swat"
            ].astype(np.float32)

        expected = (100, *self.shape)

        if pressure.shape != expected or swat.shape != expected:
            raise ValueError(
                f"Seed {seed}: target shapes "
                f"{pressure.shape}, {swat.shape}; "
                f"expected {expected}"
            )

        if (
            not np.isfinite(pressure).all()
            or not np.isfinite(swat).all()
        ):
            raise ValueError(
                f"Seed {seed}: nonfinite dynamic targets"
            )

        def norm(array, name):
            return (
                array - self.stats[f"{name}_mean"]
            ) / self.stats[f"{name}_std"]

        # Input: normalized porosity and log-permeability
        x = np.stack(
            [
                norm(poro, "poro"),
                norm(np.log10(perm), "logperm"),
            ],
            axis=0,
        )

        return tuple(
            torch.from_numpy(
                np.asarray(a, dtype=np.float32)
            )
            for a in (
                x,
                norm(pressure, "pressure"),
                norm(swat, "swat"),
            )
        )
