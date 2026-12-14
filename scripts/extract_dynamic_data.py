
"""Extract pressure and SWAT from OPM Flow restart files."""

import argparse
from pathlib import Path

import numpy as np
from resdata.resfile import ResdataFile

GRIDS = {
    "lf20": (20, 20, 5),
    "hf60": (60, 60, 15),
    "hf80": (80, 80, 20),
    "hf100": (100, 100, 25),
    "hf160": (160, 160, 40),
}

N_TIMESTEPS = 100


def extract(seed, grid, root):
    nx, ny, nz = GRIDS[grid]

    folder = root / f"seed_{seed}" / grid
    output = folder / "output"

    pressure = []
    swat = []

    expected_cells = nx * ny * nz

    for step in range(1, N_TIMESTEPS + 1):
        path = output / f"SHOEBOX.X{step:04d}"

        if not path.is_file():
            raise FileNotFoundError(path)

        rst = ResdataFile(str(path))

        p = np.asarray(rst["PRESSURE"][0], dtype=np.float32)
        s = np.asarray(rst["SWAT"][0], dtype=np.float32)

        if p.size != expected_cells or s.size != expected_cells:
            raise ValueError(
                f"{path}: expected {expected_cells} cells, "
                f"got pressure={p.size}, swat={s.size}"
            )

        pressure.append(p.reshape(nz, ny, nx))
        swat.append(s.reshape(nz, ny, nx))

    pressure = np.stack(pressure)
    swat = np.stack(swat)

    # Validate extracted data
    if not np.isfinite(pressure).all():
        raise ValueError("Non-finite pressure values detected")

    if not np.isfinite(swat).all():
        raise ValueError("Non-finite SWAT values detected")

    if np.any((swat < -1e-5) | (swat > 1 + 1e-5)):
        raise ValueError("SWAT values outside physical range [0, 1]")

    target = folder / "dynamic_data.npz"

    np.savez_compressed(
        target,
        **{
            f"{grid}_pressure": pressure,
            f"{grid}_swat": swat,
        },
    )

    print(f"Saved: {target}")
    print(f"Pressure shape: {pressure.shape}")
    print(f"SWAT shape: {swat.shape}")
    print(f"Pressure range: {pressure.min():.2f} - {pressure.max():.2f} bar")
    print(f"SWAT range: {swat.min():.4f} - {swat.max():.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--grid",
        choices=list(GRIDS),
        required=True,
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("realizations"),
    )

    args = parser.parse_args()

    extract(args.seed, args.grid, args.root)
