"""Generate HF simulation data for selected geological realizations."""

import argparse
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
REALIZATIONS = ROOT / "realizations"


def run_command(script, *args):
    subprocess.run(
        [sys.executable, str(SCRIPTS / script), *map(str, args)],
        cwd=ROOT,
        check=True,
    )


def process_seed(seed, grid):
    seed_folder = REALIZATIONS / f"seed_{seed}"
    folder = seed_folder / grid

    geology = folder / "geomodel.npz"
    dynamic = folder / "dynamic_data.npz"

    if geology.exists() and dynamic.exists():
        print(
            f"Seed {seed}: {grid} data already exist. Skipping.",
            flush=True,
        )
        return

    if not geology.exists():
        if not (seed_folder / "geological_parameters.npz").exists():
            raise FileNotFoundError(
                f"Missing geological parameters for seed {seed}"
            )

        print(
            f"Seed {seed}: Generating {grid} geology...",
            flush=True,
        )

        run_command(
            "generate_geology.py",
            "--seeds", seed,
            "--grids", grid,
        )

    output = folder / "output"

    restart_files = [
        output / f"SHOEBOX.X{step:04d}"
        for step in range(1, 101)
    ]

    if all(path.exists() for path in restart_files):
        print(
            f"Seed {seed}: Using existing simulation output.",
            flush=True,
        )
    else:
        print(
            f"Seed {seed}: Running {grid} simulation...",
            flush=True,
        )

        run_command(
            "run_simulation.py",
            "--seed", seed,
            "--grid", grid,
        )

    print(
        f"Seed {seed}: Extracting pressure and SWAT...",
        flush=True,
    )

    run_command(
        "extract_dynamic_data.py",
        "--seed", seed,
        "--grid", grid,
    )

    if not geology.exists() or not dynamic.exists():
        raise FileNotFoundError(
            f"Missing generated data for seed {seed}"
        )

    print(f"Seed {seed}: Completed.", flush=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--grid",
        choices=["hf60", "hf80", "hf100", "hf160"],
        default="hf60",
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="train",
    )

    parser.add_argument("--count", type=int, required=True)

    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel realizations",
    )

    parser.add_argument(
        "--split-file",
        type=Path,
        default=ROOT / "dataset_split_1000.npz",
    )

    args = parser.parse_args()

    with np.load(args.split_file) as data:
        seeds = data[args.split]

    if args.count < 1 or args.count > len(seeds):
        parser.error(
            f"Count must be between 1 and {len(seeds)}"
        )

    if args.workers < 1:
        parser.error("Workers must be at least 1")

    selected = seeds[:args.count]

    # Identify missing realizations before starting workers
    pending = []

    for seed in selected:
        seed = int(seed)
        folder = REALIZATIONS / f"seed_{seed}" / args.grid

        geology = folder / "geomodel.npz"
        dynamic = folder / "dynamic_data.npz"

        if not (geology.exists() and dynamic.exists()):
            pending.append(seed)

    print(f"Grid: {args.grid}")
    print(f"Split: {args.split}")
    print(f"Requested realizations: {len(selected)}")
    print(f"Already completed: {len(selected) - len(pending)}")
    print(f"Remaining realizations: {len(pending)}")
    print(f"Parallel workers: {args.workers}")
    print(f"Pending seeds: {pending}")

    if not pending:
        print("All requested realizations already exist.")
        return

    failed = []
    completed = 0

    with ThreadPoolExecutor(
        max_workers=args.workers
    ) as executor:

        futures = {
            executor.submit(
                process_seed, seed, args.grid
            ): seed
            for seed in pending
        }

        for future in as_completed(futures):
            seed = futures[future]

            try:
                future.result()
            except Exception as exc:
                print(
                    f"FAILED seed {seed}: {exc}",
                    flush=True,
                )
                failed.append(seed)

            completed += 1

            print(
                f"\nProgress: {completed}/{len(pending)} "
                f"processed | Failed: {len(failed)}",
                flush=True,
            )

    print("\nFinished.")
    print(f"Successful: {completed - len(failed)}")
    print(f"Failed seeds: {failed}")

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()