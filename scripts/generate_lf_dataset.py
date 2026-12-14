
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
REALIZATIONS = ROOT / "realizations"


def run_command(args):
    subprocess.run(
        [sys.executable, *map(str, args)],
        cwd=ROOT,
        check=True
    )


def process_seed(seed):
    print(f"\n{'=' * 50}", flush=True)
    print(f"Processing seed {seed}", flush=True)

    lf_data = (
        REALIZATIONS
        / f"seed_{seed}"
        / "lf20"
        / "dynamic_data.npz"
    )

    hf_geology = (
        REALIZATIONS
        / f"seed_{seed}"
        / "hf60"
        / "geomodel.npz"
    )

    # Skip seeds that already have both input and target
    if lf_data.exists() and hf_geology.exists():
        print(f"Seed {seed} already complete. Skipping.")
        return

    # Generate geology on both grids
    run_command([
        SCRIPTS / "generate_geology.py",
        "--seeds", seed,
        "--grids", "lf20", "hf60",
        "--output", "realizations"
    ])

    # Run LF20 simulation
    run_command([
        SCRIPTS / "run_simulation.py",
        "--seed", seed,
        "--grid", "lf20"
    ])

    # Extract LF20 pressure and SWAT
    run_command([
        SCRIPTS / "extract_lf_data.py",
        "--seed", seed
    ])

    print(f"Seed {seed} completed.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    args = parser.parse_args()

    failed = []

    for seed in range(args.start, args.end + 1):
        try:
            process_seed(seed)
        except subprocess.CalledProcessError as exc:
            print(f"FAILED seed {seed}: {exc}", flush=True)
            failed.append(seed)

    print("\nBatch finished.")
    print("Failed seeds:", failed)


if __name__ == "__main__":
    main()
