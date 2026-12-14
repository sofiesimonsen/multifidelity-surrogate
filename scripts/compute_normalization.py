"""Compute population mean/std over training seeds only, streaming arrays."""
import argparse
from pathlib import Path
import numpy as np

class Moments:
    def __init__(self):
        self.count = 0
        self.sum = 0.0
        self.sumsq = 0.0
    def add(self, arr):
        a = np.asarray(arr, dtype=np.float64)
        self.count += a.size
        self.sum += a.sum(dtype=np.float64)
        self.sumsq += np.square(a).sum(dtype=np.float64)
    def result(self):
        mean = self.sum / self.count
        std = max(self.sumsq / self.count - mean**2, 0.0)**0.5
        return mean, max(std, 1e-8)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', type=Path, default=Path('dataset_split.npz'))
    ap.add_argument('--root', type=Path, default=Path('realizations'))
    ap.add_argument('--output', type=Path, default=Path('normalization_stats.npz'))
    args = ap.parse_args()
    with np.load(args.split) as f:
        seeds = [int(s) for s in f['train']]
    if not seeds:
        raise ValueError('No training seeds')
    acc = {k: Moments() for k in ('poro', 'logperm', 'pressure', 'swat')}
    for seed in seeds:
        folder = args.root / f'seed_{seed}'
        with np.load(folder / 'hf60' / 'geomodel.npz') as f:
            acc['poro'].add(f['poro'])
            acc['logperm'].add(np.log10(f['perm']))
        with np.load(folder / 'lf20' / 'dynamic_data.npz') as f:
            acc['pressure'].add(f['lf_pressure'])
            acc['swat'].add(f['lf_swat'])
    stats = {}
    for name, m in acc.items():
        mean, std = m.result()
        stats[f'{name}_mean'] = mean
        stats[f'{name}_std'] = std
        print(f'{name}: mean={mean:.6g}, std={std:.6g}')
    np.savez(args.output, **stats)
    print('Saved', args.output)

if __name__ == '__main__':
    main()
