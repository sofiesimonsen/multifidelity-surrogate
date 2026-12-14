"""LF dataset: HF60 geological input, LF20 dynamic targets. Stats from train split only."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent

class ReservoirDataset(Dataset):
    def __init__(self, seeds, root=ROOT / 'realizations', stats_path=ROOT / 'normalization_stats.npz'):
        self.seeds = [int(s) for s in seeds]
        self.root = Path(root)
        with np.load(stats_path) as s:
            self.stats = {k: float(s[k]) for k in s.files}
        for key in ('poro', 'logperm', 'pressure', 'swat'):
            for suffix in ('mean', 'std'):
                if f'{key}_{suffix}' not in self.stats:
                    raise ValueError(f'Missing normalization stat {key}_{suffix}')
            if self.stats[f'{key}_std'] <= 0:
                raise ValueError(f'Invalid std for {key}')

    def __len__(self):
        return len(self.seeds)

    def __getitem__(self, index):
        folder = self.root / f'seed_{self.seeds[index]}'
        with np.load(folder / 'hf60' / 'geomodel.npz') as geo:
            poro = geo['poro'].astype(np.float32)
            perm = geo['perm'].astype(np.float32)
        if poro.shape != (15, 60, 60) or perm.shape != poro.shape:
            raise ValueError(f'Unexpected HF60 geology shape: {poro.shape}, {perm.shape}')
        if np.any(perm <= 0):
            raise ValueError('Permeability must be positive for log10')
        with np.load(folder / 'lf20' / 'dynamic_data.npz') as dyn:
            pressure = dyn['lf_pressure'].astype(np.float32)
            swat = dyn['lf_swat'].astype(np.float32)
        if pressure.shape != (100, 5, 20, 20) or swat.shape != pressure.shape:
            raise ValueError(f'Unexpected LF20 target shape: {pressure.shape}, {swat.shape}')
        def norm(a, key):
            return (a - self.stats[f'{key}_mean']) / self.stats[f'{key}_std']
        x = np.stack([norm(poro, 'poro'), norm(np.log10(perm), 'logperm')], axis=0)
        return (torch.from_numpy(x.astype(np.float32)),
                torch.from_numpy(norm(pressure, 'pressure').astype(np.float32)),
                torch.from_numpy(norm(swat, 'swat').astype(np.float32)))
