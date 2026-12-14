"""Extract 100 LF20 restart states into realizations/seed_N/lf20/dynamic_data.npz."""
import argparse
from pathlib import Path
import numpy as np
from resdata.resfile import ResdataFile

def extract(seed, root):
    folder = root / f'seed_{seed}' / 'lf20'
    out = folder / 'output'
    pressure, swat = [], []
    for step in range(1, 101):
        path = out / f'SHOEBOX.X{step:04d}'
        if not path.is_file():
            raise FileNotFoundError(path)
        rst = ResdataFile(str(path))
        p = np.asarray(rst['PRESSURE'][0], dtype=np.float32)
        s = np.asarray(rst['SWAT'][0], dtype=np.float32)
        if p.size != 2000 or s.size != 2000:
            raise ValueError(f'{path}: expected 2000 cells, got {p.size} and {s.size}')
        pressure.append(p.reshape(5, 20, 20))
        swat.append(s.reshape(5, 20, 20))
    target = folder / 'dynamic_data.npz'
    np.savez_compressed(target, lf_pressure=np.stack(pressure), lf_swat=np.stack(swat))
    print(f'Saved {target} with shape (100,5,20,20)')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--root', type=Path, default=Path('realizations'))
    args = ap.parse_args()
    extract(args.seed, args.root)
