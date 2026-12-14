#!/usr/bin/env python3
"""Build an OPM Flow deck from the supplied oil/water physics and run it in Docker.
Usage: python scripts/run_simulation.py --seed 42 --grid lf20
"""
import argparse
import subprocess
from pathlib import Path
from generate_geology import GRIDS, WELLS, LX, LY, LZ

PHYSICS = '''PROPS
PVTW
 200.0 1.0 4.0E-5 0.5 0.0 /
PVDO
 100.0 1.20 2.0
 200.0 1.15 2.2
 300.0 1.10 2.4
 400.0 1.05 2.6 /
DENSITY
 800.0 1000.0 /
SWOF
 0.20 0.00 1.00 0.0
 0.30 0.02 0.80 0.0
 0.40 0.08 0.60 0.0
 0.50 0.18 0.40 0.0
 0.60 0.32 0.25 0.0
 0.70 0.50 0.12 0.0
 0.80 0.70 0.04 0.0
 0.90 0.85 0.00 0.0 /
SOLUTION
EQUIL
 2000 250.0 2050 0.0 1900 0.0 1 1 0 /
RPTRST
 BASIC=2 /
RPTSOL
 PRESSURE SWAT /
SUMMARY
FOPR
FWPR
FWIR
FOPT
FWPT
FWIT
WBHP
 'PROD' 'INJ' /
WOPR
 'PROD' /
WWPR
 'PROD' /
WWIR
 'INJ' /
'''

def well_index(x,y,nx,ny):
    return min(nx,int(x/LX*nx)+1),min(ny,int(y/LY*ny)+1)

def deck_text(grid):
    nx,ny,nz=GRIDS[grid]
    if grid=='input40': raise ValueError('input40 is ML input, not a simulation grid')
    n=nx*ny*nz
    ii,ij=well_index(*WELLS['INJ'],nx,ny)
    pi,pj=well_index(*WELLS['PROD'],nx,ny)
    header=f'''-- {grid}, physical extent {LX} x {LY} x {LZ} m
RUNSPEC
TITLE
Synthetic Multigrid Shoebox /
DIMENS
 {nx} {ny} {nz} /
OIL
WATER
METRIC
START
 1 'JAN' 2026 /
TABDIMS
 1 1 20 20 1 20 /
WELLDIMS
 2 {nz} 2 2 /
EQLDIMS
 1 /
GRID
INIT
DX
 {n}*{LX/nx:.12g} /
DY
 {n}*{LY/ny:.12g} /
DZ
 {n}*{LZ/nz:.12g} /
TOPS
 {nx*ny}*2000 /
INCLUDE
 'PORO.INC' /
INCLUDE
 'PERMX.INC' /
INCLUDE
 'PERMY.INC' /
INCLUDE
 'PERMZ.INC' /
'''
    schedule=f'''SCHEDULE
WELSPECS
 'INJ' 'FIELD' {ii} {ij} 2005 'WATER' /
 'PROD' 'FIELD' {pi} {pj} 2005 'OIL' /
/
COMPDAT
 'INJ' {ii} {ij} 1 {nz} 'OPEN' 1* 1* 0.20 /
 'PROD' {pi} {pj} 1 {nz} 'OPEN' 1* 1* 0.20 /
/
WCONINJE
 'INJ' 'WATER' 'OPEN' 'BHP' 1* 1* 300 /
/
WCONPROD
 'PROD' 'OPEN' 'BHP' 5* 150 /
/
-- 100 report steps x 10 days = 1000 days
TSTEP
 100*10 /
'''
    return header+PHYSICS+schedule

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--grid',choices=['lf20','hf60','hf80','hf100','hf160'],required=True)
    ap.add_argument('--root',type=Path,default=Path('realizations'))
    ap.add_argument('--image',default='openporousmedia/opmreleases:latest')
    ap.add_argument('--deck-only',action='store_true')
    ap.add_argument('--overwrite-output',action='store_true')
    args=ap.parse_args()
    dest=(args.root/f'seed_{args.seed}'/args.grid).resolve()
    for name in ('PORO.INC','PERMX.INC','PERMY.INC','PERMZ.INC'):
        if not (dest/name).is_file(): ap.error(f'Missing {dest/name}; generate geology first')
    deck=dest/'SHOEBOX.DATA'
    deck.write_text(deck_text(args.grid))
    print(f'Deck: {deck}')
    nx,ny,nz=GRIDS[args.grid]
    print('Wells (1-based):', {name:well_index(*xy,nx,ny) for name,xy in WELLS.items()})
    if args.deck_only: return
    out=dest/'output'
    if out.exists() and any(out.iterdir()) and not args.overwrite_output:
        ap.error(f'Output already exists: {out}. Use --overwrite-output to rerun.')
    out.mkdir(exist_ok=True)
    cmd=['docker','run','--rm','--platform','linux/amd64',
         '-v',f'{dest}:/shared_host','-w','/shared_host',args.image,
         'flow','--output-dir=/shared_host/output','/shared_host/SHOEBOX.DATA']
    print('Running:', ' '.join(cmd),flush=True)
    subprocess.run(cmd,check=True)
    print('Simulation completed:',out)
if __name__=='__main__': main()
