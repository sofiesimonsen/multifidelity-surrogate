#!/usr/bin/env python3
"""Reproducible physical channel geology; save LF now, HF on demand.
Directional k is approximate series/parallel subcell averaging, NOT pressure-solve flow-based upscaling.
"""
import argparse
from pathlib import Path
import numpy as np

LX, LY, LZ = 1000., 1000., 50.
WELLS = {'INJ': (125., 525.), 'PROD': (875., 525.)}
GRIDS = {'lf20': (20,20,5), 'input40': (40,40,10), 'hf60': (60,60,15), 'hf80': (80,80,20), 'hf100': (100,100,25), 'hf160': (160, 160, 40),}

def parameters(seed):
    rng = np.random.default_rng(seed)
    n=4
    return dict(seed=np.int64(seed), center=rng.uniform(130,870,n),
                amplitude=rng.uniform(20,65,n), wavelength=rng.uniform(400,900,n),
                phase=rng.uniform(0,2*np.pi,n), width=rng.uniform(30,65,n),
                zphase=rng.uniform(0,2*np.pi,n),
                primary_amplitude=rng.uniform(35,75), primary_phase=rng.uniform(0,2*np.pi),
                wave=rng.normal(size=(16,3))/np.array([200.,200.,25.]),
                noise_phase=rng.uniform(0,2*np.pi,16), noise_weight=rng.normal(size=16))

def properties(x,y,z,p):
    shape=np.broadcast_shapes(x.shape,y.shape,z.shape)
    # Guaranteed physical channel through both well locations, at every depth.
    # 110 m full width gives >= ~80 m sand around well even on LF grid.
    x0=WELLS['INJ'][0]; x1=WELLS['PROD'][0]
    t=(x-x0)/(x1-x0)
    center=525. + p['primary_amplitude']*np.sin(2*np.pi*t+p['primary_phase'])*np.sin(np.pi*t) \
                 + 8*np.sin(2*np.pi*z/LZ)*np.sin(np.pi*t)
    channel=np.broadcast_to(np.abs(y-center)<=55.,shape).copy()
    for c,a,w,ph,width,zp in zip(p['center'],p['amplitude'],p['wavelength'],p['phase'],p['width'],p['zphase']):
        yc=c+a*np.sin(2*np.pi*x/w+ph)+8*np.sin(2*np.pi*z/LZ+zp)
        channel |= np.abs(y-yc)<=width/2
    noise=np.zeros(shape)
    for v,ph,wt in zip(p['wave'],p['noise_phase'],p['noise_weight']):
        noise += wt*np.cos(2*np.pi*(v[0]*x+v[1]*y+v[2]*z)+ph)
    noise /= np.sqrt(len(p['noise_weight']))
    phi=np.clip(np.where(channel,.25,.10)+.008*noise,.06,.32)
    k=np.clip(np.where(channel,2000.,20.)*np.exp(.18*noise),5.,4000.)
    return channel,phi,k

def make_grid(p,nx,ny,nz,samples):
    shape=(nz,ny,nx)
    phi=np.zeros(shape); sand=np.zeros(shape)
    rx=np.zeros((samples,samples,*shape)); ry=np.zeros_like(rx); rz=np.zeros_like(rx)
    for iz in range(samples):
        z=((np.arange(nz)+(iz+.5)/samples)*LZ/nz)[:,None,None]
        for iy in range(samples):
            y=((np.arange(ny)+(iy+.5)/samples)*LY/ny)[None,:,None]
            for ix in range(samples):
                x=((np.arange(nx)+(ix+.5)/samples)*LX/nx)[None,None,:]
                f,v,k=properties(x,y,z,p)
                phi+=v/samples**3; sand+=f/samples**3
                rx[iz,iy]+=1/k/samples
                ry[iz,ix]+=1/k/samples
                rz[iy,ix]+=1/(.1*k)/samples
    kx=(1/rx).mean(axis=(0,1)); ky=(1/ry).mean(axis=(0,1)); kz=(1/rz).mean(axis=(0,1))
    return {'poro':phi.astype('f4'),'perm':kx.astype('f4'),
            'permx':kx.astype('f4'),'permy':ky.astype('f4'),'permz':kz.astype('f4'),
            'sand_fraction':sand.astype('f4'),'facies':(sand>=.5).astype('u1')}

def write_inc(path,keyword,a):
    with path.open('w') as f:
        f.write(keyword+'\n')
        flat=a.ravel(order='C')
        for i in range(0,len(flat),8):
            f.write(' '.join(f'{v:.8g}' for v in flat[i:i+8])+'\n')
        f.write('/\n')

def generate(seed,root,grids,samples):
    folder=root/f'seed_{seed}'; folder.mkdir(parents=True,exist_ok=True)
    param_file=folder/'geological_parameters.npz'
    if param_file.exists():
        with np.load(param_file) as a: p={k:a[k] for k in a.files}
        if int(p['seed'])!=seed: raise ValueError('Saved seed mismatch')
    else:
        p=parameters(seed); np.savez_compressed(param_file,**p)
    for grid in grids:
        nx,ny,nz=GRIDS[grid]; dest=folder/grid; dest.mkdir(exist_ok=True)
        a=make_grid(p,nx,ny,nz,samples)
        for name,(xm,ym) in WELLS.items():
            i=min(nx-1,int(xm/LX*nx)); j=min(ny-1,int(ym/LY*ny))
            minimum=float(a['sand_fraction'][:,j,i].min())
            if minimum<.95:
                raise ValueError(f'{grid} seed {seed}: {name} well not fully sand (min {minimum:.2f}).')
        np.savez_compressed(dest/'geomodel.npz',**a)
        for key,kw in [('poro','PORO'),('permx','PERMX'),('permy','PERMY'),('permz','PERMZ')]:
            write_inc(dest/(kw+'.INC'),kw,a[key])
        print(f'seed={seed} {grid}: {nx}x{ny}x{nz}, mean phi={a["poro"].mean():.3f}, sand={a["sand_fraction"].mean():.3f}')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',nargs='+',type=int,required=True)
    ap.add_argument('--grids',nargs='+',choices=list(GRIDS),default=['lf20','input40'])
    ap.add_argument('--output',type=Path,default=Path('realizations'))
    ap.add_argument('--samples',type=int,default=3)
    args=ap.parse_args()
    if args.samples<1: ap.error('samples must be >= 1')
    for seed in args.seeds: generate(seed,args.output,args.grids,args.samples)
if __name__=='__main__': main()
