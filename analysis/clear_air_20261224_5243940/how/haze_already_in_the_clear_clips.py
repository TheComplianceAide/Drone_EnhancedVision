import sys; S='SCRATCH/'; sys.path[:0]=[S+'fz6',S+'scripts','REPO']; 
import cv2,numpy as np,torch; torch.set_num_threads(4); import clear_air_atmosphere as A, clear_air_validation as V, clear_air_engine as E, clear_air_ops as O; from metal_on_host import HostLibrary
Y=np.array([.0722,.7152,.2126])
for c in('forest','houses','ranch','lane','shore'):
    for v in('wide','zoom'):
        z=np.load(f'qa/{c}_light_{v}.npz'); r=np.ascontiguousarray(z['r']); cells=A._Cells(r); g=cv2.resize(z['g'].astype(np.uint8),cells.shape[::-1],interpolation=cv2.INTER_NEAREST)>0
        wide=A._erode(cells.dark,3)[...,1][g]; s=A.solve(r); print(f"clear clip {c} {v}: dark level quantiles 10/50/90 {np.quantile(wide,[.1,.5,.9]).round(3)} mean {cells.mean[...,1][g].mean():.3f}; veil the solver sees in the clear clip {np.quantile(s.veil[g],[.1,.5,.9]).round(2)}",end=' | ')
        for a in('light','heavy'):
            z=np.load(f'qa/{c}_{a}_{v}.npz'); d=np.ascontiguousarray(z['d']); s=A.solve(d); t=1-z['t'].astype(np.float32)[...,1]; tv=cv2.resize(t,s.veil.shape[::-1],interpolation=cv2.INTER_AREA); L=s.veil*s.airlight[1]; Lt=tv*float(z['A'][1]); print(a,'light added est-true',np.quantile((L-Lt)[g],[.1,.5,.9]).round(3),'true',np.median(Lt[g]).round(3),end=' ')
        print()
