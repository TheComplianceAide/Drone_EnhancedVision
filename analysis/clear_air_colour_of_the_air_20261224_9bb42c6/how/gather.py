"""Hazy, linked, decoded frames with their truth, kept for quick tests."""
import sys; S='SCRATCH/'; sys.path.insert(0,S+'base')
import numpy as np,cv2,os,pickle,multiprocessing as mp; from pathlib import Path; import clear_air_validation as V
def one(j):
    clip,air,view=j; cv2.setNumThreads(1); out=Path(f'bench/{clip}_{air}_{view}.pkl')
    if out.exists(): return
    T=V.read_clip(f'clips/{clip}.mkv',0.0,26); hh,ww=T[0].shape[:2]; part=(slice(None),slice(None))
    if view=='zoom': part=(slice(int(hh*.45)//2*2,int(hh*.45)//2*2+hh//2),slice(ww//4,ww//4+ww//2))
    H,L,K,A,al=V.put_behind_air(T,air,7+sum(map(ord,air)),part); D,_=V.through_link(H,f'bench/{clip}_{air}_{view}.mp4'); os.remove(f'bench/{clip}_{air}_{view}.mp4')
    pickle.dump(dict(A=A,alpha=al,frames=[(np.ascontiguousarray(D[i][part]),np.ascontiguousarray(T[i][part]),np.ascontiguousarray(L[i][part][...,1]),np.ascontiguousarray(K[i][part])) for i in(4,24)]),open(out,'wb'))
if __name__=='__main__':
    C=sys.argv[1].split(','); J=[(c,a,v) for c in C for a in sys.argv[2].split(',') for v in('wide','zoom')]
    with mp.get_context('spawn').Pool(4) as p:
        for _ in p.imap_unordered(one,J): pass
    print(len(J),'cases',sum(f.stat().st_size for f in Path('bench').glob('*'))>>20,'MB')
