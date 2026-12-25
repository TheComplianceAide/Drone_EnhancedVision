import sys; S='SCRATCH/'; sys.path.insert(0,S+'now2'); import numpy as np,pickle,math; import clear_air_atmosphere as M
C=pickle.load(open('sure2.pkl','rb')); T=[]
for c in C:
    m,s,g=M.veil_colour(c['low'],c['light']); A=c['known'] if c['known'] is not None else np.log(c['A'][[0,2]]/c['A'][1]); used=A+M.added_colour(np.zeros(2),c['alpha'],c['typical']); usual=M.AIR_COLOUR[[0,2]]+M.added_colour(np.zeros(2),1.3,c['typical']); e=np.abs(used-c['true']).max(); T.append((c['n'].split('_')[0],e,np.abs(usual-c['true']).max()))
    if c['n'].startswith(('football','dryfield','road')): print(f"{c['n']:22} true {c['true'][0]:+.2f} {c['true'][1]:+.2f} seen {m[0]:+.2f} {m[1]:+.2f} +-{s:.2f} used {used[0]:+.2f} {used[1]:+.2f} off {e:.2f} | ground {g[0]:+.2f} {g[1]:+.2f} | veil {c['typical']:.2f} exponent {c['alpha']:.2f} sky {c['sky']:.2f} airlight {A[0]:+.2f} {A[1]:+.2f}")
for p in sorted({t[0] for t in T}): q=np.array([t[1:] for t in T if t[0]==p]); print(p,'rms now2, usual haze',np.sqrt((q**2).mean(0)).round(3))
