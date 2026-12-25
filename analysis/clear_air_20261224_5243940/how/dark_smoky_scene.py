import sys; sys.path[:0]=[sys.argv[1],'REPO']; import numpy as np, clear_air_atmosphere as A, clear_air_selftest as s
smoke=np.array((.35,.45,.55),np.float32); up=np.linspace(1,0,216)[:,None]; tau=np.repeat(.5+.8*up**2,384,axis=1).astype(np.float32)
for e in(.2,.35,.6,1.):
    J=e*s.ground(seed=3,h=216,w=384,margin=24)[24:-24,24:-24]; f,_=s.behind_air(J,tau,air=e*smoke); a=A.solve(f).airlight; print(e,(a/(e*smoke)).round(2),round(a[0]/a[2],2))
