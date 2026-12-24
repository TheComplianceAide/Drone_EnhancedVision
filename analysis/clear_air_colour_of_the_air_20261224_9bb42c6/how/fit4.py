import sys; sys.path.insert(0,'SCRATCH/scripts'); from fit3 import *
from multiprocessing import Pool
for p in P:
    own=p['light']-p['low']; g=np.log(np.maximum(own[:,[0,2]],1e-6)/np.maximum(own[:,1:2],1e-6)); p['var']=float(np.hypot(*(1.48*np.median(np.abs(g-np.median(g,0)),0)))); q=np.log(np.maximum(p['low'][:,[0,2]],1e-6)/np.maximum(p['low'][:,1:2],1e-6)); p['varlow']=float(np.hypot(*(1.48*np.median(np.abs(q-np.median(q,0)),0)))); p['near']=float(np.hypot(*(p['g']-p['m'])))
def go(j):
    k,mode,scale=j; o=[]
    for p in P:
        h=p['var'] if mode=='var' else p['near'] if mode=='near' else None
        pc=k[5] if h is None else k[5]*math.exp(-.5*(h/scale)**2) if mode=='near' else k[5]/(1+(h/scale)**4); o.append(np.abs(colour(p,(*k[:5],pc,*k[6:]))-p['true']).max())
    return np.array(o)
if __name__=='__main__':
    for q in sorted(set(pl)): Q=[p for p in P if p['n'].startswith(q+'_')]; print(f"{q:7} variety {np.median([p['var'] for p in Q]):.2f} ({min(p['var'] for p in Q):.2f} to {max(p['var'] for p in Q):.2f}) | seen to ground {np.median([p['near'] for p in Q]):.2f}")
    J=[((e,.05,so,gr,po,pc,sc,lam),m,s) for e in(.08,.12) for so in(.2,.3) for gr in(.04,.06) for po in(.05,.1,.2) for pc in(.1,.2,.4,.7) for sc in(.1,.15,.25) for lam in(.3,.5,1.) for m,s in(('no',0),('var',.2),('var',.3),('near',.2),('near',.35))]
    with Pool(4) as w: T=np.array(w.map(go,J,chunksize=8))
    r=np.array([rms(t) for t in T]); bal=np.array([math.sqrt(np.mean([rms(t[pl==q])**2 for q in set(pl)])) for t in T]); o=np.argsort(bal); [print(J[i],'rms',round(r[i],4),'nine',round(rms(T[i][~new5]),4),'five',round(rms(T[i][new5]),4),'every place counted once',round(bal[i],4)) for i in o[:8]]
    for m in('no','var','near'): i=min((i for i in range(len(J)) if J[i][1]==m),key=lambda i:bal[i]); print(m,J[i],round(bal[i],4))
    lo=np.zeros(len(P)); names=sorted(set(pl))
    for q in names: i=min(range(len(J)),key=lambda i:np.mean([rms(T[i][pl==z])**2 for z in names if z!=q])); lo[pl==q]=T[i][pl==q]; print(q,J[i],round(rms(T[i][pl==q]),3))
    print('left out',round(rms(lo),4),'nine',round(rms(lo[~new5]),4),'five',round(rms(lo[new5]),4)); i=o[0]; [print(P[j]['n'],round(T[i][j],2),'code now',round(old[j],2)) for j in np.argsort(-T[i])[:12]]
