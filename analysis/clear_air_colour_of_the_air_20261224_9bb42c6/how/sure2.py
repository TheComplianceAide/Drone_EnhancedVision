"""How wrong the colour of the added light is, against what the picture says about how well it can be known."""
import sys; S='SCRATCH/'; sys.path.insert(0,S+'now2'); import numpy as np,cv2,pickle,glob,os,math,multiprocessing as mp
def one(f):
    cv2.setNumThreads(1); import clear_air_atmosphere as M
    n=os.path.basename(f)[:-4]; d=pickle.load(open(f,'rb')); D,T,t,K=d['frames'][1]; a=M.solve(D); c=M._Cells(D); low,con,light=M._windows(c,a.sky<=.02)
    if len(low)<20: return None
    tt=1-float(np.median(t[~K])); G=(M.WAVELENGTH_BGR[1]/M.WAVELENGTH_BGR)**d['alpha']; s=d['A']*(1-(1-tt)**G); true=np.log(s[[0,2]]/s[1]); A=np.asarray(a.airlight,float)
    return dict(n=n,low=low,light=light,true=true,sky=a.sky_fraction,lost=a.lost if hasattr(a,'lost') else -1,typical=float(np.clip(np.median(low[:,1])/A[1],.02,.9)),known=np.log(A[[0,2]]/A[1]) if a.sky_fraction>.1 else None,A=A,alpha=a.alpha)
if __name__=='__main__':
    with mp.get_context('spawn').Pool(4) as p: r=[x for x in p.imap(one,sorted(glob.glob('bench/*.pkl'))) if x]
    pickle.dump(r,open('sure2.pkl','wb')); print(len(r))
