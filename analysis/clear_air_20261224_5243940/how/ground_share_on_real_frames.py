"""Reflectance share (m-v)/(A-v) on real frames: where the sky gives A, and what the first look gives with and without the new prior."""
import sys,os; S='SCRATCH/'; sys.path[:0]=[S+'try']; import cv2,numpy as np; cv2.setNumThreads(1); import clear_air_atmosphere as A
from concurrent.futures import ProcessPoolExecutor
def run(f):
    v=cv2.VideoCapture(f); at=A.Atmosphere(); n=0; out=[]
    while 1:
        ok,x=v.read()
        if not ok: break
        if n%4==0:
            c=A._Cells(x); r={}
            for k,g in(('old',(0.28,0,9)),('new',(0.28,0.8,1)),('wide',(0.28,.8,9)),('hi',(0.35,.8,1))):
                A.GROUND=g; q=A.measure_globals(c); r[k]=q['airlight'][1]
            on=q['sky']<=.02; low,_=A._windows(c,on); lv=float(np.median(low[:,1])); m=float(c.mean[...,1][on].mean()); A.GROUND=(0.28,0,9)
            out.append((n,q['sky_conf']*float(np.clip((q['sky'].mean()-.03)/.08,0,1)),lv,m,r['old'],r['new'],r['wide'],r['hi']))
        n+=1
    return f,np.array(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex:
        for f,o in ex.map(run,[f'real/{c}_clean.mkv' for c in('skyline','lake','cove')]):
            s=o[:,1]>.9; n=o[:,1]<=0; rho=(o[s,3]-o[s,2])/(o[s,4]-o[s,2]); print(f,len(o),'sky frames',s.sum(),'share (m-v)/(A-v) there, quantiles 10/50/90',np.quantile(rho,[.1,.5,.9]).round(2) if s.any() else '','A',np.quantile(o[s,4],[.1,.5,.9]).round(2) if s.any() else '')
            if n.any(): print('   no sky',n.sum(),'A old/new/wide/hi medians',[np.median(o[n,k]).round(2) for k in(4,5,6,7)],'new/old quantiles',np.quantile(o[n,5]/o[n,4],[.02,.1,.5,.9,.98]).round(2),'level',np.median(o[n,2]).round(3),'mean',np.median(o[n,3]).round(3))
            np.save(f'rho_{os.path.basename(f)[:4]}.npy',o)
