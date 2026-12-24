"""The air's colour slid from the truth towards what the dark level shows: which colour gives the best picture?"""
import sys; S='SCRATCH/'; sys.path.insert(0,S+'now2'); import numpy as np,cv2,pickle,glob,os,multiprocessing as mp
def one(f):
    import torch; torch.set_num_threads(1); cv2.setNumThreads(1); import clear_air_validation as V, clear_air_atmosphere as M; from clear_air_engine import ClearAir
    n=os.path.basename(f)[:-4]; d=pickle.load(open(f,'rb')); D,T,t,K=d['frames'][1]; g=cv2.erode((~K).astype(np.uint8),np.ones((9,9),np.uint8))>0; g[:8]=g[-8:]=False; g[:,:8]=g[:,-8:]=False; t3=np.repeat(t.astype(np.float32)[...,None],3,2); A=np.log(d['A'][[0,2]]/d['A'][1]); real=M.air_colour; out=[]
    for c in(None,0.,.25,.5,.75,1.):
        for doubt in(.05,0.):
            if doubt==0. and c not in(0.,1.): continue
            M.COLOUR_DOUBT=(doubt,.6)
            def fake(seen,error,ground,veil,known=None,c=c):
                if seen is None or c is None: return real(seen,error,ground,veil,known)
                return (1-c)*A+c*(seen-M.added_colour(np.zeros(2),1.3,veil)),(1-c)*d['alpha']+c*1.3
            M.air_colour=fake; e=ClearAir('cpu'); o=e.process(D,0.).image; r=V.score(o,T,t3,g); q=[r[z] for z in('near','middle') if z in r]; out.append((c,doubt,np.mean([x['psnr_as_shown'] for x in q]),np.mean([x['colour_error_as_shown'] for x in q])))
    M.air_colour=real; return n,out
if __name__=='__main__':
    F=[f'bench/{p}_{a}_zoom.pkl' for p in('pitch','earth','track','palms','reef','football','road','meadow','dryfield','lawn','forest','houses','lane','shore','coast') for a in('light','heavy','smoke')]
    with mp.get_context('spawn').Pool(4) as p: R=p.map(one,F)
    pickle.dump(R,open('slide.pkl','wb')); print('colour error (near and middle), zoom: now2 | true colour, 1/4, 1/2, 3/4, all the way to what is seen || without greying: true, seen')
    for n,o in R: k={(a,b):(p,c) for a,b,p,c in o}; print(f'{n:20}',f'{k[None,.05][1]:5.1f} |',*[f'{k[c,.05][1]:5.1f}' for c in(0.,.25,.5,.75,1.)],'||',*[f'{k[c,0.][1]:5.1f}' for c in(0.,1.)],'   dB',f'{k[None,.05][0]:5.1f} |',*[f'{k[c,.05][0]:5.1f}' for c in(0.,.25,.5,.75,1.)])
    for a in('light','heavy','smoke','zoom'): Q=[{(x,y):(p,c) for x,y,p,c in o} for n,o in R if a in n]; print(a,'mean colour',np.mean([q[None,.05][1] for q in Q]).round(2),'|',*[np.mean([q[c,.05][1] for q in Q]).round(2) for c in(0.,.25,.5,.75,1.)],'dB',np.mean([q[None,.05][0] for q in Q]).round(2),'|',*[np.mean([q[c,.05][0] for q in Q]).round(2) for c in(0.,.25,.5,.75,1.)])
