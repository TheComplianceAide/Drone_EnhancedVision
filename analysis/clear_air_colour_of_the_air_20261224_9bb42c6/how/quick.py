"""One frame per case through the whole engine: PSNR and colour error as shown."""
import sys; V_=sys.argv[1]; S='SCRATCH/'; sys.path.insert(0,S+V_)
import numpy as np,cv2,pickle,glob,os,json,multiprocessing as mp
def one(f):
    import torch; torch.set_num_threads(1); cv2.setNumThreads(1); import clear_air_validation as V; from clear_air_engine import ClearAir
    d=pickle.load(open(f,'rb')); D,T,t,K=d['frames'][1]; o=ClearAir('cpu').process(D,0.0).image; g=cv2.erode((~K).astype(np.uint8),np.ones((9,9),np.uint8))>0; g[:8]=g[-8:]=False; g[:,:8]=g[:,-8:]=False; t3=np.repeat(t.astype(np.float32)[...,None],3,2)
    r=V.score(o,T,t3,g); u=V.score(D,T,t3,g); n=os.path.basename(f)[:-4]; h,w=o.shape[:2]; cv2.imwrite(f'pics/{V_}_{n}.jpg',cv2.resize(o,(960,960*h//w),interpolation=cv2.INTER_AREA))
    if V_=='base':
        for k,x in(('raw',D),('true',T)): cv2.imwrite(f'pics/{k}_{n}.jpg',cv2.resize(x,(960,960*h//w),interpolation=cv2.INTER_AREA))
    return n,{z:[r[z][k] for k in('psnr_as_shown','colour_error_as_shown','psnr')]+[u[z]['psnr_as_shown'],u[z]['colour_error_as_shown']] for z in r}
if __name__=='__main__':
    os.makedirs('pics',exist_ok=True)
    import re; F=[f for f in sorted(glob.glob('bench/*.pkl')) if len(sys.argv)<3 or re.search(sys.argv[2],f)]
    with mp.get_context('spawn').Pool(4) as p: r=dict(p.imap_unordered(one,F))
    json.dump(r,open(f'quick_{V_}.json','w'))
