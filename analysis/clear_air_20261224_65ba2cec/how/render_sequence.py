import sys,time,json; sys.path.insert(0,'SCRATCH/fz3'); sys.path.insert(0,'SCRATCH/fz3/tests'); import cv2,numpy as np,torch; torch.set_num_threads(2)
from clear_air_engine import ClearAir
import clear_air_ops as O
from metal_on_host import HostLibrary
ops=O.ShaderOps(torch.device('cpu'),HostLibrary(O.METAL))
src,a,b,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
c=cv2.VideoCapture(f'real/{src}_clean.mkv'); c.set(1,a); e=ClearAir('cpu',ops=ops); L=[]; w=cv2.VideoWriter(f'seq/{out}.avi',cv2.VideoWriter_fourcc(*'MJPG'),15,(1440,1248)); w.set(cv2.VIDEOWRITER_PROP_QUALITY,95)
for i in range(a,b):
    ok,f=c.read()
    if not ok: break
    r=e.process(f,i/15.); t=e.tone; k=e._crispness(); L.append([i,*r.air.airlight.tolist(),r.air.alpha,*r.air.plane.tolist(),r.air.sky_fraction,*r.air.ground_tau,t.pivot_in,t.pivot_out,t.slope,t.sky,r.gain,r.stacked,*k,float(r.image.mean()),float(f.mean()),e.atmosphere.jumps]); w.write(np.vstack([f,r.image]))
w.release(); json.dump(L,open(f'seq/{out}.json','w')); print('done',out,len(L))
