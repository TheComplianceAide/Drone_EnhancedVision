"""Real recordings through one version of the code: brightness, colour and air frame by frame."""
import sys,json; V,src,a,b=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); S='SCRATCH/'; sys.path[:0]=[S+V,S+V+'/tests']; import cv2,numpy as np,torch; torch.set_num_threads(1); cv2.setNumThreads(1)
from clear_air_engine import ClearAir; import clear_air_ops as O; from metal_on_host import HostLibrary
c=cv2.VideoCapture(f'real/{src}_clean.mkv'); [c.grab() for _ in range(a)]; e=ClearAir('cpu',ops=O.ShaderOps(torch.device('cpu'),HostLibrary(O.METAL))); L=[]
w=cv2.VideoWriter(f'seq/{V}_{src}_{a}.avi',cv2.VideoWriter_fourcc(*'MJPG'),15,(1440,624)); w.set(cv2.VIDEOWRITER_PROP_QUALITY,95)
lab=lambda x:cv2.cvtColor(cv2.resize(x,(180,78),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2LAB).astype(float)[...,1:].mean((0,1)).round(2).tolist()
for i in range(a,b):
    ok,f=c.read()
    if not ok: break
    r=e.process(f,i/15.); L.append([i,float(f.mean()),float(r.image.mean()),*lab(f),*lab(r.image),*np.asarray(r.air.airlight,float).round(4).tolist(),round(r.air.alpha,3),round(r.air.sky_fraction,3)]); w.write(r.image)
w.release(); json.dump(L,open(f'seq/{V}_{src}_{a}.json','w')); print('done',V,src,len(L))
