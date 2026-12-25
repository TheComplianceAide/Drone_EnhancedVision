"""One version of the code over one clip with computed haze: input, output and truth as videos."""
import sys; V_,clip,air,view,n=sys.argv[1:5]+[int(sys.argv[5])]; S='SCRATCH/'.replace('SCRATCH','SCRATCH'); sys.path[:0]=[S+V_,S+V_+'/tests']
import cv2,numpy as np,torch,os; torch.set_num_threads(1); cv2.setNumThreads(1); import clear_air_validation as V; from clear_air_engine import ClearAir; import clear_air_ops as O; from metal_on_host import HostLibrary
T=V.read_clip(f'clips/{clip}.mkv',0.0,n); h,w=T[0].shape[:2]; part=(slice(None),slice(None))
if view=='zoom': part=(slice(int(h*.45)//2*2,int(h*.45)//2*2+h//2),slice(w//4,w//4+w//2))
H,L,K,A,al=V.put_behind_air(T,air,7+sum(map(ord,air)),part); D,_=V.through_link(H,f'panel/{V_}_{clip}_{air}_{view}.mp4'); os.remove(f'panel/{V_}_{clip}_{air}_{view}.mp4')
e=ClearAir('cpu',ops=O.ShaderOps(torch.device('cpu'),HostLibrary(O.METAL)))
def wr(k): o=cv2.VideoWriter(f'panel/{k}_{clip}_{air}_{view}.avi',cv2.VideoWriter_fourcc(*'MJPG'),15,(800,450)); o.set(cv2.VIDEOWRITER_PROP_QUALITY,97); return o
W=[wr(V_)]+([wr('raw'),wr('true')] if V_=='v3' else [])
for i in range(n):
    d=np.ascontiguousarray(D[i][part]); X=[e.process(d,i/30.).image]+([d,np.ascontiguousarray(T[i][part])] if len(W)>1 else [])
    for o,x in zip(W,X): o.write(cv2.resize(x,(800,450),interpolation=cv2.INTER_AREA))
[o.release() for o in W]; print('done',*sys.argv[1:])
