"""Zoomed smoke in motion (75 frames): how much the cleared picture's brightness and colour move from frame to frame."""
import sys; D,S=sys.argv[1],'SCRATCH/'; sys.path[:0]=[D,S+'fz6/tests',S+'fz6']; import cv2,numpy as np,torch; torch.set_num_threads(2)
import clear_air_engine as E, clear_air_ops as O; from metal_on_host import HostLibrary
c=cv2.VideoCapture('demo3/truth_smokezoom_long.mp4'); e=E.ClearAir('cpu',ops=O.ShaderOps(torch.device('cpu'),HostLibrary(O.METAL))); r=[]; i=0
while True:
    ok,f=c.read()
    if not ok: break
    h,w=f.shape[:2]; y=int(h*.45)//2*2; f=np.ascontiguousarray(f[y:y+h//2,w//4:w//4+w//2]); o=e.process(f,i/30.).image; a=e.atmosphere.last.airlight; r.append([f.mean(),o.mean(),*(o.reshape(-1,3).mean(0)),a[1],a[0]/a[2]]); i+=1
r=np.array(r); d=np.abs(np.diff(r[:,:2],axis=0)); print(sys.argv[2],'frames',i,'brightness step untouched max',d[:,0].max().round(2),'cleared max',d[:,1].max().round(2),'at',int(d[:,1].argmax())+1,'median',np.median(d[:,1]).round(3)); q=[0,1,2,4,8,16,32,74]
print('  frame',q); print('  mean brightness',r[q,1].round(1)); print('  blue / red of the picture',(r[q,2]/r[q,4]).round(2)); print('  air brightness',r[q,5].round(3)); print('  air blue / red (true 0.64)',r[q,6].round(2))
