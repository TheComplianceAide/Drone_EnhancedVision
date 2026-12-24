"""The zoomed smoke case of the scores (tuned_metered, forest, smoke, zoom), as video."""
import sys; S='SCRATCH/'; sys.path.insert(0,S+'fz5'); import cv2,numpy as np,torch; torch.set_num_threads(3)
import clear_air_validation as V
from pathlib import Path
truth=V.read_clip('truth/forest.mkv',0.0,75); h,w=truth[0].shape[:2]; y=int(h*.45)//2*2; part=(slice(y,y+h//2),slice(w//4,w//4+w//2))
hazy,_,_,_,_=V.put_behind_air(truth,'smoke',7+sum(map(ord,'smoke')),part); dec,cmd=V.through_link(hazy,Path('demo3/truth_smokezoom_long.mp4'))
m=V.make_methods('cpu',False,['dark_channel','clear_air']); sz=lambda f:cv2.resize(f,(800,450),interpolation=cv2.INTER_AREA); s=np.zeros((30,1600,3),np.uint8)
o=cv2.VideoWriter('demo3/proof_smokezoom.avi',cv2.VideoWriter_fourcc(*'MJPG'),15,(1600,960)); o.set(cv2.VIDEOWRITER_PROP_QUALITY,97)
for i,(t,d) in enumerate(zip(truth,dec)):
    t,d=(np.ascontiguousarray(f[part]) for f in(t,d)); c=m['clear_air'](d,i/30.0); k=m['dark_channel'](d,i/30.0); o.write(np.vstack([s,np.hstack([sz(d),sz(c)]),s,np.hstack([sz(k),sz(t)])]))
o.release(); print(cmd,len(dec))
