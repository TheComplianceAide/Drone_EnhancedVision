import sys; S='SCRATCH/'; sys.path.insert(0,S+'fz5'); import cv2,numpy as np,torch; torch.set_num_threads(1)
import clear_air_validation as V
from PIL import Image,ImageDraw,ImageFont
import glob
F=ImageFont.truetype(sys.argv[2] if len(sys.argv)>2 else 'DejaVuSans.ttf',22)
def strip(l,r):
    im=Image.new('RGB',(1600,30),(18,20,23)); d=ImageDraw.Draw(im); d.text((14,2),l,font=F,fill=(225,228,232)); d.text((814,2),r,font=F,fill=(225,228,232)); return np.array(im)[:,:,::-1]
air=sys.argv[1]; clip='truth/houses.mkv' if air=='smoke' else 'truth2/lane.mkv'; truth=V.read_clip(clip,0.0,114)
from pathlib import Path
hazy,_,_,_,_=V.put_behind_air(truth,air,7+sum(map(ord,air)),(slice(None),slice(None))); dec,cmd=V.through_link(hazy,Path(f'demo3/truth_{air}_long.mp4')); print(cmd)
m=V.make_methods('cpu',False,['dark_channel','clear_air']); print(list(m),len(truth),len(dec))
w=cv2.VideoWriter(f'demo3/proof_{air}.avi',cv2.VideoWriter_fourcc(*'MJPG'),15,(1600,960)); w.set(cv2.VIDEOWRITER_PROP_QUALITY,97)
a=strip('Hazy video in (haze computed over a clear clip)','Clear Air'); b=strip('Textbook haze removal (dark channel)','The real clear scene')
sz=lambda f:cv2.resize(f,(800,450),interpolation=cv2.INTER_AREA)
for i,(t,d) in enumerate(zip(truth,dec)):
    c=m['clear_air'](d,i/30.0); k=m['dark_channel'](d,i/30.0)
    w.write(np.vstack([a,np.hstack([sz(d),sz(c)]),b,np.hstack([sz(k),sz(t)])]))
w.release()
