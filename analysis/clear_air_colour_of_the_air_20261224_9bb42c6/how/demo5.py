"""The demo of this round: real recordings with a moving line, then computed haze beside the truth."""
import cv2,numpy as np,subprocess,sys,math
from PIL import Image,ImageDraw,ImageFont
big,small=(ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',s) for s in(30,21)); BG=(18,20,23)
def text(img,items):
    im=Image.fromarray(img[:,:,::-1]); d=ImageDraw.Draw(im)
    for x,y,t,f in items: d.text((x,y),t,font=f,fill=(225,228,232))
    return np.array(im)[:,:,::-1]
o=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1600x960','-r','15','-i','-','-c:v','libx264','-preset','medium','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',sys.argv[1]],stdin=subprocess.PIPE); n=0
def put(f):
    global n; o.stdin.write(np.ascontiguousarray(f).tobytes()); n+=1
def real(src,start,first,count,title,line):
    a,b=cv2.VideoCapture(f'real/{src}_clean.mkv'),cv2.VideoCapture(f'seq/v3_{src}_{start}.avi')
    for _ in range(start+first): a.grab()
    for _ in range(first): b.grab()
    page=text(np.full((960,1600,3),BG[::-1],np.uint8),[(24,22,title,big),(24,66,line,small),(24,815,'Untouched',small),(1470,815,'Clear Air',small)])
    for k in range(count):
        x,y=(cv2.resize(c.read()[1],(1600,694),interpolation=cv2.INTER_AREA) for c in(a,b)); cut=int(1600*(.5-.46*math.cos(2*math.pi*k/150))); f=page.copy(); f[110:804]=y; f[110:804,:cut]=x[:,:cut]; f[110:804,max(cut-1,0):cut+1]=235; put(f)
def four(name,labels,loops=2):
    P=[f'panel/{k}_{name}.avi' for k in('raw','v3','base','true')]; F=[]
    for p in P:
        c=cv2.VideoCapture(p); L=[]
        while True:
            ok,x=c.read()
            if not ok: break
            L.append(x)
        F.append(L)
    page=np.full((960,1600,3),BG[::-1],np.uint8); page=text(page,[(14,2,labels[0],small),(814,2,labels[1],small),(14,482,labels[2],small),(814,482,labels[3],small)])
    for _ in range(loops):
        for q in zip(*F):
            f=page.copy(); f[30:480,:800]=q[0]; f[30:480,800:]=q[1]; f[510:960,:800]=q[2]; f[510:960,800:]=q[3]; put(f)
real('cove',700,0,240,'Your lake recording','Replay of your screen recording, not live. The arrow and circle are part of that recording.')
real('skyline',0,0,600,'Forest, zoom to the barn, and along the horizon','The whole stretch, nothing cut out.')
O=('Clear Air now','Clear Air this morning','The real clear scene')
four('field_heavy_zoom',('Zoomed in, haze computed, half speed. A place never used before',*O))
four('soil_smoke_zoom',('Zoomed in, smoke computed, half speed. A place never used before',*O))
four('coast_smoke_zoom',('Smoke over dry grass (computed), half speed',*O))
four('pitch_smoke_zoom',('Weak spot: smoke over a plain lawn (computed), half speed','Clear Air now: still too green',*O[1:]))
four('rally_light_zoom',('Weak spot: pale gravel in light haze (computed), half speed','Clear Air now: too dark, same as before',*O[1:]))
o.stdin.close(); assert o.wait()==0; print('frames',n,'seconds',round(n/15,1))
