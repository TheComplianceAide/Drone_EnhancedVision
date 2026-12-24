import cv2,numpy as np,subprocess
from PIL import Image,ImageDraw,ImageFont
B=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',30); s=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',21)
def bar(img,text,sub=''):
    im=Image.fromarray(img[:98,:,::-1].copy()); d=ImageDraw.Draw(im); d.text((16,14 if sub else 30),text,font=B,fill=(238,240,242)); d.text((16,56),sub,font=s,fill=(160,168,176)); img[:98]=np.array(im)[:,:,::-1]; return img
def strip(img,text,y=0):
    im=Image.new('RGB',(1600,30),(18,20,23)); d=ImageDraw.Draw(im)
    for x,t in zip((14,814),text): d.text((x,2),t,font=s,fill=(225,228,232))
    img[y:y+30]=np.array(im)[:,:,::-1]; return img
P=(('Hazy video in, half speed (haze computed over a clear clip)','Clear Air'),('Textbook haze removal (dark channel)','The real clear scene'))
SEQ=[('h_cove.mp4','Your lake recording, through the app','Replay of your screen recording, not live. The arrow and the green marks are part of that recording.'),
 ('proof_heavy.avi',None,None),
 ('b_zoom.mp4','Zooming in on the barn','Left untouched, right cleared.'),
 ('d_boats.mp4','Boats on the lake','Boats stay sharp. Very faint, slow things can be weakened (switch Steady off).'),
 ('c_barn.mp4','Space bar: untouched and back','The seam and blocks in the trees are link damage. They are in the untouched picture too.'),
 ('p_pan.mp4','Panning along the horizon',''),
 ('live.mp4','Live over RTMP (your recording sent as a stream), signal cut on purpose','It dims, says how old the picture is, and comes back by itself. Slow here: this computer has no Apple GPU.'),
 ('e_clear.mp4','Clear weather','It says Clear air and hardly touches the picture.'),
 ('proof_smoke.avi','smoke',None),
 ('z_out.mp4','Weak spot: a very fast zoom out','The far edge is too bright for a moment and the trees turn bluish.'),
 ('g_damage.mp4','Weak spot: lost video data and a jump','The greens are too strong for about a second.'),
 ('proof_smokezoom.avi','smokezoom',None),
 ('proof_patchy.avi','fog',None)]
out=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1600x960','-r','15','-i','-','-c:v','libx264','-preset','slow','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart','demo3/Clear_Air_demo.mp4'],stdin=subprocess.PIPE)
t=0
for f,a,b in SEQ:
    c=cv2.VideoCapture('demo3/'+f); n=0
    while True:
        ok,i=c.read()
        if not ok: break
        assert i.shape==(960,1600,3),i.shape
        if f.startswith('proof'):
            q=P[0] if a is None else ('Smoke without a skyline, half speed (computed over a clear clip)','Clear Air') if a=='smoke' else ('Weak spot: zoomed into smoke, no sky, half speed (computed)','Clear Air tints it ochre; the far part is worse than untouched') if a=='smokezoom' else ('Weak spot: drifting fog banks, half speed (computed)','Clear Air thins them, it does not remove them')
            i=strip(strip(i,q),P[1],480)
        else: i=bar(i,a,b)
        out.stdin.write(i.tobytes()); n+=1
    print(round(t/15,1),'s',f,n); t+=n
e=np.full((960,1600,3),(23,20,18),np.uint8); im=Image.fromarray(e); d=ImageDraw.Draw(im)
for k,l in enumerate(['Recorded from the real app window, on replayed footage, on a computer without an Apple GPU.','Not yet run on your MacBook. Not yet flown.','The green marks an older app had drawn into your recordings were mostly painted over before the test.','','Clear clips in the comparisons: YouTube-UGC dataset, Vlog_1080P-2cda and Vlog_2160P-0577,','CC BY 4.0. Haze and smoke were added.']): d.text((90,320+k*50),l,font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',26),fill=(225,228,232))
for _ in range(60): out.stdin.write(np.array(im).tobytes())
out.stdin.close(); assert out.wait()==0; print('total',t/15+4)
