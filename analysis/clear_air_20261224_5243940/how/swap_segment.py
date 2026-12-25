"""Puts the smoke segment made with the newer code into the finished demo (frames 1300 to 1374)."""
import cv2,numpy as np,subprocess,sys
from PIL import Image,ImageDraw,ImageFont
s=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',21)
def strip(img,text,y):
    im=Image.new('RGB',(1600,30),(18,20,23)); d=ImageDraw.Draw(im)
    for x,t in zip((14,814),text): d.text((x,2),t,font=s,fill=(225,228,232))
    img[y:y+30]=np.array(im)[:,:,::-1]; return img
a,b=cv2.VideoCapture(sys.argv[1]),cv2.VideoCapture('demo3/proof_smokezoom.avi'); n=k=0
o=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1600x960','-r','15','-i','-','-c:v','libx264','-preset','medium','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',sys.argv[2]],stdin=subprocess.PIPE)
while True:
    ok,f=a.read()
    if not ok: break
    if 1300<=n<1375:
        ok,f=b.read(); assert ok; k+=1
        f=strip(strip(f,('Zoomed into smoke, no sky, half speed (computed)','Clear Air: colours close, thickest smoke only thinned'),0),('Textbook haze removal (dark channel)','The real clear scene'),480)
    o.stdin.write(f.tobytes()); n+=1
o.stdin.close(); assert o.wait()==0 and k==75 and not b.read()[0]; print('frames',n,'replaced',k)
