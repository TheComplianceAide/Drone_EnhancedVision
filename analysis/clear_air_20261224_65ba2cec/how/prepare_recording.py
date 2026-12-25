import cv2,numpy as np,subprocess,sys
name=sys.argv[1]
cap=cv2.VideoCapture(f'real/{name}.mkv'); W,H=1448,628
# final fixture: trimmed to even 1440x624 without the window border
p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s','1440x624','-r','15','-i','-','-c:v','ffv1','-level','3','-slices','16','-pix_fmt','yuv444p',f'real/{name}_clean.mkv'],stdin=subprocess.PIPE)
def fill(f,a,b,axis):
    f=f if axis==0 else f.swapaxes(0,1)
    A=f[a-2:a].astype(np.float32).mean(0); B=f[b+1:b+3].astype(np.float32).mean(0); n=b-a+2
    for k,r in enumerate(range(a,b+1)): f[r]=A+(B-A)*(k+1)/n+.5
n=0;used=0
while True:
    ok,f=cap.read()
    if not ok: break
    x=f.astype(np.int16); b,g,r=x[...,0],x[...,1],x[...,2]
    for s,e,a in ((170,175,0),(442,447,0),(482,487,1),(966,971,1)): fill(f,s,e,a)
    m=((g-np.maximum(b,r))>70)|(((np.minimum(g,r)-b)>120))
    m=cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    m=cv2.dilate(m,np.ones((7,7),np.uint8))
    if 0<m.sum()<0.05*m.size: f=cv2.inpaint(f,m,4,cv2.INPAINT_TELEA); used+=1
    p.stdin.write(f[2:626,4:1444].tobytes()); n+=1
    if n in (200,900,1100): cv2.imwrite(f'../look/{name}_c{n}.png',f[2:626,4:1444])
p.stdin.close(); p.wait(); print(name,n,used)
