"""The same clip as a camera closed down by two stops would have recorded it."""
import sys; sys.path[:0]=[sys.argv[3]]; import cv2,numpy as np,subprocess; import clear_air_validation as V
a,b=sys.argv[1:3]; F=V.read_clip(a,0.0,60); h,w=F[0].shape[:2]; lut=np.clip(V.encode_transfer(V.decode_transfer(np.arange(256)/255.)*0.25)*255+.5,0,255).astype(np.uint8)
p=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r','30','-i','-','-c:v','ffv1','-level','3','-pix_fmt','yuv444p',b],stdin=subprocess.PIPE)
for f in F: p.stdin.write(cv2.LUT(f,lut).tobytes())
p.stdin.close(); assert p.wait()==0; print(b,len(F),(h,w),'mean',F[0].mean().round(1),'->',cv2.LUT(F[0],lut).mean().round(1))
