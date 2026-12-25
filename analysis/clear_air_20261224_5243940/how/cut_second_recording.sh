R=REPO; P=$R/.venv/bin/python; W=$PWD/real; O=$R/.git/lfs/objects
truncate -s 8017429295 $W/m20.mov; dd if=$O/d7/fa/d7faa71494315d9f9d74821ab85ce7253df3e6e15db286baebf070693c965d19 of=$W/m20.mov bs=1M seek=6000 conv=notrunc status=none; dd if=$O/c7/05/c705d0f4893da3777eafcd824f2cbbf17732439c4b981064ad4eac1a70c07f64 of=$W/m20.mov bs=1M seek=7500 conv=notrunc status=none
$P - <<'Y'
import struct,os
p='real/m20.mov'; n=os.path.getsize(p); s5=5*1500*2**20; f=open(p,'r+b'); f.seek(s5); d=f.read(); i=d.rfind(b'moov')
while i>0:
    sz=struct.unpack('>I',d[i-4:i])[0]; pos=s5+i-4
    if pos+sz==n or sz>1e5: break
    i=d.rfind(b'moov',0,i)
f.seek(0); f.write(struct.pack('>I',20)+b'ftypqt  \x00\x00\x00\x00qt  '+struct.pack('>I',1)+b'mdat'+struct.pack('>Q',pos-20)); f.close()
Y
ffmpeg -v error -y -ss 943 -t 80 -i real/m20.mov -vf 'crop=1448:628:40:506,fps=15,format=yuv420p' -an -c:v ffv1 -level 3 -slices 16 real/skyline.mkv; ffmpeg -v error -y -ss 1030 -t 165 -i real/m20.mov -vf 'crop=1448:628:40:506,fps=15,format=yuv420p' -an -c:v ffv1 -level 3 -slices 16 real/cove.mkv; rm real/m20.mov
$P $R/analysis/clear_air_20261224_65ba2cec/how/prepare_recording.py skyline; $P $R/analysis/clear_air_20261224_65ba2cec/how/prepare_recording.py cove; echo ready
