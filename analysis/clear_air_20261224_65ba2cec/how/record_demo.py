"""Records the real app window over real footage.  The Metal kernels run here as C++ on the CPU."""
import sys,json; S='SCRATCH/'; sys.path[:0]=[S+'fz3',S+'fz3/tests']; import cv2,numpy as np,torch; torch.set_num_threads(1)
import clear_air_app as app, clear_air_engine as E, clear_air_ops as O
from metal_on_host import HostLibrary
E.best_ops=lambda dev: (O.ShaderOps(torch.device('cpu'),HostLibrary(O.METAL)),None)
SEG={
 'h_cove':('cove',56.0,135,'raw',[dict(t=0.3,wipe=1.0),dict(t=2.0,wipe=0.0,over=2.5),dict(t=7.0,wipe=0.5,over=1.2)]),
 'a_lake':('lake',2.0,165,'raw',[dict(t=0.3,wipe=1.0),dict(t=2.0,wipe=0.0,over=3.0),dict(t=8.0,wipe=0.5,over=1.2)]),
 'b_zoom':('skyline',6.0,150,'compare',[]),
 'c_barn':('skyline',16.0,120,'clear',[dict(t=x,key='space') for x in(1.5,3,4.5,6)]),
 'd_boats':('skyline',46.4,180,'compare',[dict(t=0.3,wipe=1.0),dict(t=1.5,wipe=0.0,over=3.5)]),
 'p_pan':('skyline',36.5,120,'compare',[]),
 'e_clear':('lake',53.6,75,'compare',[]),
 'f_far':('skyline',0.0,75,'compare',[]),
 'g_damage':('lake',48.6,60,'compare',[]),
 'z_out':('skyline',29.6,60,'compare',[]),
}
for name in (sys.argv[1:] or SEG):
    clip,start,n,mode,ev=SEG[name]; open(f'demo2/{name}.json','w').write(json.dumps(ev))
    r=app.run(app.build_parser().parse_args(['--source',f'real/{clip}_clean.mkv','--start-pts',str(start),'--headless','--device','cpu','--max-frames',str(n),'--mode',mode,'--record',f'demo2/{name}.mp4','--record-fps','15','--script',f'demo2/{name}.json','--output-dir',f'demo2/{name}_receipt']))
    print(name,r['frames_processed'],r['frame_ms'],flush=True)
