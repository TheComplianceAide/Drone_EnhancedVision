import sys; sys.path[:0]=[sys.argv[1],'REPO']; import numpy as np,torch; import clear_air_selftest as scene, clear_air_engine as E; from clear_air_ops import encode
if len(sys.argv)>2: E.GIVE_BACK=float(sys.argv[2])
J=np.minimum(4.0*scene.ground(seed=3,h=216,w=384,margin=24)[24:-24,24:-24]+0.10,0.95)
for far in(0.4,0.8,1.1,1.4,2.0):
    t=np.exp(-scene.depth(*J.shape[:2],0.4,far)[...,None]); seen=J*t+scene.AIR*(1-t); seen*=J[...,1].mean()/seen[...,1].mean()
    c=encode(torch.from_numpy(np.stack([seen,J]).astype(np.float32))).numpy()*255; f=np.clip(c[0]+np.random.default_rng(0).normal(0,.5,J.shape)+.5,0,255).astype(np.uint8)
    e=E.ClearAir('cpu'); e.process(f); o=e.process(f).image.astype(np.float32); r=lambda a:float(np.sqrt(np.mean((a-c[1])**2))); print(far,'off by',round(r(o),1),'untouched',round(r(f.astype(np.float32)),1),'ratio',round(r(o)/r(f.astype(np.float32)),3),'mean diff',round(float(o.mean()-c[1].mean()),1),'air',e.atmosphere.last.airlight[1].round(2))
