import sys, time; sys.path.insert(0,'.')
import torch, torch.nn.functional as F, fable_view_gpu as G
torch.set_num_threads(1); torch.manual_seed(0); print(torch.__version__)
def border(i,g,m): return F.grid_sample(i,g,mode=m,padding_mode='border',align_corners=False)
def pts(h,w,n=400000):
    g=torch.rand(n,2)*2.4-1.2
    g[:n//5]=torch.rand(n//5,2)*40-20
    k=n//5; # edge band: within 4 px of every edge
    for a,s in ((0,w),(1,h)):
        idx=torch.randint(k,n,(k,)); sg=torch.sign(torch.rand(k)-.5)
        g[idx,a]=sg*(1+(torch.rand(k)*8-4)*2/s)
    # exact special points: centres, edges, half-pixel positions, corners
    sp=torch.cartesian_prod(torch.tensor([-1e6,-4.,-1.,1/w-1,0.,1-1/w,1.,4.,1e6,-1-3/w,1+3/w]),torch.tensor([-1e6,-4.,-1.,1/h-1,0.,1-1/h,1.,4.,1e6,-1-3/h,1+3/h]))
    g=torch.cat((g,sp)); return g.view(1,1,-1,2)
for h,w in((1,1),(2,3),(37,53),(540,960),(1240,2200),(2160,3840)):
    im=torch.rand(1,3,h,w); g=pts(h,w)
    row=[]
    for m in('nearest','bilinear','bicubic'):
        nat=border(im,g,m); ref=border(im.double(),g.double(),m)
        new=G.sample(im,g,m) if m!='bicubic' else G.bicubic_border(im,g)
        row.append('%s new-native %.1e | native-f64 %.1e new-f64 %.1e'%(m,(new-nat).abs().max(),(nat-ref).abs().max(),(new-ref).abs().max()))
    lim=torch.tensor([1-1/w,1-1/h]); naive=F.grid_sample(im,torch.minimum(torch.maximum(g,-lim),lim),mode='bicubic',padding_mode='zeros',align_corners=False)
    print((h,w),' ; '.join(row),'; clamp+zeros bicubic err %.2f'%(naive-border(im,g,'bicubic')).abs().max())
im=torch.rand(1,3,1240,2200); g=F.affine_grid(torch.tensor([[[1.,.02,.01],[-.02,1.,.01]]]),(1,3,1240,2200),align_corners=False)
for n,f in(('native',lambda:border(im,g,'bicubic')),('composed',lambda:G.bicubic_border(im,g))):
    t=[]; 
    for _ in range(5): s=time.perf_counter(); f(); t.append(time.perf_counter()-s)
    print(n,'%.0f ms'%(1000*sorted(t)[2]))
