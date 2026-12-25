"""由 step4 的 trace.bin 算出硬件实际用的旋转后 q',k', 并核对 attn(q',k',v) 与已存 y 逐位一致。
输出 rot.bin: [层][token] qr[4096] kr[1024] (BF16); rope.bin: [token] cos[64] sin[64] (float32)"""
import sys,math,os,numpy as np,torch as t
sys.path.append('/tmp/hetu-segments.TPAZa9Tz')
src,out=[os.path.abspath(p) for p in sys.argv[1:3]];N=512;D=128
os.makedirs(out,exist_ok=True)
for f in os.listdir(src):
    if not os.path.exists(f'{out}/{f}'):os.symlink(f'{src}/{f}',f'{out}/{f}')
inv=1./(500000.**(t.arange(0,D,2,dtype=t.float32)/D));blend=((8192*inv/(2*math.pi)-1.)/3.).clamp_(0.,1.);freq=inv*(blend+(1-blend)/8.)
ph=(t.arange(640+512)[:,None]*freq).cuda()[:,None,:];c,s=ph.cos()[:N],ph.sin()[:N]
def rot(x):
    a,b=x.float().chunk(2,-1);return t.cat((a*c-b*s,b*c+a*s),-1).to(t.bfloat16)
w=[4096,4096,14336,14336,4096,4096,4096,4096,1024,1024];at=np.cumsum([0]+w)
m=np.memmap(src+'/trace.bin','<u2','r').reshape(32,N,-1);same=0;pk=0
g=lambda l,i:t.from_numpy(np.array(m[l,:,at[i]:at[i+1]])).cuda().view(t.bfloat16)
with open(out+'/rot.bin','wb') as f:
    for l in range(32):
        q,k=rot(g(l,7).view(N,32,D)),rot(g(l,8).view(N,8,D));v=g(l,9).view(N,8,D)
        y=t.ops.aten._flash_attention_forward(q[None],k[None],v[None],None,None,N,N,0.,True,False)[0][0]
        same+=int((y.reshape(N,-1).view(t.uint16)==g(l,6).view(t.uint16)).sum());pk=max(pk,float(q.abs().max()),float(k.abs().max()),float(v.abs().max()))
        t.cat((q.reshape(N,-1),k.reshape(N,-1)),1).view(t.uint16).cpu().numpy().tofile(f)
t.cat((c[:,0],s[:,0]),1).cpu().numpy().tofile(out+'/rope.bin')
print('y bit-identical',same,'/',32*N*4096,'peak',pk)
