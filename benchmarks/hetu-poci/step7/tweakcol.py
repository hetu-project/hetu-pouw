"""重抽攻击的完整记录: 复制原记录, 只把被改的那个 token 从第 L 层往后重算, 其余行一律照抄。用法: tweakcol.py step5/data7 win 输出目录"""
import sys,os,json,shutil,time
SRC,WIN,OUT=[os.path.abspath(p) for p in sys.argv[1:4]];os.chdir('/tmp/hetu-segments.TPAZa9Tz');sys.path.append(os.getcwd())
import torch as t,numpy as np,ops,engine as E
from safetensors import safe_open
from pathlib import Path
t.set_grad_enabled(False);E.B=4;E.P=512;E.C=640;E.DMA=lambda:None;M=E.Model(0);H=E.H;N=512
os.makedirs(OUT,exist_ok=True)
for f in os.listdir(SRC):
    if f in('trace.bin','rot.bin','z7.bin'):shutil.copyfile(f'{SRC}/{f}',f'{OUT}/{f}')
    elif not os.path.exists(f'{OUT}/{f}'):os.symlink(os.path.realpath(f'{SRC}/{f}'),f'{OUT}/{f}')
w7={}
for p in Path('weights').glob('*.safetensors'):
    with safe_open(p,framework='pt',device='cpu') as f:
        for k in f.keys():
            q=k.split('.')
            if '.mlp.' in k and q[4][0] in 'gu':a,b=ops.q7(f.get_tensor(k).cuda());w7[int(q[2]),q[4][0]]=(a,b)
j=json.load(open(WIN+'/win.json'))['redraw_by_tweak'];L,T0=j['layer'],j['token'];wd=[4096,4096,14336,14336,4096,4096,4096,4096,1024,1024];at=np.cumsum([0]+wd)
tr=np.memmap(OUT+'/trace.bin','<u2','r+').reshape(32,N,-1);rt=np.memmap(OUT+'/rot.bin','<u2','r+').reshape(32,N,-1);zz=np.memmap(OUT+'/z7.bin','u1','r+').reshape(32,N,-1)
bf=lambda a:t.from_numpy(np.array(a)).cuda().view(t.bfloat16);u16=lambda v:v.contiguous().view(t.uint16).cpu().numpy().ravel()
r=np.fromfile(WIN+'/tweak.row','<u2');tr[L,T0,:at[6]]=r;zz[L,T0]=np.fromfile(WIN+'/tweak.z7','u1')
x=bf(tr[L,T0,:H]).view(1,1,H);cs=(M.cs[0][T0:T0+1],M.cs[1][T0:T0+1]);diff={};c=0.
for l in range(L+1,32):
    nw,qw,kw,vw,ow,pw,gw,uw,dw=M.blocks[l];K=bf(rt[l,:T0+1,H:]).view(1,T0+1,8,128);V=bf(tr[l,:T0+1,at[9]:]).view(1,T0+1,8,128);t.cuda.synchronize();b=time.perf_counter()
    a=E.quant(E.rms(x,nw));q,k,v=E.mm(a,qw),E.mm(a,kw),E.mm(a,vw);qr,kr=E.rotate(q.view(1,1,32,128),cs),E.rotate(k.view(1,1,8,128),cs);K[:,T0:]=kr;V[:,T0:]=v.view(1,1,8,128)
    y=E.attn(qr,K,V).reshape(1,H);o=E.mm(E.quant(y),ow);mid=x+o.view(1,1,H);z,s=ops.q7(E.rms(mid,pw).reshape(-1,H));s=s.view(-1,1)
    g,u=[(t._int_mm(t.cat((z,z.new_zeros(31,H))),w7[l,n][0].T)[:1].float()*(s*w7[l,n][1].view(1,-1))).to(t.bfloat16) for n in 'gu']
    d=E.mm(E.quant(E.nn.functional.silu(g)*u),dw);x=mid+d.view(1,1,H);t.cuda.synchronize();c+=time.perf_counter()-b
    old=bf(tr[l,T0,:H]).float();diff[l]=float((x.view(-1).float()-old).norm()/old.norm())
    tr[l,T0]=np.concatenate([u16(i) for i in (x,mid,g,u,d,o,y,q,k,v)]);rt[l,T0]=np.concatenate([u16(qr),u16(kr)]);zz[l,T0]=np.concatenate([z[0].cpu().numpy().view('u1'),s.float().cpu().numpy().view('u1').ravel()])
for m in (tr,rt,zz):m.flush()
print(json.dumps(dict(token=T0,from_layer=L,recompute_ms=c*1e3,rel_change_last=diff[31],rel_change_max=max(diff.values()))))
