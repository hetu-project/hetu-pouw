"""FP8 挖矿内核版矿工: 推理 / 按位重放。处理输入时 Gate/Up/Down 全部由 Pearl FP8 内核带噪计算 (4 条 x 448 = 1,792 行, 高于 1,024 行门槛), 逐字生成用原生 FP8。
用法: miner8.py 权重目录 题库.json"""
import sys,os,json,hashlib,time
SRC,QF=[os.path.abspath(p) for p in sys.argv[1:3]];SEED=int(os.environ['SEED']);QA=json.load(open(QF));SEG='/tmp/hetu-segments.TPAZa9Tz'
sys.path[:0]=['/workspace/hetu-r31/src','/workspace/hetu-poci-claude/fp8/run'];sys.path.append(SEG)
import pp,torch as t,numpy as np,engine as E
from pathlib import Path
from safetensors import safe_open
from tokenizers import Tokenizer
t.set_grad_enabled(False);os.chdir(SEG);N,P,B,H=2048,1984,int(os.environ.get('NB','4')),4096;E.B=4;E.P=N;E.C=N+64;t.cuda.set_per_process_memory_fraction(float(os.environ.get('FRAC','1')));E.DMA=lambda:None;M=E.Model(0);tok=Tokenizer.from_file('weights/tokenizer.json')
enc=lambda s:tok.encode(s,add_special_tokens=False).ids;raw8=lambda x:x.contiguous().view(t.uint16).cpu().numpy();silu=E.nn.functional.silu
raw={}
for p in Path('weights').glob('*.safetensors'):
    with safe_open(p,framework='pt',device='cuda') as f:
        for k in f.keys():
            q=k.split('.')
            if '.mlp.' in k:raw[int(q[2]),q[4][0]]=f.get_tensor(k)
GU=[tuple(t.cat((M.blocks[l][6][i],M.blocks[l][7][i])) for i in (0,1)) for l in range(32)];MI=pp.Mine();KR=128
def build(ts):h=pp.header(1_700_000_000+ts);return [tuple(MI.pipe(pp.ctx_of(b,h),P*B) for b in (t.cat((raw[l,'g'],raw[l,'u'])),raw[l,'d'])) for l in range(32)]
PIPE=build(SEED)
hd=enc('<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n');tl=enc('\n\nSolve the last problem step by step.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n')
def run(pre,base,mode,rec):
    ids=t.tensor([hd[:1]+pre[b]+hd[1:]+enc('\n\n'.join(r['question'] for r in (QA*2)[(40*(base+b)+SEED*173)%len(QA):][:130]))[:P-len(hd)-len(tl)-16]+tl for b in range(B)],device='cuda');assert ids.shape==(B,P)
    KV=t.empty((32,2,B,N,8,128),dtype=t.bfloat16,device='cuda');rows={b:[[] for _ in range(32)] for b in rec};rots={b:[[] for _ in range(32)] for b in rec};lg=[];dg=hashlib.sha256();mined=0
    def step(x,s):
        nonlocal mined
        n=x.shape[1];e=s+n;cs=(M.cs[0][s:e],M.cs[1][s:e])
        for l in range(32):
            nw,qw,kw,vw,ow,pw,gw,uw,dw=M.blocks[l];a=E.quant(E.rms(x,nw));q,k,v=E.mm(a,qw),E.mm(a,kw),E.mm(a,vw)
            qr,kr=E.rotate(q.view(B,n,32,128),cs),E.rotate(k.view(B,n,8,128),cs);KV[l,0,:,s:e]=kr;KV[l,1,:,s:e]=v.view(B,n,8,128)
            y=E.attn(qr,KV[l,0,:,:e],KV[l,1,:,:e]).reshape(-1,H);o=E.mm(E.quant(y),ow);mid=x+o.view(B,n,H);z=E.rms(mid,pw).reshape(-1,H).contiguous()
            mine=len(z)>=1024;c=pp.guarded(PIPE[l][0],z,lambda r:E.mm(E.quant(r),GU[l]),KR) if mine else E.mm(E.quant(z),GU[l]);g,u=c[:,:14336],c[:,14336:];p=(silu(g)*u).contiguous();mined+=2*mine
            if mode=='half':S=p.float().square().sum(0).topk(7168)[1];d=E.mm(E.quant(p[:,S].contiguous()),(dw[0].view(t.uint8)[:,S].view(dw[0].dtype),dw[1]))
            else:d=pp.guarded(PIPE[l][1],p,lambda r:E.mm(E.quant(r),dw),KR) if mine else E.mm(E.quant(p),dw)
            x=mid+d.view(B,n,H)
            for b in rec:
                rows[b][l].append(np.concatenate([raw8(i.reshape(B,n,-1)[b]) for i in (x,mid,g,u,d,o,y,q,k,v)],1));rots[b][l].append(np.concatenate([raw8(qr[b].reshape(n,-1)),raw8(kr[b].reshape(n,-1))],1))
        dg.update(raw8(x).tobytes());return x
    x=step(M.embed[ids],0)
    for s in range(P,N+1):
        c=E.rms(x[:,-1],M.last)@M.head.T;dg.update(raw8(c).tobytes())
        if rec:lg.append(raw8(c))
        ids=t.cat((ids,c.argmax(-1,keepdim=True)),1)
        if s<N:x=step(M.embed[ids[:,-1:]],s)
    mx=int(t.stack(pp.over).max());pp.over.clear();assert mx<KR
    return ids,rows,rots,lg,dg.hexdigest(),mined
def seqdir(d,ids):
    os.makedirs(d,exist_ok=True)
    for f in os.listdir(SRC):
        if f not in('trace.bin','rot.bin','embed.bin','ids.bin','logits.bin','rope.bin') and not os.path.lexists(f'{d}/{f}'):os.symlink(os.path.realpath(f'{SRC}/{f}'),f'{d}/{f}')
    ids.cpu().numpy().astype('<u4').tofile(d+'/ids.bin')
    t.cat((M.cs[0][:N,0],M.cs[1][:N,0]),1).float().cpu().numpy().tofile(d+'/rope.bin')
def infer(j):
    c=time.perf_counter();ids,*_,dg,mined=run(j['pre'],j['base'],j.get('mode',''),[]);t.cuda.synchronize();ms=(time.perf_counter()-c)*1e3
    for b in range(B):seqdir(f"{j['dir']}/{b}",ids[b])
    return dict(digest=dg,infer_ms=ms,mined=mined,text=[tok.decode(i[P:].tolist())[:80] for i in ids])
def replay(j):
    ids,rows,rots,lg,dg,_=run(j['pre'],j['base'],j.get('mode',''),j['rec'])
    for b in j['rec']:
        d=f"{j['dir']}/{b}"
        for n,q in (('trace',rows[b]),('rot',rots[b])):
            with open(f'{d}/{n}.bin','wb') as f:[np.concatenate(r).tofile(f) for r in q]
        raw8(M.embed[ids[b,:N]]).tofile(d+'/embed.bin');np.concatenate([i[b] for i in lg]).tofile(d+'/logits.bin')
    return dict(digest=dg)
print('@@'+json.dumps(dict(ready=True)),flush=True)
for s in sys.stdin:
    c=time.perf_counter()
    try:j=json.loads(s);r=globals()[j['op']](j) if j['op'] in('infer','replay') else dict(err='op')
    except Exception as e:r=dict(err=repr(e)[:300])
    r['ms']=round((time.perf_counter()-c)*1e3);print('@@'+json.dumps(r,ensure_ascii=False),flush=True)
