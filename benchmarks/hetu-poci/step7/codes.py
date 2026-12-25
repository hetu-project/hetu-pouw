"""导出显卡实际用的 FP8 码: [层][token] silu*u 的 14336 码, 注意力前归一化 4096 码, y 的 4096 码。用法: codes.py 数据目录 输出"""
import sys,os,numpy as np,torch as t
d,out=[os.path.abspath(p) for p in sys.argv[1:3]];os.chdir('/tmp/hetu-segments.TPAZa9Tz');sys.path.append(os.getcwd());import engine as E
t.set_grad_enabled(False);E.B=4;E.P=512;E.C=640;E.DMA=lambda:None;M=E.Model(0);H=4096;at=np.cumsum([0,4096,4096,14336,14336,4096,4096,4096,4096,1024,1024]);tr=np.memmap(d+'/trace.bin','<u2','r').reshape(32,512,-1)
g=lambda l,i:t.from_numpy(np.array(tr[l,:,at[i]:at[i+1]])).cuda().view(t.bfloat16);emb=t.from_numpy(np.fromfile(d+'/embed.bin','<u2').reshape(-1,H)[:512].copy()).cuda().view(t.bfloat16)
with open(out,'wb') as f:
    for l in range(32):
        q=[E.quant(x)[0] for x in (t.nn.functional.silu(g(l,2))*g(l,3),E.rms(emb if l==0 else g(l-1,0),M.blocks[l][0]),g(l,6))];t.cat([x.view(t.uint8) for x in q],1).cpu().numpy().tofile(f)
