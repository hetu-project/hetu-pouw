import ctypes as ct
import json, time, sys, hashlib
from pathlib import Path
import torch as t
import observed as e

launch=ct.CDLL('./monitor.so').launch
launch.argtypes=[ct.c_void_p]*6+[ct.c_int]*4+[ct.c_void_p]*2

class Monitor:
    def __init__(self,case):
        if len(case['ids'])!=35 or not all(0<=i<25 for i in case['ids']):
            raise ValueError('invalid parent list')
        self.parents=t.tensor(case['ids'],device='cuda',dtype=t.int64)
        self.shadow=t.empty((32,2,25,2063,8,128),device='cuda',dtype=t.bfloat16)
        self.flags=t.zeros((2272,2),device='cuda',dtype=t.int32)
        self.stream=t.cuda.current_stream().cuda_stream
        self.calls=self.rows=0

    def __call__(self,l,offset,start,end,k,v,a,u):
        step,layer=divmod(self.calls,32)
        if step<7:
            schedule=(4*step,0,2000)
            n=min(4,25-offset)
        elif step<70:
            schedule=(0,1993+step,1994+step)
            n=25
        else:
            schedule=(0,2063,2575)
            n=35
        if step>70 or (offset,start,end)!=schedule or layer!=l:
            raise ValueError('schedule changed')
        stride=(end if step==70 else 2063)*1024
        for x in (a,u,k,v):
            if x.dtype!=t.bfloat16 or x.size(0)<n or x.shape[2:]!=(8,128):
                raise ValueError('unexpected KV tensor')
        if not (k.is_contiguous() and v.is_contiguous() and k.size(1)==v.size(1)==end-start
                and a.stride()==u.stride()==(stride,1024,128,1) and a.size(1)==u.size(1)==end):
            raise ValueError('unexpected KV layout')
        rc=launch(k.data_ptr(),v.data_ptr(),a.data_ptr(),u.data_ptr(),
                  self.shadow[l].data_ptr(),self.parents.data_ptr() if step==70 else None,
                  offset,start,end,n,self.flags[self.calls].data_ptr(),self.stream)
        if rc: raise RuntimeError(rc)
        self.calls+=1
        self.rows+=n*end

    def finish(self):
        if (self.calls,self.rows)!=(2272,106896800) or self.flags.any().item():
            raise ValueError('incomplete or inconsistent KV')

def digest(x):
    return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()

def run(model,case,enabled):
        e.sync()
        begin=time.perf_counter()
        try:
            if enabled: e.observer=Monitor(case)
            y,cp,_ = model.original(case['inputs'],True,True)
            seq = [[y[i][-1]]+z for i,z in zip(case['ids'],case['seq'])]
            br,loss = model.score(case['ids'],seq)
            if enabled: e.observer.finish()
            mask = 0
            for j,(row,options) in enumerate(zip(y,case['expected'],strict=True)):
                stop = next((k for k,v in enumerate(row) if v in (128001,128008,128009)),64)
                mask |= int(list(row[:stop]) in options)<<j
            if mask!=case['mask']:
                raise ValueError('grade mask mismatch')
            e.sync()
        finally:
            e.observer=None
        elapsed = time.perf_counter()-begin
        got = dict(outputs=digest(y),checkpoints=digest(cp),branches=digest(br),
                   loss=hashlib.sha256(loss.tobytes()).hexdigest())
        if got!=case['targets']:
            raise ValueError([key for key in got if got[key]!=case['targets'][key]])
        return round(elapsed,6)

@t.inference_mode()
def main(dev):
    net = e.Model(dev)
    for i,case in enumerate(json.loads(Path('cases.json').read_text())):
        e.B = [64,32][i]
        run(net,case,False)
        times={'baseline':[],'single':[]}
        for enabled in (True,False,False,True,True,False):
            times['single' if enabled else 'baseline'].append(run(net,case,enabled))
        print(json.dumps(dict(device=dev,gpu=t.cuda.get_device_name(dev),epoch=case['epoch'],
              torch=t.__version__,seconds=times,grade_mask=case["mask"],archived_targets_matched=True,
              kv_rows=106896800,attention_calls=2272,zk=False)),flush=True)

if __name__=='__main__':
    main(int(sys.argv[1]))
