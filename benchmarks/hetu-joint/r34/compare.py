"""One offline worker per device. Preserve all per-call inputs, outputs, operations.
Enqueue the same small CPU metadata copy without stalling the host. Delay
return of pinned outputs until an event in the same CUDA stream completes.
"""
from collections import deque
import torch
import lite
import route
from route import go,ops

class Queue:
    def __init__(self):
        self.busy = deque()
        self.active = None
    def upload(self, data):
        assert not self.active
        # Retain explicit ownership until the consuming device stream finishes.
        u = torch.frombuffer(bytearray(data), dtype=torch.uint8).pin_memory()
        self.active = [u]
        return u.to('cuda', non_blocking=True)
    def release_after(self,header):
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream())
        self.busy.append((event,header,self.active))
        self.active = None
        self.reclaim()
    def reclaim(self):
        while self.busy:
            event,header,_ = self.busy[0]
            if len(self.busy)>=72: event.synchronize()
            if not event.query():break
            go.get_pinned_pool().release(header)
            self.busy.popleft()
    def flush(self):
        if self.busy:
            self.busy[-1][0].synchronize()
            self.reclaim()
        assert not self.busy and self.active is None
queue = Queue()
def prepare():
    source=lite.source
    for old,new in [
        ('A.to(torch.uint8)','view_bytes(A)'),
        ('B.to(torch.uint8)','view_bytes(B)'),
        ('torch.frombuffer(bytearray(hash_key), dtype=torch.uint8).to("cuda")','queue.upload(hash_key)'),
        ('get_pinned_pool().release(host_signal_header_pinned)','queue.release_after(host_signal_header_pinned)')]:
        assert source.count(old)==1,old
        source=source.replace(old,new)
    names=dict(go.__dict__,view_bytes=lite.view_bytes,queue=queue)
    exec(compile(source,'<queued_copy>','exec'),names)
    return names
alternate=prepare()
class Model(lite.Model):
    def patch(self):
        a=bytes(range(32))
        assert torch.equal(queue.upload(a),torch.frombuffer(bytearray(a),dtype=torch.uint8).to('cuda'))
        queue.active=None
        super().patch()
    def configure(self,mode):
        queue.flush()
        use=mode.startswith('AV')
        assert use or mode in ['D','U4','VM24D','VM24U4']
        super().configure(mode.removeprefix('A'))
        if use:
            alternate['noisy_gemm']=go.noisy_gemm
            ops.joint=alternate['pearl_gemm_noisy']
