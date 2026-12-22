"""Short per-device whole-model functional tests. NO energy or timing scores."""
import os,sys,json,time
from pathlib import Path
import nvenergy as nv
g=int(sys.argv[1]);nv.init();os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(g)
import torch,ops,marked37 as dense
@torch.inference_mode()
def main():
    assert nv.physical_index(0)==g and 'H100'in torch.cuda.get_device_name(0)
    torch.cuda.set_per_process_memory_fraction(.45)
    torch.set_num_threads(2);torch.manual_seed(37770+g)
    def check():
        assert not Path('STOP').exists() and nv.temp_c(g)<78
        t=torch.cuda.mem_get_info()[0]//2**20
        assert t>25000
        return t
    start=check()
    assert start>=69000
    path=Path('raw')/sys.argv[2];path.mkdir(exist_ok=False)
    state=ops.start()
    with (path/'check.jsonl').open('x')as f:
        model=dense.Model('d');model.patch()
        tokens,gold,_=model.inputs(8,512,1250781+113*g)
        for arm in ('D','XM8T4','AM8T4','MM8T4','MM16T4'):
            check()
            model.configure(arm)
            model.checking=True;v=model.step(tokens,1);model.checking=False
            dense.queue.flush();torch.cuda.synchronize()
            if arm=='D':ref=v.clone()
            assert torch.equal(v.view(torch.int32),ref.view(torch.int32))
            assert all(x[-1]==0 for x in model.compared)
            assert (arm=='D' or model.hits==64 and model.macs==8*2980170432512)
            d=dict(gpu=g,device=torch.cuda.get_device_name(0),state=state,arm=arm,batch=8,length=512,
                   free_start=start,peakMB=torch.cuda.max_memory_reserved()//2**20,hashes=model.input_ids,calls=model.hits,
                   mac=model.macs,layers_tested=model.compared,factor_ranges=model.ranges,traced=model.traced,
                   read_matches=model.checked_reads,copy_matches=model.checked_words,**model.stats(v,ref,gold))
            print(arm,d['changed'],d['calls'],d['peakMB'],flush=True)
            f.write(json.dumps(d)+'\n');f.flush();time.sleep(.25)
    (path/'pass').write_text('complete')
try:main()
finally:dense.queue.flush();ops.finish()
