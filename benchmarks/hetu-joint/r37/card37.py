"""Short arithmetic checks on one device. No service throughput or energy claims here."""
from pathlib import Path
import os,sys,time,subprocess,json
import nvenergy as nv
gpu=int(sys.argv[1]); dest=Path('raw')/sys.argv[2]; dest.mkdir(parents=True,exist_ok=False)
assert gpu in (0,1,2,3)
os.environ['CUDA_VISIBLE_DEVICES']=nv.uuid(gpu)
os.environ.update(FP37_ROUNDS='1',FP37_ITERS='1',SPARSE37_REPS='1')
os.environ.pop('FP37_ALL',None)
def snapshot():
    data=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=index,name,memory.free,temperature.gpu,power.draw,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(', ')
    assert int(data[0])==gpu and 'H100' in data[1] and int(data[2])>=48000 and int(data[3])<77 and not Path('STOP').exists()
    return data
def command(args):
    check=snapshot(); print(gpu,args[0],check,flush=True)
    with (dest/'stages.jsonl').open('a')as f:f.write(json.dumps(dict(card=gpu,command=args,snapshot=check))+'\n')
    subprocess.run([sys.executable,*args],check=True,timeout=150)
    time.sleep(.5)
for name in ('scale','sparse','listb','fp'):
    command(['r37/throttle.py','r37/'+name+'37.py','r37/samples',str(dest/(name+'.json'))]+(['--reps','1','--inner','1'] if name=='listb' else []))
command(['r37/throttle.py','r37/stress37.py',str(dest/'stress.json')])
command(['r37/check37.py',str(gpu),dest.name+'/check'])
(dest/'pass').write_text('complete')
