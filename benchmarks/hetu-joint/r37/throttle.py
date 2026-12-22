"""CUDA allocation cap for short shared-device correctness checks."""
import torch,sys,runpy
torch.cuda.set_per_process_memory_fraction(.10)
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
