"""Identical generation window to the Hetu run, local model and offline client only."""
import hashlib
import json
import os
import struct
import time
from pathlib import Path

import nvenergy as nv
from quality import classify


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    assert os.environ['MINER_NO_GATEWAY'] == os.environ['MINER_SKIP_BLOCK_SUBMISSION'] == 'true'
    import vllm
    raw = Path('prompts.u32').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == 'ce906f7acd67c0a7eaba356898a317eee67b50c30fab0b2557bcb932f2eadac2'
    rows = [dict(prompt_token_ids=list(x)) for x in struct.iter_unpack('<2000I', raw)]
    expected = json.loads(Path('expected.json').read_text())
    assert len(rows) == len(expected) == 1536
    llm = vllm.LLM(
        model=os.environ['PEARL_MODEL'], worker_extension_cls='native.OfflineControl',
        enforce_eager=True, max_model_len=2688, max_num_seqs=64,
        max_num_batched_tokens=16384, gpu_memory_utilization=.77,
        attention_config={'backend': 'TRITON_ATTN'}, enable_prefix_caching=False,
        disable_log_stats=True, seed=42,
    )
    tokenizer = llm.get_tokenizer()
    sample = vllm.SamplingParams(temperature=0, max_tokens=64, ignore_eos=True, detokenize=False)

    def mode(probe):
        status = llm.collective_rpc('offline_mode', args=('P', probe))[0]
        assert status['gpu'] == 1 and status['client'] == 'DummyMiningClient' and status['active']
        return status['previous']

    def run(offset):
        out = llm.generate(rows[offset:offset+64], sample, use_tqdm=False)
        y = [list(o.outputs[0].token_ids) for o in out]
        assert len(y) == 64 and all(len(t) == 64 for t in y)
        return y

    def grade(y, target):
        stop = next((j for j, x in enumerate(y) if x in (128001, 128008, 128009)), 64)
        return classify(tokenizer.decode(y[:stop], clean_up_tokenization_spaces=False), target)

    mode(True)
    run(0)
    ops = mode(False)
    assert ops
    with Path('pearl64.jsonl').open('x') as log:
        print(json.dumps(dict(kind='env', gpu=1, vllm=vllm.__version__, mode='P',
                              client='DummyMiningClient', warm_ops=ops)), file=log, flush=True)
        ys, times = [], []
        start = time.time()
        energy = nv.energy_mj(1)
        begin = prev = time.perf_counter()
        for offset in range(0, 1536, 64):
            ys.extend(run(offset))
            now = time.perf_counter()
            times.append(now-prev)
            prev = now
        mode(False)  # synchronize the worker before closing the measurement window
        sec = time.perf_counter() - begin
        joules = (nv.energy_mj(1) - energy)/1000
        classes = [grade(y, t) for y, t in zip(ys, expected, strict=True)]
        passed = [key == 'pass' for key in classes]
        hashes = [hashlib.sha256(json.dumps(ys[j:j+32]).encode()).hexdigest()
                  for j in range(0, len(ys), 32)]
        print(json.dumps(dict(kind='all', variant='Pearl64', n=len(ys), start=start,
                              end=start+sec, seconds=sec, joules=joules, good=sum(passed),
                              passed=passed, classes=classes, hashes=hashes, times=times)), file=log, flush=True)


if __name__ == '__main__':
    main()
