import json,statistics
from pathlib import Path
runs=list(map(json.loads,Path('results.jsonl').read_text().splitlines()))
assert [(r['dev'],r['case']) for r in runs]==[(0,0),(0,1),(1,0),(1,1)]
for r in runs:
    k,v=r['results']
    assert all(x['integer_projection_match'] and x['native_vs_trace']==[0,0] for x in [k,v])
    print(r['dev'],r['case'],*[sum(x[f] if isinstance(x[f],int) else x[f][0] for x in (k,v)) for f in ('exact_vs_native','reverse_vs_native','step32_bad','window128_bad','fp32_merge_bad')],k['post_rope'][0],sum(x['audit_ms'] for x in (k,v)),[sum(x['median_ms'][j] for x in (k,v)) for j in (0,1)])
    for x in (k,v):
        assert x['reference_bad']==[0,0,0],x['reference_bad']
        assert x['trace_bytes']==998*1024*160*4
for i in range(2):
    for a,b in zip(runs[i]['results'],runs[i+2]['results']):
        for key in a.keys()-{'median_ms','audit_ms'}: assert a[key]==b[key]
