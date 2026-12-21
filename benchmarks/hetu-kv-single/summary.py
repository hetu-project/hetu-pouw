import json,statistics
from pathlib import Path
for dev in range(2):
    records=list(map(json.loads,Path(f'gpu{dev}.jsonl').read_text().splitlines()))
    assert [r['epoch'] for r in records]==[34988844,34988973]
    for r in records:
        assert r['device']==dev and r['archived_targets_matched'] and not r['zk']
        assert r['kv_rows']==106896800 and r['attention_calls']==2272
        base,live=[statistics.median(r['seconds'][key]) for key in ['baseline','single']]
        print(f"| {dev} | {r['epoch']} | {base:.4f} | {live:.4f} | {100*(live/base-1):.2f}% |")
