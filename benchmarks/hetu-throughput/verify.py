"""Recompute the reported metrics using only the Python standard library."""
import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'pearl-v1.6.3' / 'raw'
ROOT = HERE / 'raw'
RAW = {'hetu-labels.json', 'matched.csv', 'monitor.csv', 'pearl64.jsonl',
       'same32.jsonl', 'scores.jsonl', 'study.jsonl'}
ARCHIVE = {
    'fpfull.jsonl': 'b3401081b317593be356504bf3bee0d7405af4c67d4bf6fb907a2312b32a2016',
    'full.jsonl': '24c8a27e0d1a5bb2060d8f44d454be896d561620023f694cffe01bfe14adb7ec',
    'gpu0.jsonl': 'ab7bd582c50a108493f4a584c2e93fb5801114572c16a86d82fec7170dc849c2',
}


def load(name):
    path = (BASE if name in ARCHIVE else ROOT) / name
    return list(map(json.loads, path.read_text().splitlines()))


def metrics(n, sec, joules):
    assert 0 < n <= 1536 and sec > 0 and joules > 0
    return dict(good=n, pct=100*n/1536, sec=sec, kJ=joules/1000,
                W=joules/sec, good_per_h=n*3600/sec, good_per_kWh=n*3600000/joules,
                J_per_good=joules/n)


def archived(data):
    assert [r['batch'] for r in data] == list(range(48))
    assert all(len(r['passed']) == 32 for r in data)
    return metrics(sum(sum(r['passed']) for r in data),
                   sum(r['sec'] for r in data), sum(r['mJ'] for r in data)/1000)


def check_window(row, csv_name):
    assert row['n'] == 1536
    assert abs(row['end'] - row['start'] - row['seconds']) < 1e-5
    batch = 32 if row['variant'].startswith('32') else 64
    assert len(row['times']) == 1536//batch and min(row['times']) > 0
    assert sum(row['times']) <= row['seconds'] + 1e-5
    monitor = csv.reader((ROOT/csv_name).read_text().splitlines())
    seen = [r for r in monitor if row['start'] <= int(r[0]) <= row['end']]
    assert seen and {int(r[1]) for r in seen} == {1}
    points = [row['start']] + [int(r[0]) for r in seen] + [row['end']]
    assert max(b-a for a,b in zip(points,points[1:])) <= 6
    print('GPU1 single process samples', row['variant'], len(seen))
    return metrics(row['good'],row['seconds'],row['joules'])


def compare(name, a, b):
    print(name, ' '.join(f'{k}={100*(a[k]/b[k]-1):+.3f}%'
                         for k in ('sec','kJ','W','good_per_h','good_per_kWh')))


def paired(labels, pearl, name):
    assert len(labels) == len(pearl) == 1536
    counts = Counter((a == 'pass', b) for a,b in zip(labels,pearl))
    print(name, 'both / H only / P only / neither',
          [counts[pair] for pair in [(1,1),(1,0),(0,1),(0,0)]])
    print('Hetu errors on P-only',dict(Counter(
        a for a,b in zip(labels,pearl) if b and a != 'pass')))


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, help='Check a separate rerun against the fixed references')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O')
    if args.run_dir is None:
        lines = (HERE/'SHA256SUMS').read_text().splitlines()
        assert len(lines) == len(RAW)
        assert {line.split()[1] for line in lines} == {'raw/' + name for name in RAW}
        for line in lines:
            expected, name = line.split()
            assert hashlib.sha256((HERE/name).read_bytes()).hexdigest() == expected, name
    else:
        ROOT = args.run_dir.resolve()
    for name, expected in ARCHIVE.items():
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest() == expected, name
    h = load('fpfull.jsonl')
    p = [x for x in load('full.jsonl') if x['mode'] == 'P']
    results = {'Pearl32': archived(p), 'Hetu32-old': archived(h)}
    print('old Hetu32 slower, more energy, of 48:',
          [sum(a[k] > b[k] for a,b in zip(h,p)) for k in ('sec','mJ')])
    labels = json.loads((ROOT/'hetu-labels.json').read_text())
    assert [x == 'pass' for x in labels] == [v for r in h for v in r['passed']]
    print('Hetu',dict(Counter(labels)))
    paired(labels, [v for r in p for v in r['passed']], 'Pearl32')
    study = load('study.jsonl')
    same = load('same32.jsonl')
    assert study[0] == same[0] and study[0]['gpu'] == 1
    for samples, monitor in ((study,'monitor.csv'),(same,'matched.csv')):
        for row in samples[1:]:
            start = row['offset']//32
            assert row['offset'] == start*32 and len(row['hashes'])*32 == row['n']
            refs = h[start:start+len(row['hashes'])]
            assert len(refs) == len(row['hashes'])
            assert row['good'] == sum(sum(x['passed']) for x in refs)
            for (a,b), ref in zip(row['hashes'],refs):
                assert a == ref['digest']
                assert b == (None if 'plain' in row['variant'] else ref['cp'])
            if row['kind'] == 'all':
                assert row['offset'] == 0 and row['variant'] not in results
                results[row['variant']] = check_window(row,monitor)
            if row['kind'] == 'profile':
                print('model.step prefill, decode ms',row['variant'],
                      round(row['prefill_ms'],3),round(row['decode_step_ms'],3))
    assert [r['variant'] for r in same if r['kind']=='all'] == ['32QR']
    assert list(results)[2:] == ['64asyncQR','32','64async','32QR']
    t32 = next(r['times'] for r in same if r['kind']=='all')
    print('Hetu32QR vs Pearl32 faster batches, median seconds',
          sum(u < v['sec'] for u,v in zip(t32,p)),
          statistics.median(t32), statistics.median(r['sec'] for r in p))
    pilot = [r for r in study if r['kind'] == 'pilot']
    assert len(pilot) == 16
    for variant in dict.fromkeys(r['variant'] for r in pilot):
        arm = [r for r in pilot if r['variant'] == variant]
        assert all(r['n'] == 64 for r in arm)
        assert [r['offset'] for r in arm] == [128,896]
        print('pilot seconds, J',variant,
              *[round(statistics.mean(r[k] for r in arm),5) for k in ('seconds','joules')])
    score = load('scores.jsonl')
    assert [(r['epoch'],r['batch']) for r in score] == [
        (ep,b) for ep in (34988844,34988973) for b in (32,64)]
    for row in score:
        refs = [r for r in load('gpu0.jsonl') if r['epoch']==row['epoch'] and r['count']==25]
        assert len(refs) == 3 and row['matched']
        assert all(row['hashes'] == r['hashes'] and row['state'] == r['state'] for r in refs)
    env, peer = load('pearl64.jsonl')
    assert env['gpu'] == 1 and env['mode']=='P' and env['client']=='DummyMiningClient' and env['warm_ops']
    assert peer['variant'] == 'Pearl64' and peer['kind'] == 'all'
    assert peer['good'] == sum(peer['passed']) and len(peer['hashes']) == 48
    assert [x == 'pass' for x in peer['classes']] == peer['passed']
    results['Pearl64'] = check_window(peer,'matched.csv')
    t64 = next(r['times'] for r in study if r['kind']=='all' and r['variant']=='64asyncQR')
    print('Hetu64asyncQR vs Pearl64 faster batches, median seconds',
          sum(u<v for u,v in zip(t64,peer['times'])),
          statistics.median(t64), statistics.median(peer['times']))
    print('Pearl64',dict(Counter(peer['classes'])))
    paired(labels,peer['passed'],'Pearl64')
    print('Pearl32 vs 64 changed verdicts',sum(
        a != b for a,b in zip(peer['passed'],[v for r in p for v in r['passed']])))
    for name, row in results.items():
        print(name, ' '.join(f'{k}={v:.5f}' for k,v in row.items()))
        if name.startswith('Pearl'):
            print('Equal qualified output limits at 1267 good, sec and kJ:',
                  row['sec']*1267/row['good'], row['kJ']*1267/row['good'])
    for a,b in [('Hetu32-old','Pearl32'),('32','Hetu32-old'),('64async','32'),
                ('64asyncQR','64async'),('32QR','32'),('32QR','Pearl32'),
                ('64asyncQR','Pearl64'),('64asyncQR','32')]:
        compare(a+' vs '+b,results[a],results[b])
    print('PASS: 48 token and checkpoint groups x 4 full runs, 4 scoring replays, 2 Pearl baselines')


if __name__ == '__main__':
    main()
