"""Verify the archived files and recompute review metrics without GPU dependencies."""
import ast
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EPOCHS = (34988844, 34988973)
LINEAR = 2063 * 32 * (4096 * 6144 + 4096**2 + 3 * 4096 * 14336)


def load(name, size):
    path = ROOT / 'raw' / (name + '.jsonl')
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert len(rows) == size, path
    return rows


def mac(row):
    total = 0
    for key, count in row['ops'].items():
        assert key.startswith('dense ') and count > 0
        m, n, k = ast.literal_eval(key[6:])
        total += m * n * k * count
    assert row['mac'] == total
    return total


def main():
    if not __debug__:
        raise RuntimeError('Run without Python optimization flags')
    manifest = (ROOT / 'SHA256SUMS').read_text().splitlines()
    assert len(manifest) == 4
    assert {row.split()[1] for row in manifest} == {
        'raw/' + n + '.jsonl' for n in ('full', 'fpfull', 'gpu0', 'measured')}
    for line in manifest:
        checksum, filename = line.split()
        assert hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == checksum, filename

    full = load('full', 144)
    arms = {'Pearl-off': [], 'Pearl-on': [], 'Hetu-FP8': load('fpfull', 48)}
    same = changed = 0
    for i in range(48):
        group = full[3*i:3*i+3]
        assert all(r['batch'] == i for r in group)
        assert [r['mode'] for r in group] == list('PD' if i % 2 else 'DP') + ['check']
        d, p = sorted(group[:2], key=lambda r: r['mode'])
        assert d['gpu'] == p['gpu'] == 1 and mac(d) == 0 and mac(p) > 0
        matches = group[2]['same']
        assert 0 <= matches <= 32 and (d['digest'] == p['digest']) == (matches == 32)
        same += matches
        changed += sum(a != b for a, b in zip(d['passed'], p['passed']))
        arms['Pearl-off'].append(d)
        arms['Pearl-on'].append(p)

    with (ROOT / 'batch.csv').open(newline='') as f:
        table = list(csv.reader(f))
    assert len(table) == 145
    metrics = []
    for j, (arm, rows) in enumerate(arms.items()):
        for i, r in enumerate(rows):
            assert r['batch'] == i and len(r['passed']) == 32
            assert r['sec'] > 0 and r['mJ'] > 0
            assert table[1+j*48+i] == list(map(str, (
                arm, i, r['sec'], r['mJ']/1000, sum(r['passed']),
                r.get('mac', ''), r['digest']))), (arm, i)
        sec = sum(r['sec'] for r in rows)
        joules = sum(r['mJ'] for r in rows)/1000
        good = sum(sum(r['passed']) for r in rows)
        metrics.append((sec, joules, 3600*good/sec, 3600000*good/joules))
        print(f'{arm}: {sec:.2f}s {joules/1000:.2f}kJ {good}/1536 '
              f'{metrics[-1][2]:.1f}/GPU-h {metrics[-1][3]:.1f}/kWh')
    d, p, h = metrics
    print(f'Pearl on/off: time {p[0]/d[0]-1:+.2%}, energy {p[1]/d[1]-1:+.2%}, '
          f'identical {same}/1536, grade changes {changed}')
    print(f'Hetu/Pearl-on: throughput {h[2]/p[2]:.3f}, efficiency {h[3]/p[3]:.3f}')
    print(f"Pearl-on batch MAC/request: {sum(mac(r) for r in arms['Pearl-on'])/1536:,.0f}")

    samples = load('measured', 36)
    native = load('gpu0', 12)
    for epoch in EPOCHS:
        scores = [r for r in samples if r['epoch'] == epoch and r['mode'] == 'score']
        assert [r['rep'] for r in scores] == [0, 1]
        assert all(r['targets'] == 17920 for r in scores)
        assert scores[0]['lossdigest'] == scores[1]['lossdigest']
        assert scores[0]['grades'] == scores[1]['grades']
        for count in (1, 25):
            runs = [r for r in samples if r['epoch'] == epoch and r.get('count') == count]
            assert ''.join(r['mode'] for r in runs) == 'DPPDDPPD'
            assert [r['probe'] for r in runs] == [True, True] + [False]*6
            assert mac(runs[0]) == 0 and mac(runs[1]) > 0
            fp = [r for r in native if r['epoch'] == epoch and r['count'] == count]
            assert [r['rep'] for r in fp] == [0, 1, 2]
            assert all(r['grades'] == fp[0]['grades'] for r in fp)
            if count == 1:
                solo = mac(runs[1])
                assert sum(runs[1]['ops'].values()) == 80
                assert all(r['same'] == 1 for r in runs)
                assert len({r['first'] for r in fp}) == 1
                print(f'{epoch}: {solo:,} / {LINEAR:,} MAC = {solo/LINEAR:.2%}, '
                      f'inverse {LINEAR/solo:.4f}x')
            else:
                assert all(r['matched'] is True for r in fp)
                print(f"Adapted {sum(scores[0]['grades'])}/25, FP8 {sum(fp[0]['grades'])}/25, "
                      f"distinct off digests {len({r['digest'] for r in runs if r['mode']=='D'})}")
    print('PASS: 240 JSONL records, 144 CSV rows')


if __name__ == '__main__':
    main()
