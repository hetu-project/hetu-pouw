"""Split the unchanged JSON verdict into mutually exclusive diagnostic categories."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def classify(text, target):
    try:
        got = json.loads(text)
    except ValueError:
        return 'invalid_json'
    if got == target:
        return 'pass'
    if not (isinstance(got, list) and len(got) == 2 and all(isinstance(x, str) for x in got)):
        return 'wrong_schema'
    if got == target[::-1]:
        return 'reversed'
    if got[0] == target[0]:
        return 'first_correct'
    if got[1] == target[1]:
        return 'second_correct'
    return 'neither_correct_position'


def hetu(root):
    read = lambda name: json.loads((root/name).read_text())
    expected = [r['expected'] for r in read('roster.json')]
    visible = read('result/visible.json')
    locked = read('result/locked.json')
    assert locked['y'] == read('result/plain.json')
    assert len(locked['y']) == len(locked['cp']) == len(expected) == 1536
    assert all(len(y)==64 for y in locked['y'])
    refs = [json.loads(s) for s in Path(__file__).with_name('fpfull.jsonl').read_text().splitlines()]
    for j, ref in enumerate(refs):
        for field, key in [('y', 'digest'), ('cp','cp')]:
            raw = json.dumps(locked[field][32*j:32*j+32]).encode()
            assert hashlib.sha256(raw).hexdigest() == ref[key]
    classes = [classify(t, y) for t, y in zip(visible, expected, strict=True)]
    assert [k == 'pass' for k in classes] == [a for ref in refs for a in ref['passed']]
    return classes


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Directory with roster.json and result/')
    labels = hetu(parser.parse_args().archive)
    print('Hetu', Counter(labels))
    Path(__file__).with_name('hetu-labels.json').write_text(json.dumps(labels)+'\n')
