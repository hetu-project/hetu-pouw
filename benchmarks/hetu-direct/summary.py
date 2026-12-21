from pathlib import Path
from statistics import median
rows=[list(map(int,line.split()[1:])) for line in Path('timing.txt').read_text().splitlines() if line.startswith('result ')]
assert [(r,i) for r,i,*_ in rows]==[(r,i) for r in range(4) for i in range(2)]
for case in range(2):
    samples=[row[2:] for row in rows if row[1]==case and row[0]>0]
    print(case,*[round(median(col)/1000,3) for col in zip(*samples)],round(median(map(sum,samples))/1000,3))
