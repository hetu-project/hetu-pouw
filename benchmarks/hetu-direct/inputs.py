"""Generate two deterministic synthetic batches for GPU smoke tests."""
import json
import random

rng = random.Random(998)
print(json.dumps([[[128000] + [rng.randrange(128000) for _ in range(1999)]
                   for _ in range(4)] for _ in range(2)]))
