#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
python3 -B docs/protocol/verify.py
for d in hetu-kv-single hetu-direct; do
  (cd "benchmarks/$d" && go test -count=1 ./... && python3 -B summary.py)
done
(cd benchmarks/hetu-panel && python3 -B summarize.py)
python3 -B benchmarks/pearl-v1.6.3/verify.py
python3 -B benchmarks/hetu-throughput/verify.py
python3 -B benchmarks/hetu-poci/verify.py
