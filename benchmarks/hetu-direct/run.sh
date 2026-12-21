#!/bin/bash
set -eu
umask 077
. ./backend.sh
go build -mod=readonly -tags icicle -o direct .
go mod verify
for i in {1..900}; do
 if test -f shard.safetensors; then break; fi
 sleep 1
done
test -f shard.safetensors
python capture.py
./direct
