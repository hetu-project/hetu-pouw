#!/bin/bash
# From an isolated directory with Go 1.26.10, nvcc, cmake and the source bundle.
set -eu
umask 077
test ! -e icicle-gnark-3.2.2
curl -qfsSL --proto '=https' --proto-redir '=https' --retry 2 --max-time 180 https://codeload.github.com/ingonyama-zk/icicle-gnark/tar.gz/refs/tags/v3.2.2 -o ic.tgz
echo '9b8af77e3664a7b448f2b9191e1fdd6cfbae282da4e88e1bd6254499d8a11b23  ic.tgz' | sha256sum -c -
tar -xzf ic.tgz
cmake -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCMAKE_INSTALL_PREFIX="$PWD/ic" \
    -DCMAKE_CUDA_ARCHITECTURES=90 -DCURVE=bn254 -DMSM=ON -DNTT=ON -DG2=ON \
    -DCMAKE_BUILD_TYPE=Release -S icicle-gnark-3.2.2/icicle -B b-bn254
cmake --build b-bn254 --target install -j8
. ./backend.sh
