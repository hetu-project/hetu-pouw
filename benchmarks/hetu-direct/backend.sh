export CGO_ENABLED=1 GOMAXPROCS=20 GOMEMLIMIT=16GiB
export ICICLE_BACKEND_INSTALL_DIR="$PWD/ic/lib/backend"
export CGO_LDFLAGS="-L$PWD/ic/lib -licicle_device -lstdc++ -lm -Wl,-rpath=$PWD/ic/lib"
export LD_LIBRARY_PATH="$PWD/ic/lib:${LD_LIBRARY_PATH:-}"
export ICICLE_MSM_MAX_WINDOW=14 HETU_PIN=1 GOGC=250
