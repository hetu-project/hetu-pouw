b=/tmp/hetu-segments.TPAZa9Tz; me=/workspace/hetu-poci/step9
export PATH="$b/go/bin:$PATH" GOPATH="$b/gopath" GOCACHE="/workspace/hetu-poci/step4/gocache" GOPROXY=off GOSUMDB=off GOFLAGS=-mod=mod CGO_ENABLED=1 GOMAXPROCS=${GOMAXPROCS:-48}
export ICICLE_BACKEND_INSTALL_DIR="$b/ic/lib/backend" CGO_LDFLAGS="-L$b/ic/lib -licicle_device -lstdc++ -lm -Wl,-rpath=$b/ic/lib"
export LD_LIBRARY_PATH="$b/ic/lib:${LD_LIBRARY_PATH:-}" ICICLE_MSM_MAX_WINDOW=12 HETU_PIN=1
cd $me/zk
if [ "$A" = 1 ]; then export HETU_A=1 HETU_DATA=/workspace/hetu-poci/step9/dataA; else export HETU_INT7=1 HETU_DATA=/workspace/hetu-poci/step8/data7; fi
