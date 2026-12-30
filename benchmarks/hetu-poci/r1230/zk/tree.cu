// 显卡建树: 一次算完一条记录里所有行的 Poseidon2 指纹和 KV 叶子。结果与 native.go 的 hsh(pack16(...)) 逐位相同。
// 编译: nvcc -O3 -shared -Xcompiler -fPIC -o libhetutree.so tree.cu
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <cuda_runtime.h>
#include "mul.inc"
struct F { uint32_t v[8]; };
__constant__ F RK[62]; // 前 3 个全轮 6 个, 部分轮 50 个, 后 3 个全轮 6 个 (Montgomery 形式)
static __device__ __forceinline__ void red(uint32_t *x) { // [0,2p) -> [0,p)
  uint32_t y[8], c;
  asm volatile("sub.cc.u32 %0,%9,%17;\n\tsubc.cc.u32 %1,%10,%18;\n\tsubc.cc.u32 %2,%11,%19;\n\tsubc.cc.u32 %3,%12,%20;\n\t"
      "subc.cc.u32 %4,%13,%21;\n\tsubc.cc.u32 %5,%14,%22;\n\tsubc.cc.u32 %6,%15,%23;\n\tsubc.cc.u32 %7,%16,%24;\n\tsubc.u32 %8,0,0;"
      : "=&r"(y[0]), "=&r"(y[1]), "=&r"(y[2]), "=&r"(y[3]), "=&r"(y[4]), "=&r"(y[5]), "=&r"(y[6]), "=&r"(y[7]), "=&r"(c)
      : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(x[4]), "r"(x[5]), "r"(x[6]), "r"(x[7]),
        "n"(P0), "n"(P1), "n"(P2), "n"(P3), "n"(P4), "n"(P5), "n"(P6), "n"(P7));
  for (int i = 0; i < 8; i++) x[i] = c ? x[i] : y[i];
}
static __device__ __forceinline__ F add(const F &a, const F &b) {
  F r;
  asm volatile("add.cc.u32 %0,%8,%16;\n\taddc.cc.u32 %1,%9,%17;\n\taddc.cc.u32 %2,%10,%18;\n\taddc.cc.u32 %3,%11,%19;\n\t"
      "addc.cc.u32 %4,%12,%20;\n\taddc.cc.u32 %5,%13,%21;\n\taddc.cc.u32 %6,%14,%22;\n\taddc.u32 %7,%15,%23;"
      : "=&r"(r.v[0]), "=&r"(r.v[1]), "=&r"(r.v[2]), "=&r"(r.v[3]), "=&r"(r.v[4]), "=&r"(r.v[5]), "=&r"(r.v[6]), "=&r"(r.v[7])
      : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(a.v[4]), "r"(a.v[5]), "r"(a.v[6]), "r"(a.v[7]),
        "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]), "r"(b.v[4]), "r"(b.v[5]), "r"(b.v[6]), "r"(b.v[7]));
  red(r.v);
  return r;
}
static __device__ __forceinline__ F mul(const F &a, const F &b) {
  uint32_t t[9] = {0};
  for (int i = 0; i < 8; i++) { // 每行后 t[0] 恒为 0, 右移一格
    mulrow(t, a.v, b.v[i]);
    for (int j = 0; j < 8; j++) t[j] = t[j + 1];
    t[8] = 0;
  }
  F r;
  for (int i = 0; i < 8; i++) r.v[i] = t[i];
  red(r.v);
  return r;
}
static __device__ __forceinline__ F pow5(const F &x) { F y = mul(x, x); y = mul(y, y); return mul(y, x); }
static __device__ __forceinline__ void ext(F &a, F &b) { F s = add(a, b); a = add(s, a); b = add(s, b); }
static __device__ F compress(F a, const F &m) { // 与 gnark-crypto 默认参数一致: 宽 2, 6 全轮, 50 部分轮
  F b = m;
  ext(a, b);
  int k = 0;
  for (int half = 0; half < 2; half++) {
    for (int i = 0; i < 3; i++, k += 2) {
      a = pow5(add(a, RK[k]));
      b = pow5(add(b, RK[k + 1]));
      ext(a, b);
    }
    if (!half)
      for (int i = 0; i < 50; i++, k++) {
        a = pow5(add(a, RK[k]));
        F s = add(a, b);
        a = add(a, s);
        b = add(add(b, b), s);
      }
  }
  return add(b, m);
}
static __device__ __forceinline__ F load15(const uint16_t *x, int n) { // 15 个 16 位数拼成一个元素, 再转 Montgomery
  F e, r2 = {{R2W}};
  for (int i = 0; i < 8; i++) {
    uint32_t lo = 2 * i < n ? x[2 * i] : 0, hi = 2 * i + 1 < n ? x[2 * i + 1] : 0;
    e.v[i] = lo | hi << 16;
  }
  return mul(e, r2);
}
__global__ void rowsK(const uint16_t *d, size_t stride, int nodes, int4 offLo, int4 offHi, int nr, int len, F *out, int4 dstLo, int4 dstHi) {
  long id = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (id >= (long)nodes * nr) return;
  int r = id / nodes, n = id % nodes;
  int off = r < 4 ? (&offLo.x)[r] : (&offHi.x)[r - 4], dst = r < 4 ? (&dstLo.x)[r] : (&dstHi.x)[r - 4];
  const uint16_t *x = d + n * stride + off;
  F h = {{0}};
  for (int i = 0; i < len; i += 15) h = compress(h, load15(x + i, min(15, len - i)));
  out[(size_t)n * 11 + dst] = h;
}
__global__ void kvK(const uint16_t *tr, size_t ts, const uint16_t *rot, size_t rs, int voff, int nodes, int T, F *out) { // k'[128] v[128] 303
  long id = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (id >= 8L * nodes) return;
  int g = id / nodes, n = id % nodes;
  const uint16_t *k = rot + n * rs + 4096 + g * 128, *v = tr + n * ts + voff + g * 128;
  F h = {{0}};
  for (int i = 0; i < 257; i += 15) {
    uint16_t b[15];
    for (int j = 0; j < 15; j++) { int q = i + j; b[j] = q < 128 ? k[q] : q < 256 ? v[q - 128] : q == 256 ? 303 : 0; }
    h = compress(h, load15(b, 15));
  }
  out[((size_t)(n / T) * 8 + g) * T + n % T] = h; // 顺序同 kvIdx: 层, 头组, 词
}
static thread_local char err[256];
static F rk[62];
extern "C" const char *tg_error() { return err; }
extern "C" void tg_keys(const void *k) { memcpy(rk, k, sizeof rk); }
#define C(x) do { cudaError_t e_ = (x); if (e_) { snprintf(err, sizeof err, "%s:%d %s", __FILE__, __LINE__, cudaGetErrorString(e_)); return 1; } } while (0)
static const size_t TS = 55296, RS = 5120, BLK = 32 << 20;
static const int NTH = 16;
static uint8_t *pin; // 常驻的中转内存, NTH 块
struct Seg { int fd; size_t off, n; uint8_t *dst; };
static int upload(const std::vector<Seg> &s) { // 多线程读文件并送上显卡
  std::atomic<size_t> at{0};
  std::atomic<int> bad{0};
  std::vector<std::thread> th;
  for (int w = 0; w < NTH; w++) th.emplace_back([&, w] {
      cudaStream_t st;
      if (cudaStreamCreate(&st)) { bad = 1; return; }
      for (size_t i; !bad && (i = at++) < s.size();) {
        size_t got = 0;
        uint8_t *b = pin + w * BLK;
        while (got < s[i].n) { ssize_t k = pread(s[i].fd, b + got, s[i].n - got, s[i].off + got); if (k <= 0) { bad = 2; break; } got += k; }
        if (!bad && (cudaMemcpyAsync(s[i].dst, b, s[i].n, cudaMemcpyHostToDevice, st) || cudaStreamSynchronize(st))) bad = 1;
      }
      cudaStreamDestroy(st);
    });
  for (auto &t : th) t.join();
  if (bad) snprintf(err, sizeof err, bad == 2 ? "short read" : "upload failed");
  return bad;
}
static void segs(std::vector<Seg> &v, int fd, size_t off, size_t n, uint8_t *dst) {
  for (size_t i = 0; i < n; i += BLK) v.push_back({fd, off + i, std::min(BLK, n - i), dst + i});
}
struct Fd { int f; Fd(const std::string &s) { f = open(s.c_str(), O_RDONLY); } ~Fd() { if (f >= 0) close(f); } };
struct Dev { void *p = 0; ~Dev() { if (p) cudaFree(p); } };
// rows: [33*T][11] 个元素 (第 0 层是词嵌入, 只有第 0 行); kv: [32][8][T] 个元素; per = 每批处理几层
extern "C" int tg_record(const char *dir, int T, int per, void *rows, void *kv) {
  err[0] = 0;
  C(cudaMemcpyToSymbol(RK, rk, sizeof rk));
  if (!pin) C(cudaHostAlloc((void **)&pin, NTH * BLK, cudaHostAllocDefault));
  std::string d(dir);
  Fd ft(d + "/trace.bin"), fr(d + "/rot.bin"), fe(d + "/embed.bin");
  if (ft.f < 0 || fr.f < 0 || fe.f < 0) { snprintf(err, sizeof err, "cannot open record files"); return 1; }
  struct stat a, b, c;
  fstat(ft.f, &a); fstat(fr.f, &b); fstat(fe.f, &c);
  if ((size_t)a.st_size != 64 * T * TS || (size_t)b.st_size != 64 * T * RS || (size_t)c.st_size != (size_t)T * 8192) { snprintf(err, sizeof err, "bad record size"); return 1; }
  int N = per * T;
  Dev dt, dr, dor, dok;
  C(cudaMalloc(&dt.p, 2 * N * TS)); C(cudaMalloc(&dr.p, 2 * N * RS));
  C(cudaMalloc(&dor.p, 32ul * 11 * N)); C(cudaMalloc(&dok.p, 32ul * 8 * N));
  cudaStream_t s[4];
  for (auto &x : s) C(cudaStreamCreate(&x));
  const int B = 128;
  auto run = [&](cudaStream_t st, const uint16_t *p, size_t stride, int n, int nr, int len, int4 o0, int4 o1, int4 d0, int4 d1) {
    rowsK<<<((long)n * nr + B - 1) / B, B, 0, st>>>(p, stride, n, o0, o1, nr, len, (F *)dor.p, d0, d1);
  };
  int4 z = make_int4(0, 0, 0, 0);
  std::vector<Seg> v;
  memset(rows, 0, 32ul * 11 * 33 * T);
  segs(v, fe.f, 0, T * 8192ul, (uint8_t *)dt.p); // 词嵌入
  if (upload(v)) return 1;
  C(cudaMemset(dor.p, 0, 32ul * 11 * T));
  run(s[0], (uint16_t *)dt.p, 4096, T, 1, 4096, z, z, z, z);
  C(cudaGetLastError()); C(cudaStreamSynchronize(s[0]));
  C(cudaMemcpy(rows, dor.p, 32ul * 11 * T, cudaMemcpyDeviceToHost));
  for (int l = 0; l < 32; l += per) {
    int n = std::min(per, 32 - l) * T;
    v.clear();
    segs(v, ft.f, 2ul * l * T * TS, 2ul * n * TS, (uint8_t *)dt.p);
    segs(v, fr.f, 2ul * l * T * RS, 2ul * n * RS, (uint8_t *)dr.p);
    if (upload(v)) return 1;
    const uint16_t *t = (uint16_t *)dt.p, *r = (uint16_t *)dr.p;
    // 行起点: out0 mid4096 g8192 u22528 d36864 o40960 y45056 q49152 k53248 v54272
    run(s[0], t, TS, n, 2, 14336, make_int4(8192, 22528, 0, 0), z, make_int4(2, 3, 0, 0), z);
    run(s[1], t, TS, n, 6, 4096, make_int4(0, 4096, 36864, 40960), make_int4(45056, 49152, 0, 0), make_int4(0, 1, 4, 5), make_int4(6, 7, 0, 0));
    run(s[2], r, RS, n, 1, 4096, z, z, make_int4(10, 0, 0, 0), z);
    run(s[3], t, TS, n, 2, 1024, make_int4(53248, 54272, 0, 0), z, make_int4(8, 9, 0, 0), z);
    kvK<<<(8L * n + B - 1) / B, B, 0, s[3]>>>(t, TS, r, RS, 54272, n, T, (F *)dok.p);
    C(cudaGetLastError());
    for (auto x : s) C(cudaStreamSynchronize(x));
    C(cudaMemcpy((F *)rows + (size_t)(l + 1) * T * 11, dor.p, 32ul * 11 * n, cudaMemcpyDeviceToHost));
    C(cudaMemcpy((F *)kv + (size_t)l * 8 * T, dok.p, 32ul * 8 * n, cudaMemcpyDeviceToHost));
  }
  for (auto x : s) cudaStreamDestroy(x);
  return 0;
}
