"""Bench-0: 不运行模型, 能否满足文档所列的单切片约束?
按 benchmarks/B.md + docs/implementation-spec.md 重建关系, 纯标准库。
替代项: SHA-256 代替 Poseidon2; 权重为合成 E4M3FN; 直接检查约束, 不生成 Groth16。
攻击者只读公开权重行, 从不执行 Attention / Gate / Up 投影 / 上一层。
"""
import hashlib, json, math, random, struct, time
from fractions import Fraction as F
from operator import mul
L, K, D = 32, 14336, 4096
GAMMA = F(28348640333379378965560634190203138867, 9093965441702390230077565266207493324800)

def dec(c):                      # E4M3FN -> 整数 (值*512)
    s, e, m = c >> 7, (c >> 3) & 15, c & 7
    if e == 15 and m == 7: return None
    v = m if e == 0 else (8 + m) << (e - 1)
    return -v if s else v
T = [dec(c) for c in range(256)]
FIN = [c for c in range(256) if T[c] is not None]
POS = sorted((T[c], c) for c in FIN if c < 128)
def quant(x):                    # 实数 -> 最近 E4M3FN, 平局取偶
    a = abs(x) * 512
    c = min(POS, key=lambda p: (abs(p[0] - a), p[1] & 1))[1]
    return c | (128 if x < 0 else 0)
def bf16(x):                     # 正规数范围舍入到 BF16
    x = F(x)
    if x == 0: return x
    e = math.frexp(float(abs(x)))[1] - 8
    u = F(2) ** e
    return round(x / u) * u
def half_ulp(x): return F(2) ** (math.frexp(float(abs(x)))[1] - 9) if x else F(0)
def silu(x): return x / (1 + math.exp(-x))
def norm(ms, x, w): return bf16(F(w * float(x) / math.sqrt(ms + 1e-5)))
H = lambda *b: hashlib.sha256(b''.join(len(x).to_bytes(4, 'big') + x for x in b)).digest()
def tree(xs):
    lv = [list(xs)]
    while len(lv[-1]) > 1: lv.append([H(lv[-1][i], lv[-1][i+1]) for i in range(0, len(lv[-1]), 2)])
    return lv
def path(t, i): return [t[d][(i >> d) ^ 1] for d in range(len(t) - 1)]
def climb(x, i, p):
    for s in p:
        x = H(s, x) if i & 1 else H(x, s); i >>= 1
    return x
pk = lambda xs: struct.pack('<%dd' % len(xs), *map(float, xs))
def leaf(l, j, w):
    return H(bytes([l]), j.to_bytes(2, 'big'), bytes([w['g0'], w['u0']]), w['a'], pk([w['sa'], w['C'], w['nx']]), pk(w['ri']), pk(w['ro']))

def verify(l, j, w, row, sw, rw, wroot, wp, troot, tp):
    """返回失败的约束名列表; 空列表 = 接受"""
    bad = []
    if climb(H(row, pk([sw])), l, wp) != wroot: bad.append('weight_root')
    if climb(leaf(l, j, w), l, tp) != troot: bad.append('trajectory_root')
    if quant(silu(T[w['g0']] / 512) * T[w['u0']] / 512) != w['a'][0]: bad.append('silu_x_up_item0')
    pr = list(map(mul, map(T.__getitem__, w['a']), map(T.__getitem__, row)))
    s = w['sa'] * sw / (512 * 512)
    if abs(w['C'] - s * sum(pr)) > GAMMA * s * sum(map(abs, pr)) + half_ulp(w['C']): bad.append('l1_dot')
    if bf16(w['ri'][j] + w['C']) != w['ro'][j]: bad.append('residual')
    if norm(sum(float(x) ** 2 for x in w['ro']) / D, w['ro'][j], rw) != w['nx']: bad.append('rmsnorm')
    return bad

def forge(rng, j, row, sw, rw):  # 唯一投影计算: 一次 14336 点积
    a = bytearray(rng.choices(FIN, k=K)); g0, u0 = rng.choice(FIN), rng.choice(FIN)
    a[0] = quant(silu(T[g0] / 512) * T[u0] / 512)
    sa = F(1, 4096)
    C = bf16(sa * sw * sum(map(mul, map(T.__getitem__, a), map(T.__getitem__, row))) / 2**18)
    ri = [bf16(F(rng.gauss(0, 1))) for _ in range(D)]; ro = list(ri); ro[j] = bf16(ri[j] + C)
    nx = norm(sum(float(x) ** 2 for x in ro) / D, ro[j], rw)
    return dict(a=bytes(a), g0=g0, u0=u0, sa=sa, C=C, ri=ri, ro=ro, nx=nx)

def main():
    rng = random.Random(20261225); t0 = time.time(); out = {}
    js = [rng.randrange(D) for _ in range(L)]
    rows = [bytes(rng.choices(FIN, k=K)) for _ in range(L)]
    sw, rw = F(1, 4096), 0.5
    wt = tree([H(r, pk([sw])) for r in rows]); wroot = wt[-1][0]
    acc = tot = 0; ft = 0
    for trial in range(20):
        t = time.time(); ws = [forge(rng, js[l], rows[l], sw, rw) for l in range(L)]
        tt = tree([leaf(l, js[l], ws[l]) for l in range(L)]); ft += time.time() - t
        for l in range(L):       # 穷举所有可抽层, 不依赖抽签运气
            tot += 1; acc += not verify(l, js[l], ws[l], rows[l], sw, rw, wroot, path(wt, l), tt[-1][0], path(tt, l))
    out['A_fixed_channel'] = dict(trajectories=20, accepted=acc, total=tot, forge_s_per_trajectory_python=ft / 20)
    # 负对照: 每项都重建轨迹根, 只有 post_commit 沿用旧根
    l = 7; base = ws[l]; neg = {}
    def run(w, row=rows[l], recommit=True):
        x = list(ws); x[l] = w; t2 = tree([leaf(i, js[i], x[i]) for i in range(L)]) if recommit else tt
        return verify(l, js[l], w, row, sw, rw, wroot, path(wt, l), t2[-1][0], path(t2, l))
    neg['control_unmodified'] = run(base)
    neg['unregistered_weight'] = run(base, bytes(rng.choices(FIN, k=K)))
    b = bytearray(base['a']); b[0] ^= 0x40 if T[b[0] ^ 0x40] is not None else 1; neg['wrong_item0'] = run({**base, 'a': bytes(b)})
    c = base['C'] + 100; neg['wrong_dot'] = run({**base, 'C': c})
    r = list(base['ro']); r[js[l]] += 1; neg['wrong_residual'] = run({**base, 'ro': r})
    neg['wrong_norm'] = run({**base, 'nx': base['nx'] + 1})
    r = list(base['ri']); r[(js[l] + 1) % D] += 1; neg['post_commit_change'] = run({**base, 'ri': r}, recommit=False)
    out['negative_controls'] = neg
    # B: 通道在承诺之后才抽 (位置仍固定). 攻击者对一个 token 算完整 Down.
    a = bytearray(rng.choices(FIN, k=K)); g0, u0 = rng.choice(FIN), rng.choice(FIN); a[0] = quant(silu(T[g0]/512)*T[u0]/512)
    ai = [T[x] for x in a]; ok = 0
    ri = [bf16(F(rng.gauss(0, 1))) for _ in range(D)]
    W = [bytes(rng.choices(FIN, k=K)) for _ in range(256)]   # 256 行合成权重
    Cs = [bf16(sw * sw * sum(map(mul, ai, map(T.__getitem__, W[j % 256]))) / 2**18) for j in range(D)]
    ro = [bf16(x + y) for x, y in zip(ri, Cs)]; ms = sum(float(x) ** 2 for x in ro) / D
    wt2 = tree([H(W[j % 256], pk([sw])) for j in range(D)])
    for j in range(D):
        w = dict(a=bytes(a), g0=g0, u0=u0, sa=sw, C=Cs[j], ri=ri, ro=ro, nx=norm(ms, ro[j], rw))
        pr = list(map(mul, ai, map(T.__getitem__, W[j % 256]))); s = sw * sw / 2**18
        ok += (abs(w['C'] - s * sum(pr)) <= GAMMA * s * sum(map(abs, pr)) + half_ulp(w['C'])
               and bf16(ri[j] + w['C']) == ro[j] and climb(H(W[j % 256], pk([sw])), j, path(wt2, j)) == wt2[-1][0]
               and quant(silu(T[g0]/512)*T[u0]/512) == a[0])
    out['B_channel_after_commit'] = dict(accepted=ok, total=D, layers=1, distinct_weight_rows=256)
    honest = 1829587348619264 // 32   # 01.md 七投影 MAC / 32 批, 不含 Attention 内积
    out['mac_per_batch'] = dict(honest_seven_projections=honest, A=L*K, A_ratio=L*K/honest,
        B=L*K*D, B_ratio=L*K*D/honest, C_full_MLP_one_token=3*L*K*D, C_ratio=3*L*K*D/honest)
    out['wall_s'] = time.time() - t0
    json.dump(out, open('result.json', 'w'), indent=1); print(json.dumps(out, indent=1))
main()
