"""若 PoW 中奖矩阵强制等于 down_in: 任意给定的 down_in[0] 能否找到 (gate0, up0) 使衔接约束成立?"""
import pathlib
src = pathlib.Path(__file__).with_name('forge.py').read_text().rsplit('\nmain()', 1)[0]
exec(src)
hit = set()
for g in FIN:
    s = silu(T[g] / 512)
    for u in FIN: hit.add(quant(s * T[u] / 512))
# +0/-0 数值相同, 按数值计
vals = {T[c] for c in FIN}; print('reachable values', len({T[c] for c in hit} & vals), 'of', len(vals))
