"""R37. Signed base-256 reference, using only Python integers and CPU.

Run: python3 -B ref.py
Each output is a pair of rank-128 dot products L·Y + X·T. The independent
oracle is an unbounded integer sum. A two-plane choice is valid only if all
participating X and Y elements fit. This tests arithmetic, not device code.
"""
import json
import random

R = 128
K = 18_944
BOUND = 128*K
LO2, HI2 = -128*257, 127*257
LO3, HI3 = -128*65_793, 127*65_793
MASK = (1 << 32)-1
SEED = 370723


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def i32(v):
    return ((v + (1 << 31)) & MASK) - (1 << 31)


def digits(z):
    """Least significant signed byte first. Reject out-of-range high bytes."""
    lo = ((z + 128) & 255) - 128
    q = (z - lo) // 256
    mid = ((q + 128) & 255) - 128
    hi = (q - mid) // 256
    if not -128 <= hi <= 127:
        raise OverflowError(z)
    return lo, mid, hi


def fits(z):
    return LO2 <= z <= HI2


def planes(rows_x, rows_y):
    """Select a common width for a rectangle, including all inner positions."""
    return 2 if (all(fits(x) for row in rows_x for x in row) and
                 all(fits(y) for row in rows_y for y in row)) else 3


def dot(a, b):
    check(len(a) == len(b) == R, 'rank mismatch')
    return sum(x*y for x, y in zip(a, b))


def packed(row):
    return tuple(zip(*(digits(z) for z in row)))


def combine(l, xp, yp, t, width):
    """Non-saturating byte products, with uint32 shifts and final signed view."""
    value = 0
    for j in range(width-1, -1, -1):
        c = dot(l, yp[j]) + dot(xp[j], t)
        check(abs(c) <= 2*R*32*128, 'plane overflow')
        value = ((value << 8) + c) & MASK
    return i32(value)


def compare(l, x, y, t, raw=0):
    oracle = dot(l, y) + dot(x, t)
    xp, yp = packed(x), packed(y)
    count = planes([x], [y])
    high = any(xp[2]) or any(yp[2])
    check((count==3) == high, 'wrong width')
    for width in {3, count}:
        got = combine(l, xp, yp, t, width)
        check(got == i32(oracle), 'signed dot differs from unbounded oracle')
        check(i32(raw-got) == i32(raw-oracle), 'subtraction mismatch')
    return count, oracle


def exhaustive():
    check((LO2,HI2,LO3,HI3)==(-32896,32639,-8421504,8355711), 'thresholds')
    short = 0
    for z in range(-BOUND, BOUND+1):
        a,b,c = digits(z)
        if a + 256*b + 65536*c != z or ((c == 0) != fits(z)):
            raise AssertionError((z,a,b,c))
        short += c == 0
    check(short == 65536, 'number of two-byte values')
    for edge in [LO3,LO2,-32768,-129,-128,0,127,128,32767,HI2,HI3]:
        for delta in [-2,-1,0,1,2]:
            z = edge + delta
            if LO3 <= z <= HI3:
                # Independent unsigned packing after shifting the full domain.
                alt = tuple(b-128 for b in (z-LO3).to_bytes(3,'little'))
                check(digits(z)==alt, 'independent digit encoding')
            else:
                try:
                    digits(z)
                except OverflowError:
                    continue
                raise AssertionError('three-byte overflow silently wrapped')
    return dict(values=2*BOUND+1, two_planes=short, three_planes=2*BOUND+1-short)


def bad_rules():
    # Signed int16 and absolute-value cutoffs both disagree with the true interval.
    check(fits(-32896) and not fits(32640) and fits(-32640), 'asymmetry')
    check(not fits(32767) and fits(-32769), 'int16 is not the threshold')
    zero = [0]*R
    one = [1]+[0]*(R-1)
    errors = []
    for z in [LO2-1,HI2+1]:
        row = [z]+[0]*(R-1)
        for l,x,y,t in [(zero,row,zero,one),(one,zero,row,zero)]:
            width, oracle = compare(l,x,y,t)
            wrong = combine(l,packed(x),packed(y),t,2)
            check(width==3 and abs(wrong-oracle)==65536, 'dropped top byte')
            errors.append(wrong-oracle)
    # High bytes +1 and -1 sum to zero but their multipliers differ.
    x = [HI2+1, LO2-1]+[0]*(R-2)
    check(sum(packed(x)[2])==0 and planes([x],[zero])==3, 'cancelling flags')
    check(combine(zero,packed(x),packed(zero),one,2)!=dot(x,one), 'unsafe flag sum')
    # A zero high-plane dot can also be accidental; selection stays conservative.
    check(compare(one,x,x,[-v for v in one])==(3,0), 'accidental cancellation')
    return errors


def mixed_tiles():
    # Two 128-row blocks by two 256-row blocks, with 64-column stripes.
    # Include outliers only at a final lane or either side of a stripe boundary.
    x = [[0]*R for _ in range(256)]
    y = [[0]*R for _ in range(512)]
    x[0][0],x[127][-1],x[255][-1] = LO2,HI2,LO2-1
    y[0][-1],y[255][0] = HI2,LO2
    y[256+63][0],y[256+64][-1],y[-1][-1] = HI2+1,LO2-1,BOUND
    l = [31]+[0]*(R-2)+[-32]
    t = [-32]+[0]*(R-2)+[31]
    cases = mismatches = 0
    widths = []
    strips = []
    for i in range(0,256,128):
        for j in range(0,512,256):
            xs,ys=x[i:i+128],y[j:j+256]
            width = planes(xs,ys)
            widths.append(width)
            sw = [planes(xs,ys[k:k+64]) for k in range(0,256,64)]
            strips.append(sw)
            check(width==max(sw), 'tile vs strip selection')
            # Evaluate all distinct vector pairs exactly; expand their counts
            # over repeated zero rows to cover every position and every stripe.
            for k in range(4):
                for a,na in histogram(xs).items():
                    for b,nb in histogram(ys[k*64:(k+1)*64]).items():
                        target = dot(l,b)+dot(a,t)
                        xp,yp=packed(a),packed(b)
                        for w in {3,width,sw[k]}:
                            check(combine(l,xp,yp,t,w)==target,'mixed block mismatch')
                        if combine(l,xp,yp,t,2)!=target:
                            mismatches += na*nb
                        cases += na*nb
    check(widths==[2,3,3,3], 'both sides must be safe')
    check(strips[1]==[3,3,2,3], 'stripe boundary')
    check(cases==256*512 and mismatches>0, 'mixed tile coverage')
    return dict(widths=widths,strips=strips,outputs=cases,forced_two_errors=mismatches)


def histogram(rows):
    result={}
    for row in rows:
        key=tuple(row)
        result[key]=result.get(key,0)+1
    return result


def stress(rng):
    # Independent X and Y may exceed signed 32-bit after dot products. Check the
    # residue against Python integers rather than asserting an impossible bound.
    wraps=0
    for x0 in (-BOUND,BOUND,LO2,HI2,LO3,HI3):
        for y0 in (-BOUND,BOUND,LO2,HI2,LO3,HI3):
            for l0 in (-32,31):
                for t0 in (-32,31):
                    _,ref=compare([l0]*R,[x0]*R,[y0]*R,[t0]*R,-(1<<31))
                    wraps+=i32(ref)!=ref
    check(wraps>0,'no modular overflow exercised')
    counts={'2':0,'3':0}
    for trial in range(1200):
        l=[rng.randint(-32,31) for _ in range(R)]
        t=[rng.randint(-32,31) for _ in range(R)]
        x=[rng.randint(LO2,HI2) for _ in range(R)]
        y=[rng.randint(LO2,HI2) for _ in range(R)]
        kind=trial%4
        if kind&1:
            x[rng.randrange(R)]=rng.choice([LO2-1,HI2+1,-BOUND,BOUND])
        if kind&2:
            y[rng.randrange(R)]=rng.choice([LO2-1,HI2+1,-BOUND,BOUND])
        if kind==3:
            x[:R-1]=[rng.randint(-BOUND,BOUND) for _ in range(R-1)]
            y[:R-1]=[rng.randint(-BOUND,BOUND) for _ in range(R-1)]
            x[-1]=BOUND
        w,_=compare(l,x,y,t,rng.randint(-(1<<31),(1<<31)-1))
        check(w==(2 if kind==0 else 3),'random branch')
        counts[str(w)]+=1
    return dict(extreme_cases=144,extreme_wraps=wraps,random_width_counts=counts)


def full_dots(rng):
    # Correlated factors: A' = A + LR^T, B' = B + TS^T; X = AS, Y = B'R.
    # R and S have one +1 and one -1 in each row. Direct AB is the oracle.
    counts={'2':0,'3':0}
    for trial in range(12):
        l=[rng.randint(-32,31) for _ in range(R)]
        t=[rng.randint(-32,31) for _ in range(R)]
        x,y=[0]*R,[0]*R
        raw=ref=0
        if trial<4:
            l[:2],t[:2]=[31,-32],[31,-32]
        for _ in range(K):
            if trial<4:
                a=63 if not trial&1 else -63
                b=63 if not trial&2 else -63
                rp,rn,sp,sn=0,1,0,1
            else:
                a,b=rng.randint(-63,63),rng.randint(-63,63)
                rp,rn=rng.sample(range(R),2)
                sp,sn=rng.sample(range(R),2)
            ap,bp=a+l[rp]-l[rn],b+t[sp]-t[sn]
            raw+=ap*bp
            ref+=a*b
            x[sp]+=a
            x[sn]-=a
            y[rp]+=bp
            y[rn]-=bp
        width,correction=compare(l,x,y,t,raw)
        check(raw-correction==ref and abs(ref)<=K*63*63,'full dot algebra')
        check(i32(raw-combine(l,packed(x),packed(y),t,width))==ref,'full dot signed result')
        counts[str(width)]+=1
    check(all(counts.values()),'full dots must exercise both paths')
    return counts


def main():
    rng=random.Random(SEED)
    print(json.dumps(dict(seed=SEED,thresholds=exhaustive(),counterexample_errors=bad_rules(),
                          mixed=mixed_tiles(),products=stress(rng),full_dots=full_dots(rng)),
                     sort_keys=True))


if __name__=='__main__':
    main()
