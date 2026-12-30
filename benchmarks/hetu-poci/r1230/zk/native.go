package main

import (
	crand "crypto/rand"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"math/big"
	"os"
	"runtime"
	"sync"
	"time"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	native "github.com/consensys/gnark-crypto/ecc/bn254/fr/poseidon2"
)

const T = 1 << TL

var dataDir = func() string {
	if d := os.Getenv("HETU_DATA"); d != "" {
		return d
	}
	if mode7 {
		return "../data7"
	}
	return "../data"
}()
var mode7 = os.Getenv("HETU_INT7") == "1"
var eps0 = fix(4096e-5, GP)
var fixTab [65536]*big.Int
var width = []int{H, H, I, I, H, H, H, H, 1024, 1024} // out,mid,g,u,d,o,y,q,k,v
var start = func() []int {
	o := []int{0}
	for _, w := range width {
		o = append(o, o[len(o)-1]+w)
	}
	return o
}()

func fix(x float64, g uint) *big.Int {
	f := new(big.Float).SetPrec(300).SetFloat64(x)
	f.SetMantExp(f, int(g))
	if x < 0 {
		f.Sub(f, big.NewFloat(.5))
	} else {
		f.Add(f, big.NewFloat(.5))
	}
	r, _ := f.Int(nil)
	return r
}
func bfv(i uint16) float64 { return float64(math.Float32frombits(uint32(i) << 16)) }
func tobf(x float64) uint16 {
	y := math.Float32bits(float32(x))
	return uint16((y + 32767 + ((y >> 16) & 1)) >> 16)
}
func fixed(i uint16) *big.Int { return fixTab[i] }
func fixedOf(i uint16) *big.Int {
	v := bfv(i)
	if math.IsNaN(v) || math.Abs(v) >= 1<<14 {
		return sh(120) // 必然无法通过区间检查
	}
	return fix(v, F)
}
func decode(i int) int {
	m := i & 127
	if m == 127 {
		return 0
	}
	if m >= 8 {
		m = (8 + m%8) << (m/8 - 1)
	}
	if i >= 128 {
		return -m
	}
	return m
}

// FP8 码的取整区间, 单位 2^-18, 两侧放宽 5/1024 (吸收 BF16 中间舍入)
func cell(i int) (*big.Int, *big.Int) {
	m := i & 127
	if m == 127 {
		return sh(100), new(big.Int).Neg(sh(100))
	}
	h := (decode(m) + decode(min(m+1, 126))) << 8
	l := 0
	if m > 0 {
		l = (decode(m) + decode(m-1)) << 8
	}
	l, h = l*1019/1024, (h*1029+1023)/1024
	if m == 0 {
		l = -h
	}
	if i >= 128 {
		l, h = -h, -l
	}
	return big.NewInt(int64(l)), big.NewInt(int64(h))
}

// 7 位整数码 (补码) 的取整区间, 单位与 cell 相同
func cell7(i int) (*big.Int, *big.Int) {
	v := int64(int8(i))
	if v > 63 || v < -63 {
		return sh(100), new(big.Int).Neg(sh(100))
	}
	l, h := (2*v-1)<<17, (2*v+1)<<17
	wide := func(x int64) int64 { return max(x, -x) * 5 / 1024 }
	return big.NewInt(l - wide(l)), big.NewInt(h + wide(h))
}
func initTables() {
	for i := range fixTab {
		fixTab[i] = fixedOf(uint16(i))
	}
	b := load(dataDir + "/silu.bin")
	for i := range siluVal {
		siluVal[i] = fixTab[binary.LittleEndian.Uint16(b[2*i:])]
	}
}

type E = fr.Element

func el(x any) E { var e E; _, err := e.SetInterface(x); must(err); return e }
func hsh(xs ...E) E {
	h := native.NewHasher()
	h.WriteElements(xs...)
	return h.SumDigest()
}
func pack16(x []uint16) []E {
	out := make([]E, 0, len(x)/15+1)
	var b [32]byte
	for i := 0; i < len(x); i += 15 {
		b = [32]byte{}
		for j := i; j < min(i+15, len(x)); j++ {
			binary.BigEndian.PutUint16(b[30-2*(j-i):], x[j])
		}
		var e E
		e.SetBytes(b[:])
		out = append(out, e)
	}
	return out
}
func pack8(x []byte) []E {
	out := make([]E, 0, len(x)/31+1)
	var b [32]byte
	for i := 0; i < len(x); i += 31 {
		b = [32]byte{}
		for j := i; j < min(i+31, len(x)); j++ {
			b[31-(j-i)] = x[j]
		}
		var e E
		e.SetBytes(b[:])
		out = append(out, e)
	}
	return out
}
func par(n int, f func(int)) {
	var wg sync.WaitGroup
	ch := make(chan int, 1024)
	for range runtime.GOMAXPROCS(0) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range ch {
				f(i)
			}
		}()
	}
	for i := range n {
		ch <- i
	}
	close(ch)
	wg.Wait()
}

type Tree [][]E

func grow(leaves []E) Tree {
	t := Tree{leaves}
	for len(leaves) > 1 {
		up := make([]E, len(leaves)/2)
		const b = 256
		par((len(up)+b-1)/b, func(k int) {
			for i := k * b; i < min(len(up), k*b+b); i++ {
				up[i] = hsh(leaves[2*i], leaves[2*i+1])
			}
		})
		t = append(t, up)
		leaves = up
	}
	return t
}
func (t Tree) path(i int, out []V) {
	for k := range out {
		out[k] = t[k][i>>k^1]
	}
}

// 用 leaf 替换第 i 个叶子后的根 (攻击者可自由提交自己的树)
func (t Tree) rootWith(i int, leaf E) E {
	for k := range len(t) - 1 {
		if i>>k&1 == 1 {
			leaf = hsh(t[k][i>>k^1], leaf)
		} else {
			leaf = hsh(leaf, t[k][i>>k^1])
		}
	}
	return leaf
}

// 同时替换多个叶子后的树值 (攻击者重新提交整棵树)
func (t Tree) patched(leaf map[int]E) func(k, i int) E {
	lv := []map[int]E{leaf}
	at := func(k, i int) E {
		if v, ok := lv[k][i]; ok {
			return v
		}
		return t[k][i]
	}
	for k := range len(t) - 1 {
		up := map[int]E{}
		for i := range lv[k] {
			up[i/2] = hsh(at(k, i&^1), at(k, i|1))
		}
		lv = append(lv, up)
	}
	return at
}

var kinds = []string{"q", "k", "v", "o", "g", "u", "d"}
var chans = []int{H, 1024, 1024, H, I, I, H}

func rowLen(k int) int {
	if k == 6 {
		return I
	}
	return H
}
func readAt(name string, off int64, n int) []byte {
	f, err := os.Open(name)
	must(err)
	defer f.Close()
	b := make([]byte, n)
	_, err = f.ReadAt(b, off)
	must(err)
	return b
}
func u16s(b []byte) []uint16 {
	x := make([]uint16, len(b)/2)
	for i := range x {
		x[i] = binary.LittleEndian.Uint16(b[2*i:])
	}
	return x
}
func weight(l, k, ch int) ([]byte, *big.Int) {
	n := rowLen(k)
	s := readAt(fmt.Sprintf("%s/s%d.%s", dataDir, l, kinds[k]), int64(8*ch), 8)
	return readAt(fmt.Sprintf("%s/w%d.%s", dataDir, l, kinds[k]), int64(ch)*int64(n), n), fix(math.Float64frombits(binary.LittleEndian.Uint64(s)), GW)
}
func normRow(l, which int) []uint16 {
	return u16s(load(fmt.Sprintf("%s/w%d.n%d", dataDir, l, which+1)))
}
func modelIdx(l, k, ch int) int { return l<<17 | k<<14 | ch }
func modelTree() Tree {
	leaves := make([]E, 1<<MD)
	cache := dataDir + "/model.leaves"
	if b, err := os.ReadFile(cache); err == nil && len(b) == 32<<MD {
		par(1<<MD, func(i int) { must(leaves[i].SetBytesCanonical(b[32*i : 32*i+32])) })
		ropeLeaves(leaves)
		return grow(leaves)
	}
	then := time.Now()
	for l := range 32 {
		for k := range kinds {
			if modeA && k >= 4 {
				continue
			}
			w := load(fmt.Sprintf("%s/w%d.%s", dataDir, l, kinds[k]))
			s := load(fmt.Sprintf("%s/s%d.%s", dataDir, l, kinds[k]))
			n, tag := rowLen(k), 201
			if n == I {
				tag = 202
			}
			if mode7 && (k == 4 || k == 5) {
				tag = 204
			}
			par(chans[k], func(c int) {
				sw := fix(math.Float64frombits(binary.LittleEndian.Uint64(s[8*c:])), GW)
				leaves[modelIdx(l, k, c)] = hsh(append([]E{el(tag), el(sw)}, pack8(w[c*n:c*n+n])...)...)
			})
		}
		for j := range 2 {
			leaves[modelIdx(l, 7, j)] = hsh(append([]E{el(203)}, pack16(normRow(l, j))...)...)
		}
	}
	if modeA {
		treeA(leaves)
	}
	b := make([]byte, 32<<MD)
	par(1<<MD, func(i int) { x := leaves[i].Bytes(); copy(b[32*i:], x[:]) })
	must(os.WriteFile(cache, b, 0600))
	ropeLeaves(leaves)
	t := grow(leaves)
	fmt.Println("model tree s", time.Since(then).Seconds())
	return t
}

// 一个 (层, token) 节点的全部已提交行
type Rows [12][]uint16 // 0-9 见 width; 10=q', 11=k'

// 按行内容找回硬件当时使用的 7 位码 (证明者重放中奖批次即可得到)
var devRow, devOver sync.Map

type dev struct {
	z []byte
	s float64
}

func rowKey(x []uint16) [32]byte {
	b := make([]byte, 2*len(x))
	for i, v := range x {
		binary.LittleEndian.PutUint16(b[2*i:], v)
	}
	return sha256.Sum256(b)
}
func devCodes(x []uint16, l int) ([]byte, float64, bool) {
	if v, ok := devOver.Load(rowKey(x)); ok {
		return v.(dev).z, v.(dev).s, true
	}
	v, ok := devRow.Load(rowKey(x))
	if !ok || v.([2]int)[0] != l {
		return nil, 0, false
	}
	b := readAt(dataDir+"/z7.bin", int64(l*T+v.([2]int)[1])*(H+4), H+4)
	return b[:H], float64(math.Float32frombits(binary.LittleEndian.Uint32(b[H:]))), true
}
func readRows(l, tok int) *Rows { // l = -1 为词嵌入
	r := new(Rows)
	if l < 0 {
		r[0] = u16s(readAt(dataDir+"/embed.bin", int64(tok)*H*2, H*2))
		return r
	}
	n := start[10]
	x := u16s(readAt(dataDir+"/trace.bin", int64(l*T+tok)*int64(n)*2, n*2))
	for k := range width {
		r[k] = x[start[k]:start[k+1]]
	}
	y := u16s(readAt(dataDir+"/rot.bin", int64(l*T+tok)*(H+1024)*2, (H+1024)*2))
	r[10], r[11] = y[:H], y[H:]
	if mode7 {
		devRow.Store(rowKey(r[1]), [2]int{l, tok})
	}
	return r
}
func (r *Rows) hashes() (h [NR]E) {
	for k := range h {
		if r[k] != nil {
			h[k] = hsh(pack16(r[k])...)
		}
	}
	return
}

// 每次推理一个 32 字节的秘密种子; 各叶子的盐由它派生。正式版: 种子 = HMAC(矿工私钥, 高度, 序号), 重放时可重新算出, 不必另存。
// HETU_SALT 可指定种子 (hex), 否则每次运行取系统随机数。
var saltSeed = func() E {
	b := make([]byte, 32)
	if s := os.Getenv("HETU_SALT"); s != "" {
		x, err := hex.DecodeString(s)
		must(err)
		if len(x) != 32 {
			panic("HETU_SALT must be 32 bytes")
		}
		b = x
	} else if _, err := crand.Read(b); err != nil {
		panic(err)
	}
	return seedOf(b)
}()

func seedOf(b []byte) E {
	if len(b) != 32 {
		panic("salt seed must be 32 bytes")
	}
	return hsh(el(776), el(new(big.Int).SetBytes(b[:16])), el(new(big.Int).SetBytes(b[16:])))
}

func saltOf(i int) E { return hsh(el(777), saltSeed, el(i)) }
func nodeHash(i int, h [NR]E) E {
	return hsh(append([]E{el(301), saltOf(i)}, h[:]...)...)
}
func traceIdx(l, tok int) int { return (l+1)<<TL | tok }

// 显卡版: 返回所有节点的行指纹与全部 KV 叶子; 不带显卡编译时为 nil。HETU_TREE=cpu 强制用原来的 CPU 版。
var gpuRows func(dir string) ([][NR]E, []E)

func traceTree() Tree {
	leaves := make([]E, 1<<TD)
	if gpuRows != nil && os.Getenv("HETU_TREE") != "cpu" {
		var wg sync.WaitGroup
		wg.Add(1)
		go func() { // 与显卡同时进行: 输入输出两端的叶子, 以及按行内容找回 7 位码用的索引
			defer wg.Done()
			endLeaves(leaves)
			if mode7 {
				par(32*T, func(i int) {
					x := readAt(dataDir+"/trace.bin", (int64(i)*int64(start[10])+int64(start[1]))*2, H*2)
					devRow.Store(sha256.Sum256(x), [2]int{i / T, i % T})
				})
			}
		}()
		rows, kv := gpuRows(dataDir)
		par(33*T, func(i int) { leaves[i] = nodeHash(i, rows[i]) })
		copy(leaves[KVBase:], kv)
		wg.Wait()
		return grow(leaves)
	}
	par(33*T, func(i int) {
		r := readRows(i/T-1, i%T)
		leaves[i] = nodeHash(i, r.hashes())
		if i >= T {
			for g := range 8 {
				leaves[kvIdx(i/T-1, g, i%T)] = leafKV(kvOf(r, g))
			}
		}
	})
	endLeaves(leaves)
	return grow(leaves)
}

// 同一条记录分别用显卡和 CPU 建树, 逐个比较每一层的每个值
func compareTrees(dirs []string) {
	if gpuRows == nil {
		panic("built without GPU support")
	}
	index := func() map[any]any {
		m := map[any]any{}
		devRow.Range(func(k, v any) bool { m[k] = v; return true })
		devRow.Clear()
		return m
	}
	for _, d := range dirs {
		dataDir = d
		var g Tree
		for range 3 {
			index()
			t0 := time.Now()
			g = traceTree()
			fmt.Println(d, "gpu_s", time.Since(t0).Seconds())
		}
		gi := index()
		must(os.Setenv("HETU_TREE", "cpu"))
		t0 := time.Now()
		c := traceTree()
		sec := time.Since(t0).Seconds()
		must(os.Unsetenv("HETU_TREE"))
		ci := index()
		n, bad := 0, 0
		for k := range c {
			for i := range c[k] {
				n++
				if c[k][i] != g[k][i] {
					bad++
				}
			}
		}
		for k, v := range ci {
			if gi[k] != v {
				bad++
			}
		}
		fmt.Println(d, "cpu_s", sec, "values", n, "different", bad, "index", len(ci), len(gi), "root", b32(g[TD][0]))
		if bad != 0 || len(ci) != len(gi) {
			os.Exit(1)
		}
	}
}

// 旋转位置表: 每个位置 cos[64] sin[64], 存 2^30 定点并加 2^30 变为非负
func ropeRow(tok int) []*big.Int {
	b := readAt(dataDir+"/rope.bin", int64(tok)*HD*4, HD*4)
	x := make([]*big.Int, HD)
	for i := range x {
		x[i] = fix(float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))), 30)
		x[i].Add(x[i], sh(30))
	}
	return x
}
func ropeLeaves(leaves []E) {
	for t := range T {
		x, in := ropeRow(t), []E{el(205)}
		for i := 0; i < HD; i += 7 {
			p := new(big.Int)
			for j := min(i+7, HD) - 1; j >= i; j-- {
				p.Lsh(p, 32).Add(p, x[j])
			}
			in = append(in, el(p))
		}
		leaves[modelIdx(0, 7, t+2)] = hsh(in...)
	}
}
