//go:build icicle

package main

// #cgo LDFLAGS: -L${SRCDIR} -lhetutree -Wl,-rpath,${SRCDIR}
// #include <stdlib.h>
// extern const char *tg_error();
// extern void tg_keys(const void *k);
// extern int tg_record(const char *dir, int T, int per, void *rows, void *kv);
import "C"

import (
	"os"
	"strconv"
	"sync"
	"unsafe"

	native "github.com/consensys/gnark-crypto/ecc/bn254/fr/poseidon2"
)

var treeKeys = sync.OnceFunc(func() {
	var k []E
	for _, r := range native.GetDefaultParameters().RoundKeys {
		k = append(k, r...)
	}
	if len(k) != 62 {
		panic("unexpected poseidon2 parameters")
	}
	C.tg_keys(unsafe.Pointer(&k[0]))
})

func init() {
	gpuRows = func(dir string) ([][NR]E, []E) {
		treeKeys()
		per := min(32, 16384/T) // 每批层数, 约占 2 GB 显存: 2,048 词 8 层, 512 词 32 层
		if s := os.Getenv("HETU_TREE_LAYERS"); s != "" {
			n, e := strconv.Atoi(s)
			must(e)
			per = n
		}
		rows, kv := make([][NR]E, 33*T), make([]E, 32*8*T)
		d := C.CString(dir)
		defer C.free(unsafe.Pointer(d))
		if C.tg_record(d, T, C.int(per), unsafe.Pointer(&rows[0]), unsafe.Pointer(&kv[0])) != 0 {
			panic("gpu tree: " + C.GoString(C.tg_error()))
		}
		return rows, kv
	}
}
