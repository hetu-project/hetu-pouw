package main

import (
	"fmt"
	"math/rand"
	"testing"
)

// 猜内容攻击: 攻击者看到上链的输入指纹, 手里有 2000 条候选提问 (含真的那条), 逐条算指纹比对
func TestGuess(t *testing.T) {
	real := readSeq()
	secret := saltSeed
	hit := func(target, guess E) (n int) {
		saltSeed = guess
		rg := rand.New(rand.NewSource(1))
		for i := range 2000 {
			s := real.copy()
			if i != 777 {
				for j := range 32 {
					s.Id[20+j] = rg.Intn(Vocab)
				}
			}
			if s.order() == target {
				n++
			}
		}
		return
	}
	fixed := el(0)
	saltSeed = fixed
	pub := real.order()
	a := hit(pub, fixed)
	saltSeed = secret
	pub = real.order()
	b := hit(pub, fixed)
	saltSeed = secret
	fmt.Println("固定盐: 命中", a, "随机盐(攻击者不知道种子): 命中", b, "种子每次不同:", secret != fixed)
	if a != 1 || b != 0 {
		t.Fail()
	}
}
