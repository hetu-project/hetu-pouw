package main

import "github.com/consensys/gnark/frontend"

// Normal BF16 input exponents [-16,15]. Constant FP32 coefficient
// exponents [-7,0]. Represent each rounded product in units of 2^-46.
func product(api frontend.API, x V, word int64) V {
	b := api.ToBinary(x, 16)
	e := api.Sub(api.FromBinary(b[7:15]...), 111)
	api.ToBinary(e, 5)
	m := api.Add(128, api.FromBinary(b[:7]...))
	ce := int(word>>23&255) - 127
	if ce < -7 || ce > 0 {
		panic("coefficient")
	}
	a, h := normalize(api, api.Mul(m, (word&0x7fffff)+(1<<23)), 32, 24)
	scale := pow2(api, api.Add(e, h, ce, -23), 6)
	return signed(api, api.Mul(a, scale), api.Xor(b[15], int(word>>31&1)))
}
func finish(api frontend.API, v V) V {
	sign := signOf(api, v)
	mag := signed(api, v, sign)
	api.AssertIsDifferent(mag, 0)
	m, h := normalize(api, mag, 63, 24)
	b, q := normalize(api, m, 24, 8)
	return api.Add(api.Mul(sign, 32768), api.Mul(api.Add(h, q, 127-46-23), 128), b, -128)
}
func rotate(api frontend.API, x, y V, cs [2]int64) [2]V {
	c, s := cs[0], cs[1]
	return [2]V{finish(api, api.Sub(product(api, x, c), product(api, y, s))), finish(api, api.Add(product(api, y, c), product(api, x, s)))}
}
