//go:build !fastsolve

package main

import "github.com/consensys/gnark/constraint"

func prepare(constraint.ConstraintSystem) {}
func compareSolvers(string, string)       { panic("build with -tags fastsolve") }
