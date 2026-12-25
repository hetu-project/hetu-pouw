//go:build icicle

package main

import (
	"fmt"
	"github.com/consensys/gnark/backend/accelerated/icicle"
	gpu "github.com/consensys/gnark/backend/accelerated/icicle/groth16/bn254"
	"github.com/consensys/gnark/backend/groth16"
	native "github.com/consensys/gnark/backend/groth16/bn254"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
	csbn "github.com/consensys/gnark/constraint/bn254"
	rec "github.com/consensys/gnark/std/recursion/groth16"
	device "github.com/ingonyama-zk/icicle-gnark/v3/wrappers/golang/runtime"
	"os"
	"sync"
	"time"
)

const backendName = "ICICLE CUDA BN254"
const repeats = 4

var loadBackend sync.Once

func makeProver(cs constraint.ConstraintSystem, pk groth16.ProvingKey) func(witness.Witness) (groth16.Proof, error) {
	// Optional for pipelined local builds where key setup finishes first.
	if path := os.Getenv("HETU_READY_FILE"); path != "" {
		start := time.Now()
		for {
			if _, err := os.Stat(path); err == nil {
				break
			}
			if time.Since(start) > 10*time.Minute {
				panic("CUDA backend unavailable")
			}
			time.Sleep(time.Second)
		}
	}
	loadBackend.Do(func() {
		if state := device.LoadBackendFromEnvOrDefault(); state != device.Success {
			panic(state.AsString())
		}
	})
	n, status := device.GetDeviceCount()
	if status != device.Success || n < 1 {
		panic("missing device")
	}
	cfg, err := icicle.NewConfig(icicle.WithProverOptions(rec.GetNativeProverOptions(field, field)), icicle.WithBackend(icicle.CUDA), icicle.WithDeviceID(0), icicle.WithPinKeysToGPU(os.Getenv("HETU_PIN") == "1"))
	must(err)
	fmt.Println("prover device", cfg.Backend.String(), cfg.DeviceID, "visible", n)
	key := &gpu.ProvingKey{ProvingKey: *pk.(*native.ProvingKey)}
	return func(w witness.Witness) (groth16.Proof, error) {
		return gpu.Prove(cs.(*csbn.R1CS), key, w, cfg)
	}
}
