package sirwots

import (
	"crypto/sha256"
	"fmt"
	"testing"
)

func TestDW2CodexAcceptanceAndRustInteropVectors(t *testing.T) {
	var seed, account [32]byte
	for i := range seed {
		seed[i] = 0x42
		account[i] = 0xAA
	}

	signer := NewDW2Signer(ChainModeSolanaExpiry, seed, 101, account, 0)
	w0 := signer.BuildWindow(0)
	w1 := signer.BuildWindow(1)
	w2 := signer.BuildWindow(2)

	// 1. Exact Rust <-> Go w0.Root interop check
	wantW0Root := [16]byte{
		0xce, 0x2f, 0x3e, 0x79, 0x20, 0xb5, 0xe2, 0x94,
		0xf2, 0x46, 0x3a, 0x1b, 0x12, 0xa1, 0x4a, 0x43,
	}
	if w0.Root != wantW0Root {
		t.Fatalf("Rust<->Go w0.Root mismatch: got %x want %x", w0.Root, wantW0Root)
	}

	var zeroRoot [16]byte
	var act1, act2, act3, act4 [32]byte
	var r1, r2, r3, r4, r5 [16]byte
	for i := range act1 {
		act1[i] = 0x11
		act2[i] = 0x22
		act3[i] = 0x33
		act4[i] = 0x44
	}
	for i := range r1 {
		r1[i] = 0x01
		r2[i] = 0x02
		r3[i] = 0x03
		r4[i] = 0x04
		r5[i] = 0x05
	}

	// 2. Sign Alice's original (slot 0, leaf 0), Alice's replacement (slot 0, leaf 1),
	//    Bob's independent payment (slot 2, leaf 2), reserved leaf 31 rotation-only, and rollover!
	aliceOrig, err := signer.SignPayment(w0, false, zeroRoot, 0, 500, act1, r1)
	if err != nil {
		t.Fatal(err)
	}
	aliceRepl, err := signer.ReplacePayment(w0, 0, false, zeroRoot, 0, 500, act2, r2)
	if err != nil {
		t.Fatal(err)
	}
	bobPay, err := signer.SignPayment(w0, false, zeroRoot, 0, 500, act3, r3)
	if err != nil {
		t.Fatal(err)
	}
	rotOnly, err := signer.SignRotationOnly(w0, w2.Root, 600, r4)
	if err != nil {
		t.Fatal(err)
	}
	rollPay, err := signer.SignPayment(w1, true, w2.Root, 0, 700, act4, r5)
	if err != nil {
		t.Fatal(err)
	}

	st := NewDualWindowState(ChainModeSolanaExpiry, 101, account, 0, w0.Root, w1.Root)
	if _, err := st.AuthorizeAndApply(aliceRepl, 100); err != nil || st.IntentBitmap != 1 || st.SpentLeafBitmap != 2 {
		t.Fatalf("replacement state: slot mask %b, leaf mask %b, error %v", st.IntentBitmap, st.SpentLeafBitmap, err)
	}
	otherSlot := *aliceRepl
	otherSlot.PaymentSlot = 3
	if _, err := st.AuthorizeAndApply(&otherSlot, 100); err != ErrWindowLeafSpent {
		t.Fatalf("spent leaf on unused slot: %v", err)
	}

	// 3. Exact Rust <-> Go wire vector checks for ALL THREE formats: normal (572 B), replacement (572 B), rollover (588 B)!
	wireNorm := aliceOrig.MarshalWire()
	wireRepl := aliceRepl.MarshalWire()
	wireRoll := rollPay.MarshalWire()
	if len(wireNorm) != 572 || len(wireRepl) != 572 || len(wireRoll) != 588 {
		t.Fatalf("wire lengths = %d/%d/%d, want 572/572/588", len(wireNorm), len(wireRepl), len(wireRoll))
	}

	wantNormSHA := [32]byte{
		0xc5, 0xf0, 0xf7, 0xad, 0x17, 0x7d, 0xcc, 0x7d,
		0x40, 0xdf, 0x2b, 0x98, 0xb1, 0x09, 0xab, 0xe6,
		0x99, 0xd5, 0x9b, 0x01, 0xd2, 0x68, 0x73, 0x1f,
		0xc0, 0x91, 0xc4, 0x3d, 0x6d, 0x93, 0x7e, 0xa4,
	}
	wantReplSHA := [32]byte{
		0xdc, 0xfa, 0x1b, 0x6e, 0x7e, 0x47, 0xb3, 0x1e,
		0x81, 0x65, 0x6e, 0x80, 0x07, 0x15, 0x6d, 0x1b,
		0x21, 0x8e, 0xca, 0x70, 0x40, 0xf3, 0x1d, 0x0c,
		0xd9, 0x6c, 0x2c, 0xc4, 0x80, 0xed, 0x63, 0xe5,
	}
	wantRollSHA := [32]byte{
		0x65, 0x84, 0xdd, 0xed, 0xb2, 0x90, 0x8a, 0x1b,
		0x4e, 0xc9, 0x56, 0x88, 0x44, 0x70, 0x1d, 0xd3,
		0x05, 0xc5, 0x13, 0x1a, 0x33, 0xfe, 0x02, 0x77,
		0xce, 0xee, 0x5f, 0xc3, 0x9b, 0x49, 0xb8, 0x88,
	}
	if got := sha256.Sum256(wireNorm); got != wantNormSHA {
		t.Fatalf("Rust<->Go norm572 mismatch: got %x want %x", got, wantNormSHA)
	}
	if got := sha256.Sum256(wireRepl); got != wantReplSHA {
		t.Fatalf("Rust<->Go repl572 mismatch: got %x want %x", got, wantReplSHA)
	}
	if got := sha256.Sum256(wireRoll); got != wantRollSHA {
		t.Fatalf("Rust<->Go roll588 mismatch: got %x want %x", got, wantRollSHA)
	}

	// Verify round-trip wire deserialization
	rtNorm, err := UnmarshalDW2Wire(wireNorm, 0, 500, act1)
	if err != nil || rtNorm.PaymentSlot != 0 || rtNorm.LeafIdx != 0 {
		t.Fatalf("UnmarshalDW2Wire failed: %v", err)
	}

	// 4. Codex's exact 6-permutation + failed-CPI + rotation-only leaf 31 + rollover acceptance test!
	orders := [][3]int{
		{0, 1, 2}, {0, 2, 1}, {1, 0, 2},
		{1, 2, 0}, {2, 0, 1}, {2, 1, 0},
	}
	for _, perm := range orders {
		st := NewDualWindowState(ChainModeSolanaExpiry, 101, account, 0, w0.Root, w1.Root)
		aliceSlot0Count := 0
		bobPaid := false
		for _, id := range perm {
			switch id {
			case 0:
				_, err := st.AuthorizeAndApply(aliceOrig, 100)
				if err == nil {
					aliceSlot0Count++
				} else if err != ErrWindowIntentSpent {
					t.Fatalf("unexpected err on aliceOrig: %v", err)
				}
			case 1:
				_, err := st.AuthorizeAndApply(aliceRepl, 100)
				if err == nil {
					aliceSlot0Count++
				} else if err != ErrWindowIntentSpent {
					t.Fatalf("unexpected err on aliceRepl: %v", err)
				}
			case 2:
				if _, err := st.AuthorizeAndApply(bobPay, 100); err != nil {
					t.Fatalf("Bob independent payment failed: %v", err)
				}
				bobPaid = true
			}
		}
		if aliceSlot0Count != 1 || !bobPaid || st.IntentBitmap != ((1<<0)|(1<<2)) {
			t.Fatalf("invariant violated: slot0=%d bob=%v bitmap=%b", aliceSlot0Count, bobPaid, st.IntentBitmap)
		}

		// Both rollover paths work: (a) reserved leaf 31 rotation-only escape, (b) rollover payment
		escSt := st
		outEsc, err := escSt.AuthorizeAndApply(rotOnly, 101)
		if err != nil || !outEsc.RotationOnly || escSt.WindowID != 1 || escSt.IntentBitmap != 0 {
			t.Fatalf("rotation-only escape failed: out=%+v err=%v", outEsc, err)
		}
		rollSt := st
		outRoll, err := rollSt.AuthorizeAndApply(rollPay, 101)
		if err != nil || !outRoll.RolledOver || rollSt.WindowID != 1 || rollSt.IntentBitmap != (1<<0) {
			t.Fatalf("rollover payment failed: out=%+v err=%v", outRoll, err)
		}
	}
}

// BenchmarkDualWindowH5Batch benchmarks real vectorized DW2 (572 B, full 64-bit window_id)
// verification with STRICT one-time leaf discipline (distinct (WindowID, LeafIdx) per fixture!).
func BenchmarkDualWindowH5Batch(b *testing.B) {
	var seed, account [32]byte
	for i := range seed {
		seed[i] = byte(i + 1)
		account[i] = byte(0xA0 + i)
	}

	const maxBatch = 128
	items := make([]DW2VerifyItem, maxBatch)
	var zeroRoot [16]byte
	signer := NewDW2Signer(ChainModeSolanaExpiry, seed, 101, account, 0)
	winCache := make(map[uint64]*DW2WindowTree)

	for i := 0; i < maxBatch; i++ {
		winID := uint64(i / int(OrdinaryLeaves))
		tree, ok := winCache[winID]
		if !ok {
			tree = signer.BuildWindow(winID)
			winCache[winID] = tree
		}
		var act [32]byte
		var rnd [16]byte
		act[0] = byte(i)
		rnd[0] = byte(i + 1)
		auth, err := signer.SignPayment(tree, false, zeroRoot, 0, 1000+uint64(i), act, rnd)
		if err != nil {
			b.Fatal(err)
		}
		items[i] = DW2VerifyItem{
			Mode:          ChainModeSolanaExpiry,
			NetworkID:     101,
			AccountID:     account,
			RecoveryEpoch: 0,
			TreeRoot:      tree.Root,
			Auth:          auth,
		}
	}

	results := make([]bool, maxBatch)
	// Verify all 128 fixtures pass on AVX2/AVX-512 before timing
	VerifyDW2Batch(DefaultBackend(), items, results)
	for i, ok := range results {
		if !ok {
			b.Fatalf("DW2 batch item %d failed verification", i)
		}
	}

	backends := []Backend{BackendGeneric, BackendAVX2}
	if HasAVX512F {
		backends = append(backends, BackendAVX512)
	}
	for _, backend := range backends {
		for _, batchSize := range []int{1, 8, 16, 128} {
			name := fmt.Sprintf("%s/B=%d", backend.String(), batchSize)
			b.Run(name, func(b *testing.B) {
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					VerifyDW2Batch(backend, items[:batchSize], results[:batchSize])
				}
				b.StopTimer()
				sec := b.Elapsed().Seconds()
				if sec > 0 {
					verifs := float64(b.N * batchSize)
					b.ReportMetric(verifs/sec, "verifs/s")
					b.ReportMetric((sec/verifs)*1e6, "us/sig")
				}
			})
		}
	}
}
