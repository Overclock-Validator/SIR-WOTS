package sirwots

import (
	"fmt"
	"testing"
)

func TestXmssOutOfOrderShredAndGossipVerification(t *testing.T) {
	// Height 8 -> 256 out-of-order FEC sets per 4-slot leader window, 614 B sig (< Falcon-512's 666 B!)
	if got := XmssSigLen(8); got != 614 {
		t.Fatalf("XmssSigLen(8) = %d, want 614", got)
	}
	if got := XmssSigLen(16); got != 742 {
		t.Fatalf("XmssSigLen(16) = %d, want 742", got)
	}

	var seed, valID [32]byte
	seed[0], seed[31] = 0x5A, 0xA5
	valID[0], valID[31] = 0x11, 0x99
	win := XmssWindowContext{
		NetworkID:   1,
		ValidatorID: valID,
		WindowID:    42,
		Epoch:       7,
	}

	signer, err := NewXmssWindow(seed, win, 8)
	if err != nil {
		t.Fatal(err)
	}

	// Sign 64 leaves completely out of order (reverse/interleaved arrival on Turbine UDP!)
	items := make([]XmssVerifyItem, 64)
	expected := make([]bool, 64)
	for i := 0; i < 64; i++ {
		leafIdx := uint32((255 - i*3) & 255)
		var payload [32]byte
		payload[0] = byte(i)
		payload[31] = byte(leafIdx)
		var optRand [16]byte
		optRand[0] = byte(i)

		sig, err := signer.SignOutOfOrder(leafIdx, optRand, payload)
		if err != nil {
			t.Fatal(err)
		}
		if len(sig) != 614 {
			t.Fatalf("expected 614 B height-8 sig, got %d", len(sig))
		}

		ok := true
		if i%4 == 3 {
			ok = false
			switch (i / 4) % 4 {
			case 0:
				sig[22+10*16] ^= 0x01 // tampered WOTS opening
			case 1:
				sig[XmssHeaderLen+3*16] ^= 0x80 // tampered Merkle sibling
			case 2:
				sig[5] ^= 0x01 // tampered leaf_idx
			case 3:
				payload[0] ^= 0x01 // tampered FEC-set Merkle root
			}
		}
		items[i] = XmssVerifyItem{
			Window:      win,
			TreeRoot:    signer.TreeRoot,
			PayloadHash: payload,
			SigBytes:    sig,
		}
		expected[i] = ok
	}

	backends := []Backend{BackendGeneric}
	if HasAVX2 {
		backends = append(backends, BackendAVX2)
	}
	if HasAVX512F {
		backends = append(backends, BackendAVX512)
	}

	for _, b := range backends {
		for _, bs := range []int{1, 2, 7, 8, 16, 32, 64} {
			got := make([]bool, bs)
			VerifyXmssBatchWithBackend(b, items[:bs], got)
			for i := 0; i < bs; i++ {
				if got[i] != expected[i] {
					t.Fatalf("XMSS backend=%s B=%d idx=%d: got %v, want %v",
						b, bs, i, got[i], expected[i])
				}
			}
		}
	}
}

func BenchmarkVerifyXmssHeight8(b *testing.B) {
	var seed, valID [32]byte
	seed[0] = 0x77
	valID[0] = 0x22
	win := XmssWindowContext{NetworkID: 1, ValidatorID: valID, WindowID: 1, Epoch: 1}
	signer, err := NewXmssWindow(seed, win, 8)
	if err != nil {
		b.Fatal(err)
	}

	items := make([]XmssVerifyItem, 64)
	for i := 0; i < 64; i++ {
		var payload [32]byte
		payload[0] = byte(i)
		sig, err := signer.SignOutOfOrder(uint32(255-i), [16]byte{byte(i)}, payload)
		if err != nil {
			b.Fatal(err)
		}
		items[i] = XmssVerifyItem{
			Window:      win,
			TreeRoot:    signer.TreeRoot,
			PayloadHash: payload,
			SigBytes:    sig,
		}
	}

	backends := []Backend{BackendGeneric}
	if HasAVX2 {
		backends = append(backends, BackendAVX2)
	}
	if HasAVX512F {
		backends = append(backends, BackendAVX512)
	}
	for _, bk := range backends {
		for _, bs := range []int{1, 16, 64} {
			b.Run(fmt.Sprintf("%s/h8_614B/B=%d", bk.String(), bs), func(b *testing.B) {
				results := make([]bool, bs)
				sub := items[:bs]
				VerifyXmssBatchWithBackend(bk, sub, results)
				for i, ok := range results {
					if !ok {
						b.Fatalf("fixture %d failed", i)
					}
				}
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					VerifyXmssBatchWithBackend(bk, sub, results)
				}
				b.StopTimer()
				sec := b.Elapsed().Seconds()
				if sec > 0 {
					total := float64(b.N) * float64(bs)
					b.ReportMetric(total/sec, "verifs/core/s")
					b.ReportMetric((sec*1e6)/total, "us/sig")
				}
			})
		}
	}
}
