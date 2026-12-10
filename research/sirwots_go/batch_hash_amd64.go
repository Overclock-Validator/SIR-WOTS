//go:build amd64

package sirwots

import "encoding/binary"

//go:noescape
func sha256MultiBlockx8AVX2(h *[8][8]uint32, blocks *[16][8]uint32, nBlocks uint64)

//go:noescape
func sha256MultiBlockx16AVX512(h *[8][16]uint32, blocks *[16][16]uint32, nBlocks uint64)

var sha256IVWords = [8]uint32{
	0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
	0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
}

// hashCtxAndChalx8AVX2 computes ctx_id (64 B -> 2 blocks) and challenge128 (152 B -> 3 blocks)
// for 8 items simultaneously using 8-way AVX2 Plan9 ASM.
func hashCtxAndChalx8AVX2(
	items []VerifyItem,
	ctxWordsOut [][8]uint32,
	rootBufs [][RootBufLen]byte,
	chalOut *[8][16]byte,
) {
	var h [8][8]uint32
	var blk3 [3][16][8]uint32

	// --- 1. ContextID: 64 B ("MTH1" ...) -> 2 blocks ---
	for k := 0; k < 8; k++ {
		iv := sha256IVWords[k]
		for l := 0; l < 8; l++ {
			h[k][l] = iv
		}
	}
	for l := 0; l < 8; l++ {
		c := &items[l].Ctx
		blk3[0][0][l] = 0x4D544831 // "MTH1"
		blk3[0][1][l] = c.NetworkID
		for k := 0; k < 8; k++ {
			blk3[0][2+k][l] = binary.BigEndian.Uint32(c.WalletPDA[k*4 : k*4+4])
		}
		blk3[0][10][l] = c.LaneID
		blk3[0][11][l] = c.RecoveryEpoch
		blk3[0][12][l] = uint32(c.Gen >> 32)
		blk3[0][13][l] = uint32(c.Gen)
		blk3[0][14][l] = 0
		blk3[0][15][l] = 0

		blk3[1][0][l] = 0x80000000
		for k := 1; k < 15; k++ {
			blk3[1][k][l] = 0
		}
		blk3[1][15][l] = 512 // 64 * 8
	}
	sha256MultiBlockx8AVX2(&h, &blk3[0], 2)
	for l := 0; l < 8; l++ {
		for k := 0; k < 8; k++ {
			w := h[k][l]
			ctxWordsOut[l][k] = w
			binary.BigEndian.PutUint32(rootBufs[l][k*4:k*4+4], w)
		}
	}

	// --- 2. Challenge128: 152 B ("MTM1" ...) -> 3 blocks ---
	for k := 0; k < 8; k++ {
		iv := sha256IVWords[k]
		for l := 0; l < 8; l++ {
			h[k][l] = iv
		}
	}
	for l := 0; l < 8; l++ {
		it := &items[l]
		ab := it.AuthBytes[:]
		blk3[0][0][l] = 0x4D544D31 // "MTM1" (rest of blk3[0][1..15] is already populated!)

		// Block 1: pk_root[16] || next_pk[16] || salt[16] || expiry[8] || action_hash[0..8]
		blk3[1][0][l] = binary.BigEndian.Uint32(it.PKRoot[0:4])
		blk3[1][1][l] = binary.BigEndian.Uint32(it.PKRoot[4:8])
		blk3[1][2][l] = binary.BigEndian.Uint32(it.PKRoot[8:12])
		blk3[1][3][l] = binary.BigEndian.Uint32(it.PKRoot[12:16])
		blk3[1][4][l] = binary.BigEndian.Uint32(ab[2:6])
		blk3[1][5][l] = binary.BigEndian.Uint32(ab[6:10])
		blk3[1][6][l] = binary.BigEndian.Uint32(ab[10:14])
		blk3[1][7][l] = binary.BigEndian.Uint32(ab[14:18])
		blk3[1][8][l] = binary.BigEndian.Uint32(ab[18:22])
		blk3[1][9][l] = binary.BigEndian.Uint32(ab[22:26])
		blk3[1][10][l] = binary.BigEndian.Uint32(ab[26:30])
		blk3[1][11][l] = binary.BigEndian.Uint32(ab[30:34])
		blk3[1][12][l] = uint32(it.Action.ExpirySlot >> 32)
		blk3[1][13][l] = uint32(it.Action.ExpirySlot)
		blk3[1][14][l] = binary.BigEndian.Uint32(it.Action.ActionHash[0:4])
		blk3[1][15][l] = binary.BigEndian.Uint32(it.Action.ActionHash[4:8])

		// Block 2: action_hash[8..32] (6 words) || 0x80000000 || 0*8 || 1216
		blk3[2][0][l] = binary.BigEndian.Uint32(it.Action.ActionHash[8:12])
		blk3[2][1][l] = binary.BigEndian.Uint32(it.Action.ActionHash[12:16])
		blk3[2][2][l] = binary.BigEndian.Uint32(it.Action.ActionHash[16:20])
		blk3[2][3][l] = binary.BigEndian.Uint32(it.Action.ActionHash[20:24])
		blk3[2][4][l] = binary.BigEndian.Uint32(it.Action.ActionHash[24:28])
		blk3[2][5][l] = binary.BigEndian.Uint32(it.Action.ActionHash[28:32])
		blk3[2][6][l] = 0x80000000
		for k := 7; k < 15; k++ {
			blk3[2][k][l] = 0
		}
		blk3[2][15][l] = 1216 // 152 * 8
	}
	sha256MultiBlockx8AVX2(&h, &blk3[0], 3)
	for l := 0; l < 8; l++ {
		binary.BigEndian.PutUint32(chalOut[l][0:4], h[0][l])
		binary.BigEndian.PutUint32(chalOut[l][4:8], h[1][l])
		binary.BigEndian.PutUint32(chalOut[l][8:12], h[2][l])
		binary.BigEndian.PutUint32(chalOut[l][12:16], h[3][l])
	}
}

// hashRoot496x8AVX2 computes the 496-byte root commitment (8 blocks) for 8 items simultaneously
// and performs full 16-byte constant-time equality checks against items[l].PKRoot.
func hashRoot496x8AVX2(
	items []VerifyItem,
	rootBufs [][RootBufLen]byte,
	hdrOK []bool,
	results []bool,
) {
	var h [8][8]uint32
	var blk8 [8][16][8]uint32

	for k := 0; k < 8; k++ {
		iv := sha256IVWords[k]
		for l := 0; l < 8; l++ {
			h[k][l] = iv
		}
	}
	for b := 0; b < 7; b++ {
		baseOff := b * 64
		for l := 0; l < 8; l++ {
			rb := rootBufs[l][baseOff : baseOff+64]
			for k := 0; k < 16; k++ {
				blk8[b][k][l] = binary.BigEndian.Uint32(rb[k*4 : k*4+4])
			}
		}
	}
	// Block 7: bytes 448..496 (12 words) || 0x80000000 || 0 || 0 || 3968
	for l := 0; l < 8; l++ {
		rb := rootBufs[l][448:496]
		for k := 0; k < 12; k++ {
			blk8[7][k][l] = binary.BigEndian.Uint32(rb[k*4 : k*4+4])
		}
		blk8[7][12][l] = 0x80000000
		blk8[7][13][l] = 0
		blk8[7][14][l] = 0
		blk8[7][15][l] = 3968 // 496 * 8
	}
	sha256MultiBlockx8AVX2(&h, &blk8[0], 8)
	for l := 0; l < 8; l++ {
		if !hdrOK[l] {
			continue
		}
		pk := items[l].PKRoot[:]
		diff := (h[0][l] ^ binary.BigEndian.Uint32(pk[0:4])) |
			(h[1][l] ^ binary.BigEndian.Uint32(pk[4:8])) |
			(h[2][l] ^ binary.BigEndian.Uint32(pk[8:12])) |
			(h[3][l] ^ binary.BigEndian.Uint32(pk[12:16]))
		results[l] = diff == 0
	}
}

// hashCtxAndChalx16AVX512 computes ctx_id (2 blocks) and challenge128 (3 blocks)
// for 16 items simultaneously using zero-spill 16-way AVX-512F Plan9 ASM.
func hashCtxAndChalx16AVX512(
	items []VerifyItem,
	ctxWordsOut [][8]uint32,
	rootBufs [][RootBufLen]byte,
	chalOut *[16][16]byte,
) {
	var h [8][16]uint32
	var blk3 [3][16][16]uint32

	// --- 1. ContextID: 64 B ("MTH1" ...) -> 2 blocks ---
	for k := 0; k < 8; k++ {
		iv := sha256IVWords[k]
		for l := 0; l < 16; l++ {
			h[k][l] = iv
		}
	}
	for l := 0; l < 16; l++ {
		c := &items[l].Ctx
		blk3[0][0][l] = 0x4D544831 // "MTH1"
		blk3[0][1][l] = c.NetworkID
		for k := 0; k < 8; k++ {
			blk3[0][2+k][l] = binary.BigEndian.Uint32(c.WalletPDA[k*4 : k*4+4])
		}
		blk3[0][10][l] = c.LaneID
		blk3[0][11][l] = c.RecoveryEpoch
		blk3[0][12][l] = uint32(c.Gen >> 32)
		blk3[0][13][l] = uint32(c.Gen)
		blk3[0][14][l] = 0
		blk3[0][15][l] = 0

		blk3[1][0][l] = 0x80000000
		for k := 1; k < 15; k++ {
			blk3[1][k][l] = 0
		}
		blk3[1][15][l] = 512
	}
	sha256MultiBlockx16AVX512(&h, &blk3[0], 2)
	for l := 0; l < 16; l++ {
		for k := 0; k < 8; k++ {
			w := h[k][l]
			ctxWordsOut[l][k] = w
			binary.BigEndian.PutUint32(rootBufs[l][k*4:k*4+4], w)
		}
	}

	// --- 2. Challenge128: 152 B ("MTM1" ...) -> 3 blocks ---
	for k := 0; k < 8; k++ {
		iv := sha256IVWords[k]
		for l := 0; l < 16; l++ {
			h[k][l] = iv
		}
	}
	for l := 0; l < 16; l++ {
		it := &items[l]
		ab := it.AuthBytes[:]
		blk3[0][0][l] = 0x4D544D31 // "MTM1"

		blk3[1][0][l] = binary.BigEndian.Uint32(it.PKRoot[0:4])
		blk3[1][1][l] = binary.BigEndian.Uint32(it.PKRoot[4:8])
		blk3[1][2][l] = binary.BigEndian.Uint32(it.PKRoot[8:12])
		blk3[1][3][l] = binary.BigEndian.Uint32(it.PKRoot[12:16])
		blk3[1][4][l] = binary.BigEndian.Uint32(ab[2:6])
		blk3[1][5][l] = binary.BigEndian.Uint32(ab[6:10])
		blk3[1][6][l] = binary.BigEndian.Uint32(ab[10:14])
		blk3[1][7][l] = binary.BigEndian.Uint32(ab[14:18])
		blk3[1][8][l] = binary.BigEndian.Uint32(ab[18:22])
		blk3[1][9][l] = binary.BigEndian.Uint32(ab[22:26])
		blk3[1][10][l] = binary.BigEndian.Uint32(ab[26:30])
		blk3[1][11][l] = binary.BigEndian.Uint32(ab[30:34])
		blk3[1][12][l] = uint32(it.Action.ExpirySlot >> 32)
		blk3[1][13][l] = uint32(it.Action.ExpirySlot)
		blk3[1][14][l] = binary.BigEndian.Uint32(it.Action.ActionHash[0:4])
		blk3[1][15][l] = binary.BigEndian.Uint32(it.Action.ActionHash[4:8])

		blk3[2][0][l] = binary.BigEndian.Uint32(it.Action.ActionHash[8:12])
		blk3[2][1][l] = binary.BigEndian.Uint32(it.Action.ActionHash[12:16])
		blk3[2][2][l] = binary.BigEndian.Uint32(it.Action.ActionHash[16:20])
		blk3[2][3][l] = binary.BigEndian.Uint32(it.Action.ActionHash[20:24])
		blk3[2][4][l] = binary.BigEndian.Uint32(it.Action.ActionHash[24:28])
		blk3[2][5][l] = binary.BigEndian.Uint32(it.Action.ActionHash[28:32])
		blk3[2][6][l] = 0x80000000
		for k := 7; k < 15; k++ {
			blk3[2][k][l] = 0
		}
		blk3[2][15][l] = 1216
	}
	sha256MultiBlockx16AVX512(&h, &blk3[0], 3)
	for l := 0; l < 16; l++ {
		binary.BigEndian.PutUint32(chalOut[l][0:4], h[0][l])
		binary.BigEndian.PutUint32(chalOut[l][4:8], h[1][l])
		binary.BigEndian.PutUint32(chalOut[l][8:12], h[2][l])
		binary.BigEndian.PutUint32(chalOut[l][12:16], h[3][l])
	}
}

// hashRoot496x16AVX512 computes the 496-byte root commitment (8 blocks) for 16 items simultaneously
// and performs full 16-byte constant-time equality checks against items[l].PKRoot.
func hashRoot496x16AVX512(
	items []VerifyItem,
	rootBufs [][RootBufLen]byte,
	hdrOK []bool,
	results []bool,
) {
	var h [8][16]uint32
	var blk8 [8][16][16]uint32

	for k := 0; k < 8; k++ {
		iv := sha256IVWords[k]
		for l := 0; l < 16; l++ {
			h[k][l] = iv
		}
	}
	for b := 0; b < 7; b++ {
		baseOff := b * 64
		for l := 0; l < 16; l++ {
			rb := rootBufs[l][baseOff : baseOff+64]
			for k := 0; k < 16; k++ {
				blk8[b][k][l] = binary.BigEndian.Uint32(rb[k*4 : k*4+4])
			}
		}
	}
	for l := 0; l < 16; l++ {
		rb := rootBufs[l][448:496]
		for k := 0; k < 12; k++ {
			blk8[7][k][l] = binary.BigEndian.Uint32(rb[k*4 : k*4+4])
		}
		blk8[7][12][l] = 0x80000000
		blk8[7][13][l] = 0
		blk8[7][14][l] = 0
		blk8[7][15][l] = 3968
	}
	sha256MultiBlockx16AVX512(&h, &blk8[0], 8)
	for l := 0; l < 16; l++ {
		if !hdrOK[l] {
			continue
		}
		pk := items[l].PKRoot[:]
		diff := (h[0][l] ^ binary.BigEndian.Uint32(pk[0:4])) |
			(h[1][l] ^ binary.BigEndian.Uint32(pk[4:8])) |
			(h[2][l] ^ binary.BigEndian.Uint32(pk[8:12])) |
			(h[3][l] ^ binary.BigEndian.Uint32(pk[12:16]))
		results[l] = diff == 0
	}
}
