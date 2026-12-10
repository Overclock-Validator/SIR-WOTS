//go:build amd64

package sirwots

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/binary"
)

// DW2VerifyItem bundles one complete Dual-Window v2 authorization for SIMD batch verification.
type DW2VerifyItem struct {
	Mode          ChainMode
	NetworkID     uint32
	AccountID     [32]byte
	RecoveryEpoch uint32
	TreeRoot      [16]byte
	Auth          *DualWindowAuth
}

// VerifyDW2SigFast verifies a single DW2 (572 B / 588 B) authorization using the fastest
// available Plan9 ASM backend (AVX-512F -> AVX2 -> Generic).
func VerifyDW2SigFast(
	b Backend,
	mode ChainMode,
	networkID uint32,
	accountID [32]byte,
	recoveryEpoch uint32,
	treeRoot [16]byte,
	auth *DualWindowAuth,
) bool {
	if b == BackendAuto {
		b = DefaultBackend()
	}
	switch b {
	case BackendAVX512:
		if HasAVX512F {
			return verifyDW2SingleAVX512(mode, networkID, accountID, recoveryEpoch, treeRoot, auth)
		}
		if HasAVX2 {
			return verifyDW2SingleAVX2(mode, networkID, accountID, recoveryEpoch, treeRoot, auth)
		}
		return VerifyDW2Sig(mode, networkID, accountID, recoveryEpoch, treeRoot, auth)
	case BackendAVX2:
		if HasAVX2 {
			return verifyDW2SingleAVX2(mode, networkID, accountID, recoveryEpoch, treeRoot, auth)
		}
		return VerifyDW2Sig(mode, networkID, accountID, recoveryEpoch, treeRoot, auth)
	default:
		return VerifyDW2Sig(mode, networkID, accountID, recoveryEpoch, treeRoot, auth)
	}
}

// VerifyDW2Batch verifies a batch of DW2 authorizations across arbitrary accounts and 64-bit
// windows using Plan9 ASM AVX-512F (16-way) or AVX2 (8-way) with 0 allocs/op.
func VerifyDW2Batch(b Backend, items []DW2VerifyItem, results []bool) {
	if len(items) == 0 {
		return
	}
	if b == BackendAuto {
		b = DefaultBackend()
	}
	if len(items) == 1 {
		it := &items[0]
		results[0] = VerifyDW2SigFast(b, it.Mode, it.NetworkID, it.AccountID, it.RecoveryEpoch, it.TreeRoot, it.Auth)
		return
	}
	switch b {
	case BackendAVX512:
		if HasAVX512F {
			verifyDW2BatchAVX512(items, results)
			return
		}
		if HasAVX2 {
			verifyDW2BatchAVX2(items, results)
			return
		}
	case BackendAVX2:
		if HasAVX2 {
			verifyDW2BatchAVX2(items, results)
			return
		}
	}
	for i := range items {
		it := &items[i]
		results[i] = VerifyDW2Sig(it.Mode, it.NetworkID, it.AccountID, it.RecoveryEpoch, it.TreeRoot, it.Auth)
	}
}

func dw2ChallengeAndCtx(
	mode ChainMode,
	networkID uint32,
	accountID [32]byte,
	recoveryEpoch uint32,
	treeRoot [16]byte,
	auth *DualWindowAuth,
) ([L]uint8, [CtxIDLen]byte) {
	payloadHash := ComputeDW2PayloadHash(
		mode, auth.Flags, auth.PaymentSlot, auth.TargetWindow,
		auth.FutureRoot, auth.ExecNonce, auth.ExpirySlot, auth.ActionHash,
	)
	chalCtx := BuildDW2Context64(DomainDW2Chal, networkID, accountID, recoveryEpoch, auth.TargetWindow, auth.LeafIdx)
	var chalBuf [128]byte
	copy(chalBuf[0:64], chalCtx[:])
	copy(chalBuf[64:80], treeRoot[:])
	copy(chalBuf[80:96], auth.Salt[:])
	copy(chalBuf[96:128], payloadHash[:])
	chalFull := sha256.Sum256(chalBuf[:])
	var digest16 [16]byte
	copy(digest16[:], chalFull[0:16])

	chainCtx := BuildDW2Context64(DomainDW2Chain, networkID, accountID, recoveryEpoch, auth.TargetWindow, auth.LeafIdx)
	return UnrankV1(digest16), sha256.Sum256(chainCtx[:])
}

func foldDW2Merkle(
	networkID uint32,
	accountID [32]byte,
	recoveryEpoch uint32,
	windowID uint64,
	leafIdx uint8,
	leafPK [16]byte,
	path *[DualWindowHeight][16]byte,
) [16]byte {
	cur := leafPK
	idx := uint32(leafIdx)
	for lvl := uint16(0); lvl < uint16(DualWindowHeight); lvl++ {
		sib := path[lvl]
		pos := idx >> 1
		if (idx & 1) == 0 {
			cur = hashDW2MerkleNode(networkID, accountID, recoveryEpoch, windowID, lvl, pos, cur, sib)
		} else {
			cur = hashDW2MerkleNode(networkID, accountID, recoveryEpoch, windowID, lvl, pos, sib, cur)
		}
		idx >>= 1
	}
	return cur
}

func verifyDW2SingleAVX2(
	mode ChainMode, networkID uint32, accountID [32]byte, recoveryEpoch uint32,
	treeRoot [16]byte, auth *DualWindowAuth,
) bool {
	if auth == nil || auth.LeafIdx >= DualWindowLeaves {
		return false
	}
	digits, ctxID := dw2ChallengeAndCtx(mode, networkID, accountID, recoveryEpoch, treeRoot, auth)

	var ctxWords [8]uint32
	for k := 0; k < 8; k++ {
		ctxWords[k] = binary.BigEndian.Uint32(ctxID[k*4 : k*4+4])
	}
	var rootBuf [RootBufLen]byte
	copy(rootBuf[0:CtxIDLen], ctxID[:])

	var active [L]chainJob
	nActive := 0
	for i := 0; i < L; i++ {
		d := digits[i]
		if d == 0 {
			copy(rootBuf[CtxIDLen+i*16:CtxIDLen+(i+1)*16], auth.Openings[i][:])
		} else {
			active[nActive] = chainJob{chainIdx: uint8(i), steps: d}
			nActive++
		}
	}
	sortJobsDesc(active[:nActive])

	var w [16][8]uint32
	for lane := 0; lane < 8; lane++ {
		for k := 0; k < 8; k++ {
			w[k][lane] = ctxWords[k]
		}
		w[13][lane] = 0x80000000
		w[14][lane] = 0
		w[15][lane] = 416
	}

	var rem [8]uint8
	var laneChain [8]uint8
	nextJob := 0
	nRunning := 0

	loadLane := func(lane int, job chainJob) {
		ci := int(job.chainIdx)
		w[8][lane] = (uint32(ci) << 16) | uint32(Cap-int(job.steps))
		op := auth.Openings[ci][:]
		w[9][lane] = binary.BigEndian.Uint32(op[0:4])
		w[10][lane] = binary.BigEndian.Uint32(op[4:8])
		w[11][lane] = binary.BigEndian.Uint32(op[8:12])
		w[12][lane] = binary.BigEndian.Uint32(op[12:16])
		rem[lane] = job.steps
		laneChain[lane] = job.chainIdx
	}

	for lane := 0; lane < 8 && nextJob < nActive; lane++ {
		loadLane(lane, active[nextJob])
		nextJob++
		nRunning++
	}
	for nRunning > 0 {
		minStep := uint8(Cap + 1)
		for lane := 0; lane < 8; lane++ {
			if rem[lane] > 0 && rem[lane] < minStep {
				minStep = rem[lane]
			}
		}
		sha256Chain52x8AVX2(&w, uint64(minStep))
		for lane := 0; lane < 8; lane++ {
			if rem[lane] == 0 {
				continue
			}
			rem[lane] -= minStep
			if rem[lane] == 0 {
				dst := CtxIDLen + int(laneChain[lane])*16
				binary.BigEndian.PutUint32(rootBuf[dst:dst+4], w[9][lane])
				binary.BigEndian.PutUint32(rootBuf[dst+4:dst+8], w[10][lane])
				binary.BigEndian.PutUint32(rootBuf[dst+8:dst+12], w[11][lane])
				binary.BigEndian.PutUint32(rootBuf[dst+12:dst+16], w[12][lane])
				if nextJob < nActive {
					loadLane(lane, active[nextJob])
					nextJob++
				} else {
					nRunning--
				}
			}
		}
	}

	leafFull := sha256.Sum256(rootBuf[:])
	var leafPK [16]byte
	copy(leafPK[:], leafFull[0:16])
	cand := foldDW2Merkle(networkID, accountID, recoveryEpoch, auth.TargetWindow, auth.LeafIdx, leafPK, &auth.MerklePath)
	return subtle.ConstantTimeCompare(cand[:], treeRoot[:]) == 1
}

func verifyDW2SingleAVX512(
	mode ChainMode, networkID uint32, accountID [32]byte, recoveryEpoch uint32,
	treeRoot [16]byte, auth *DualWindowAuth,
) bool {
	if auth == nil || auth.LeafIdx >= DualWindowLeaves {
		return false
	}
	digits, ctxID := dw2ChallengeAndCtx(mode, networkID, accountID, recoveryEpoch, treeRoot, auth)

	var ctxWords [8]uint32
	for k := 0; k < 8; k++ {
		ctxWords[k] = binary.BigEndian.Uint32(ctxID[k*4 : k*4+4])
	}
	var rootBuf [RootBufLen]byte
	copy(rootBuf[0:CtxIDLen], ctxID[:])

	var active [L]chainJob
	nActive := 0
	for i := 0; i < L; i++ {
		d := digits[i]
		if d == 0 {
			copy(rootBuf[CtxIDLen+i*16:CtxIDLen+(i+1)*16], auth.Openings[i][:])
		} else {
			active[nActive] = chainJob{chainIdx: uint8(i), steps: d}
			nActive++
		}
	}
	sortJobsDesc(active[:nActive])

	var w [16][16]uint32
	for lane := 0; lane < 16; lane++ {
		for k := 0; k < 8; k++ {
			w[k][lane] = ctxWords[k]
		}
		w[13][lane] = 0x80000000
		w[14][lane] = 0
		w[15][lane] = 416
	}

	var rem [16]uint8
	var laneChain [16]uint8
	nextJob := 0
	nRunning := 0

	loadLane := func(lane int, job chainJob) {
		ci := int(job.chainIdx)
		w[8][lane] = (uint32(ci) << 16) | uint32(Cap-int(job.steps))
		op := auth.Openings[ci][:]
		w[9][lane] = binary.BigEndian.Uint32(op[0:4])
		w[10][lane] = binary.BigEndian.Uint32(op[4:8])
		w[11][lane] = binary.BigEndian.Uint32(op[8:12])
		w[12][lane] = binary.BigEndian.Uint32(op[12:16])
		rem[lane] = job.steps
		laneChain[lane] = job.chainIdx
	}

	for lane := 0; lane < 16 && nextJob < nActive; lane++ {
		loadLane(lane, active[nextJob])
		nextJob++
		nRunning++
	}
	for nRunning > 0 {
		minStep := uint8(Cap + 1)
		for lane := 0; lane < 16; lane++ {
			if rem[lane] > 0 && rem[lane] < minStep {
				minStep = rem[lane]
			}
		}
		sha256Chain52x16AVX512(&w, uint64(minStep))
		for lane := 0; lane < 16; lane++ {
			if rem[lane] == 0 {
				continue
			}
			rem[lane] -= minStep
			if rem[lane] == 0 {
				dst := CtxIDLen + int(laneChain[lane])*16
				binary.BigEndian.PutUint32(rootBuf[dst:dst+4], w[9][lane])
				binary.BigEndian.PutUint32(rootBuf[dst+4:dst+8], w[10][lane])
				binary.BigEndian.PutUint32(rootBuf[dst+8:dst+12], w[11][lane])
				binary.BigEndian.PutUint32(rootBuf[dst+12:dst+16], w[12][lane])
				if nextJob < nActive {
					loadLane(lane, active[nextJob])
					nextJob++
				} else {
					nRunning--
				}
			}
		}
	}

	leafFull := sha256.Sum256(rootBuf[:])
	var leafPK [16]byte
	copy(leafPK[:], leafFull[0:16])
	cand := foldDW2Merkle(networkID, accountID, recoveryEpoch, auth.TargetWindow, auth.LeafIdx, leafPK, &auth.MerklePath)
	return subtle.ConstantTimeCompare(cand[:], treeRoot[:]) == 1
}

func verifyDW2BatchAVX2(items []DW2VerifyItem, results []bool) {
	n := len(items)
	sc := getBatchScratch(n)
	defer batchScratchPool.Put(sc)

	ctxWords := sc.ctxWords
	rootBufs := sc.rootBufs
	hdrOK := sc.hdrOK

	for idx := 0; idx < n; idx++ {
		it := &items[idx]
		if it.Auth == nil || it.Auth.LeafIdx >= DualWindowLeaves {
			hdrOK[idx] = false
			results[idx] = false
			continue
		}
		hdrOK[idx] = true
		digits, ctxID := dw2ChallengeAndCtx(it.Mode, it.NetworkID, it.AccountID, it.RecoveryEpoch, it.TreeRoot, it.Auth)
		copy(rootBufs[idx][0:CtxIDLen], ctxID[:])
		for k := 0; k < 8; k++ {
			ctxWords[idx][k] = binary.BigEndian.Uint32(ctxID[k*4 : k*4+4])
		}
		for c := 0; c < L; c++ {
			d := digits[c]
			if d == 0 {
				copy(rootBufs[idx][CtxIDLen+c*16:CtxIDLen+(c+1)*16], it.Auth.Openings[c][:])
			} else {
				sc.buckets[d] = append(sc.buckets[d], chainJob{itemIdx: int32(idx), chainIdx: uint8(c), steps: d})
			}
		}
	}

	var w [16][8]uint32
	for lane := 0; lane < 8; lane++ {
		w[13][lane] = 0x80000000
		w[14][lane] = 0
		w[15][lane] = 416
	}
	for d := Cap; d >= 1; d-- {
		jobs := sc.buckets[d]
		full := (len(jobs) / 8) * 8
		for base := 0; base < full; base += 8 {
			for lane := 0; lane < 8; lane++ {
				job := jobs[base+lane]
				ii := job.itemIdx
				ci := int(job.chainIdx)
				for k := 0; k < 8; k++ {
					w[k][lane] = ctxWords[ii][k]
				}
				w[8][lane] = (uint32(ci) << 16) | uint32(Cap-d)
				op := items[ii].Auth.Openings[ci][:]
				w[9][lane] = binary.BigEndian.Uint32(op[0:4])
				w[10][lane] = binary.BigEndian.Uint32(op[4:8])
				w[11][lane] = binary.BigEndian.Uint32(op[8:12])
				w[12][lane] = binary.BigEndian.Uint32(op[12:16])
			}
			sha256Chain52x8AVX2(&w, uint64(d))
			for lane := 0; lane < 8; lane++ {
				job := jobs[base+lane]
				dst := CtxIDLen + int(job.chainIdx)*16
				rb := rootBufs[job.itemIdx][:]
				binary.BigEndian.PutUint32(rb[dst:dst+4], w[9][lane])
				binary.BigEndian.PutUint32(rb[dst+4:dst+8], w[10][lane])
				binary.BigEndian.PutUint32(rb[dst+8:dst+12], w[11][lane])
				binary.BigEndian.PutUint32(rb[dst+12:dst+16], w[12][lane])
			}
		}
		if full < len(jobs) {
			sc.tails = append(sc.tails, jobs[full:]...)
		}
	}
	tails := sc.tails
	for base := 0; base < len(tails); base += 8 {
		cnt := len(tails) - base
		if cnt > 8 {
			cnt = 8
		}
		for lane := 0; lane < cnt; lane++ {
			job := tails[base+lane]
			ii := job.itemIdx
			ci := int(job.chainIdx)
			for k := 0; k < 8; k++ {
				w[k][lane] = ctxWords[ii][k]
			}
			w[8][lane] = (uint32(ci) << 16) | uint32(Cap-int(job.steps))
			op := items[ii].Auth.Openings[ci][:]
			w[9][lane] = binary.BigEndian.Uint32(op[0:4])
			w[10][lane] = binary.BigEndian.Uint32(op[4:8])
			w[11][lane] = binary.BigEndian.Uint32(op[8:12])
			w[12][lane] = binary.BigEndian.Uint32(op[12:16])
		}
		curDone := uint8(0)
		for lane := cnt - 1; lane >= 0; lane-- {
			job := tails[base+lane]
			if job.steps > curDone {
				sha256Chain52x8AVX2(&w, uint64(job.steps-curDone))
				curDone = job.steps
			}
			dst := CtxIDLen + int(job.chainIdx)*16
			rb := rootBufs[job.itemIdx][:]
			binary.BigEndian.PutUint32(rb[dst:dst+4], w[9][lane])
			binary.BigEndian.PutUint32(rb[dst+4:dst+8], w[10][lane])
			binary.BigEndian.PutUint32(rb[dst+8:dst+12], w[11][lane])
			binary.BigEndian.PutUint32(rb[dst+12:dst+16], w[12][lane])
		}
	}

	full8 := (n / 8) * 8
	if full8 > 0 {
		var h [8][8]uint32
		var blk8 [8][16][8]uint32
		for base := 0; base < full8; base += 8 {
			for k := 0; k < 8; k++ {
				iv := sha256IVWords[k]
				for l := 0; l < 8; l++ {
					h[k][l] = iv
				}
			}
			for b := 0; b < 7; b++ {
				baseOff := b * 64
				for l := 0; l < 8; l++ {
					rb := rootBufs[base+l][baseOff : baseOff+64]
					for k := 0; k < 16; k++ {
						blk8[b][k][l] = binary.BigEndian.Uint32(rb[k*4 : k*4+4])
					}
				}
			}
			for l := 0; l < 8; l++ {
				rb := rootBufs[base+l][448:496]
				for k := 0; k < 12; k++ {
					blk8[7][k][l] = binary.BigEndian.Uint32(rb[k*4 : k*4+4])
				}
				blk8[7][12][l] = 0x80000000
				blk8[7][13][l] = 0
				blk8[7][14][l] = 0
				blk8[7][15][l] = 3968
			}
			sha256MultiBlockx8AVX2(&h, &blk8[0], 8)
			for l := 0; l < 8; l++ {
				idx := base + l
				if !hdrOK[idx] {
					continue
				}
				it := &items[idx]
				var leafPK [16]byte
				binary.BigEndian.PutUint32(leafPK[0:4], h[0][l])
				binary.BigEndian.PutUint32(leafPK[4:8], h[1][l])
				binary.BigEndian.PutUint32(leafPK[8:12], h[2][l])
				binary.BigEndian.PutUint32(leafPK[12:16], h[3][l])
				cand := foldDW2Merkle(it.NetworkID, it.AccountID, it.RecoveryEpoch, it.Auth.TargetWindow, it.Auth.LeafIdx, leafPK, &it.Auth.MerklePath)
				results[idx] = subtle.ConstantTimeCompare(cand[:], it.TreeRoot[:]) == 1
			}
		}
	}
	for idx := full8; idx < n; idx++ {
		if !hdrOK[idx] {
			continue
		}
		it := &items[idx]
		leafFull := sha256.Sum256(rootBufs[idx][:])
		var leafPK [16]byte
		copy(leafPK[:], leafFull[0:16])
		cand := foldDW2Merkle(it.NetworkID, it.AccountID, it.RecoveryEpoch, it.Auth.TargetWindow, it.Auth.LeafIdx, leafPK, &it.Auth.MerklePath)
		results[idx] = subtle.ConstantTimeCompare(cand[:], it.TreeRoot[:]) == 1
	}
}

func verifyDW2BatchAVX512(items []DW2VerifyItem, results []bool) {
	n := len(items)
	sc := getBatchScratch(n)
	defer batchScratchPool.Put(sc)

	ctxWords := sc.ctxWords
	rootBufs := sc.rootBufs
	hdrOK := sc.hdrOK

	for idx := 0; idx < n; idx++ {
		it := &items[idx]
		if it.Auth == nil || it.Auth.LeafIdx >= DualWindowLeaves {
			hdrOK[idx] = false
			results[idx] = false
			continue
		}
		hdrOK[idx] = true
		digits, ctxID := dw2ChallengeAndCtx(it.Mode, it.NetworkID, it.AccountID, it.RecoveryEpoch, it.TreeRoot, it.Auth)
		copy(rootBufs[idx][0:CtxIDLen], ctxID[:])
		for k := 0; k < 8; k++ {
			ctxWords[idx][k] = binary.BigEndian.Uint32(ctxID[k*4 : k*4+4])
		}
		for c := 0; c < L; c++ {
			d := digits[c]
			if d == 0 {
				copy(rootBufs[idx][CtxIDLen+c*16:CtxIDLen+(c+1)*16], it.Auth.Openings[c][:])
			} else {
				sc.buckets[d] = append(sc.buckets[d], chainJob{itemIdx: int32(idx), chainIdx: uint8(c), steps: d})
			}
		}
	}

	var w [16][16]uint32
	for lane := 0; lane < 16; lane++ {
		w[13][lane] = 0x80000000
		w[14][lane] = 0
		w[15][lane] = 416
	}
	for d := Cap; d >= 1; d-- {
		jobs := sc.buckets[d]
		full := (len(jobs) / 16) * 16
		for base := 0; base < full; base += 16 {
			for lane := 0; lane < 16; lane++ {
				job := jobs[base+lane]
				ii := job.itemIdx
				ci := int(job.chainIdx)
				for k := 0; k < 8; k++ {
					w[k][lane] = ctxWords[ii][k]
				}
				w[8][lane] = (uint32(ci) << 16) | uint32(Cap-d)
				op := items[ii].Auth.Openings[ci][:]
				w[9][lane] = binary.BigEndian.Uint32(op[0:4])
				w[10][lane] = binary.BigEndian.Uint32(op[4:8])
				w[11][lane] = binary.BigEndian.Uint32(op[8:12])
				w[12][lane] = binary.BigEndian.Uint32(op[12:16])
			}
			sha256Chain52x16AVX512(&w, uint64(d))
			for lane := 0; lane < 16; lane++ {
				job := jobs[base+lane]
				dst := CtxIDLen + int(job.chainIdx)*16
				rb := rootBufs[job.itemIdx][:]
				binary.BigEndian.PutUint32(rb[dst:dst+4], w[9][lane])
				binary.BigEndian.PutUint32(rb[dst+4:dst+8], w[10][lane])
				binary.BigEndian.PutUint32(rb[dst+8:dst+12], w[11][lane])
				binary.BigEndian.PutUint32(rb[dst+12:dst+16], w[12][lane])
			}
		}
		if full < len(jobs) {
			sc.tails = append(sc.tails, jobs[full:]...)
		}
	}
	tails := sc.tails
	for base := 0; base < len(tails); base += 16 {
		cnt := len(tails) - base
		if cnt > 16 {
			cnt = 16
		}
		for lane := 0; lane < cnt; lane++ {
			job := tails[base+lane]
			ii := job.itemIdx
			ci := int(job.chainIdx)
			for k := 0; k < 8; k++ {
				w[k][lane] = ctxWords[ii][k]
			}
			w[8][lane] = (uint32(ci) << 16) | uint32(Cap-int(job.steps))
			op := items[ii].Auth.Openings[ci][:]
			w[9][lane] = binary.BigEndian.Uint32(op[0:4])
			w[10][lane] = binary.BigEndian.Uint32(op[4:8])
			w[11][lane] = binary.BigEndian.Uint32(op[8:12])
			w[12][lane] = binary.BigEndian.Uint32(op[12:16])
		}
		curDone := uint8(0)
		for lane := cnt - 1; lane >= 0; lane-- {
			job := tails[base+lane]
			if job.steps > curDone {
				sha256Chain52x16AVX512(&w, uint64(job.steps-curDone))
				curDone = job.steps
			}
			dst := CtxIDLen + int(job.chainIdx)*16
			rb := rootBufs[job.itemIdx][:]
			binary.BigEndian.PutUint32(rb[dst:dst+4], w[9][lane])
			binary.BigEndian.PutUint32(rb[dst+4:dst+8], w[10][lane])
			binary.BigEndian.PutUint32(rb[dst+8:dst+12], w[11][lane])
			binary.BigEndian.PutUint32(rb[dst+12:dst+16], w[12][lane])
		}
	}

	full16 := (n / 16) * 16
	if full16 > 0 {
		var h [8][16]uint32
		var blk8 [8][16][16]uint32
		for base := 0; base < full16; base += 16 {
			for k := 0; k < 8; k++ {
				iv := sha256IVWords[k]
				for l := 0; l < 16; l++ {
					h[k][l] = iv
				}
			}
			for b := 0; b < 7; b++ {
				baseOff := b * 64
				for l := 0; l < 16; l++ {
					rb := rootBufs[base+l][baseOff : baseOff+64]
					for k := 0; k < 16; k++ {
						blk8[b][k][l] = binary.BigEndian.Uint32(rb[k*4 : k*4+4])
					}
				}
			}
			for l := 0; l < 16; l++ {
				rb := rootBufs[base+l][448:496]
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
				idx := base + l
				if !hdrOK[idx] {
					continue
				}
				it := &items[idx]
				var leafPK [16]byte
				binary.BigEndian.PutUint32(leafPK[0:4], h[0][l])
				binary.BigEndian.PutUint32(leafPK[4:8], h[1][l])
				binary.BigEndian.PutUint32(leafPK[8:12], h[2][l])
				binary.BigEndian.PutUint32(leafPK[12:16], h[3][l])
				cand := foldDW2Merkle(it.NetworkID, it.AccountID, it.RecoveryEpoch, it.Auth.TargetWindow, it.Auth.LeafIdx, leafPK, &it.Auth.MerklePath)
				results[idx] = subtle.ConstantTimeCompare(cand[:], it.TreeRoot[:]) == 1
			}
		}
	}
	for idx := full16; idx < n; idx++ {
		if !hdrOK[idx] {
			continue
		}
		it := &items[idx]
		leafFull := sha256.Sum256(rootBufs[idx][:])
		var leafPK [16]byte
		copy(leafPK[:], leafFull[0:16])
		cand := foldDW2Merkle(it.NetworkID, it.AccountID, it.RecoveryEpoch, it.Auth.TargetWindow, it.Auth.LeafIdx, leafPK, &it.Auth.MerklePath)
		results[idx] = subtle.ConstantTimeCompare(cand[:], it.TreeRoot[:]) == 1
	}
}
