//go:build amd64

package sirwots

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/binary"
)

// VerifyXmss verifies a single out-of-order XMSS-SirWOTS signature (e.g. 614 B height-8
// shred/FEC-set signature) using the fastest available Plan9 ASM backend (AVX-512F -> AVX2 -> Generic).
func VerifyXmss(w XmssWindowContext, treeRoot [16]byte, payloadHash [32]byte, sigBytes []byte) bool {
	return VerifyXmssWithBackend(DefaultBackend(), w, treeRoot, payloadHash, sigBytes)
}

// VerifyXmssWithBackend verifies a single out-of-order XMSS-SirWOTS signature using backend b.
func VerifyXmssWithBackend(b Backend, w XmssWindowContext, treeRoot [16]byte, payloadHash [32]byte, sigBytes []byte) bool {
	if b == BackendAuto {
		b = DefaultBackend()
	}
	switch b {
	case BackendAVX512:
		if HasAVX512F {
			return verifyXmssSingleAVX512(w, treeRoot, payloadHash, sigBytes)
		}
		if HasAVX2 {
			return verifyXmssSingleAVX2(w, treeRoot, payloadHash, sigBytes)
		}
		return VerifyXmssGeneric(w, treeRoot, payloadHash, sigBytes)
	case BackendAVX2:
		if HasAVX2 {
			return verifyXmssSingleAVX2(w, treeRoot, payloadHash, sigBytes)
		}
		return VerifyXmssGeneric(w, treeRoot, payloadHash, sigBytes)
	default:
		return VerifyXmssGeneric(w, treeRoot, payloadHash, sigBytes)
	}
}

// VerifyXmssBatch verifies a batch of out-of-order XMSS-SirWOTS signatures across arbitrary
// validators, windows, and leaf indices using the fastest available Plan9 ASM backend.
func VerifyXmssBatch(items []XmssVerifyItem, results []bool) {
	VerifyXmssBatchWithBackend(DefaultBackend(), items, results)
}

// VerifyXmssBatchWithBackend verifies a batch of out-of-order XMSS-SirWOTS signatures with backend b.
func VerifyXmssBatchWithBackend(b Backend, items []XmssVerifyItem, results []bool) {
	if len(items) == 0 {
		return
	}
	if b == BackendAuto {
		b = DefaultBackend()
	}
	if len(items) == 1 {
		results[0] = VerifyXmssWithBackend(b, items[0].Window, items[0].TreeRoot, items[0].PayloadHash, items[0].SigBytes)
		return
	}
	switch b {
	case BackendAVX512:
		if HasAVX512F {
			verifyXmssBatchAVX512(items, results)
			return
		}
		if HasAVX2 {
			verifyXmssBatchAVX2(items, results)
			return
		}
		VerifyXmssBatchGeneric(items, results)
	case BackendAVX2:
		if HasAVX2 {
			verifyXmssBatchAVX2(items, results)
			return
		}
		VerifyXmssBatchGeneric(items, results)
	default:
		VerifyXmssBatchGeneric(items, results)
	}
}

func verifyXmssSingleAVX2(win XmssWindowContext, treeRoot [16]byte, payloadHash [32]byte, sigBytes []byte) bool {
	if len(sigBytes) < XmssHeaderLen || sigBytes[0] != XmssSchemeID {
		return false
	}
	height := sigBytes[1]
	if height == 0 || height > XmssMaxHeight || len(sigBytes) != XmssSigLen(height) {
		return false
	}
	leafIdx := binary.BigEndian.Uint32(sigBytes[2:6])
	if leafIdx >= (1 << height) {
		return false
	}

	var salt [16]byte
	copy(salt[:], sigBytes[6:22])
	digest16 := computeXmssChallenge128(win, leafIdx, treeRoot, salt, payloadHash)
	digits := UnrankV1(digest16)
	ctxID := computeXmssContextID(win, leafIdx)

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
			off := 22 + i*16
			copy(rootBuf[CtxIDLen+i*16:CtxIDLen+(i+1)*16], sigBytes[off:off+16])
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
	var cid [8]uint8
	nextIdx := 0
	for lane := 0; lane < 8 && nextIdx < nActive; lane++ {
		job := active[nextIdx]
		nextIdx++
		ci := int(job.chainIdx)
		cid[lane] = job.chainIdx
		rem[lane] = job.steps
		w[8][lane] = (uint32(ci) << 16) | uint32(Cap-int(job.steps))
		off := 22 + ci*16
		w[9][lane] = binary.BigEndian.Uint32(sigBytes[off : off+4])
		w[10][lane] = binary.BigEndian.Uint32(sigBytes[off+4 : off+8])
		w[11][lane] = binary.BigEndian.Uint32(sigBytes[off+8 : off+12])
		w[12][lane] = binary.BigEndian.Uint32(sigBytes[off+12 : off+16])
	}

	for {
		minRem := uint8(255)
		for lane := 0; lane < 8; lane++ {
			if rem[lane] > 0 && rem[lane] < minRem {
				minRem = rem[lane]
			}
		}
		if minRem == 255 {
			break
		}
		sha256Chain52x8AVX2(&w, uint64(minRem))
		for lane := 0; lane < 8; lane++ {
			if rem[lane] == 0 {
				continue
			}
			rem[lane] -= minRem
			if rem[lane] == 0 {
				dst := CtxIDLen + int(cid[lane])*16
				binary.BigEndian.PutUint32(rootBuf[dst:dst+4], w[9][lane])
				binary.BigEndian.PutUint32(rootBuf[dst+4:dst+8], w[10][lane])
				binary.BigEndian.PutUint32(rootBuf[dst+8:dst+12], w[11][lane])
				binary.BigEndian.PutUint32(rootBuf[dst+12:dst+16], w[12][lane])
				if nextIdx < nActive {
					job := active[nextIdx]
					nextIdx++
					ci := int(job.chainIdx)
					cid[lane] = job.chainIdx
					rem[lane] = job.steps
					w[8][lane] = (uint32(ci) << 16) | uint32(Cap-int(job.steps))
					off := 22 + ci*16
					w[9][lane] = binary.BigEndian.Uint32(sigBytes[off : off+4])
					w[10][lane] = binary.BigEndian.Uint32(sigBytes[off+4 : off+8])
					w[11][lane] = binary.BigEndian.Uint32(sigBytes[off+8 : off+12])
					w[12][lane] = binary.BigEndian.Uint32(sigBytes[off+12 : off+16])
				}
			}
		}
	}

	leafFull := sha256.Sum256(rootBuf[:])
	var leafPK [16]byte
	copy(leafPK[:], leafFull[0:16])
	candRoot := foldXmssMerklePath(win, height, leafIdx, leafPK, sigBytes)
	return subtle.ConstantTimeCompare(candRoot[:], treeRoot[:]) == 1
}

func verifyXmssSingleAVX512(win XmssWindowContext, treeRoot [16]byte, payloadHash [32]byte, sigBytes []byte) bool {
	if len(sigBytes) < XmssHeaderLen || sigBytes[0] != XmssSchemeID {
		return false
	}
	height := sigBytes[1]
	if height == 0 || height > XmssMaxHeight || len(sigBytes) != XmssSigLen(height) {
		return false
	}
	leafIdx := binary.BigEndian.Uint32(sigBytes[2:6])
	if leafIdx >= (1 << height) {
		return false
	}

	var salt [16]byte
	copy(salt[:], sigBytes[6:22])
	digest16 := computeXmssChallenge128(win, leafIdx, treeRoot, salt, payloadHash)
	digits := UnrankV1(digest16)
	ctxID := computeXmssContextID(win, leafIdx)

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
			off := 22 + i*16
			copy(rootBuf[CtxIDLen+i*16:CtxIDLen+(i+1)*16], sigBytes[off:off+16])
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
	var cid [16]uint8
	nextIdx := 0
	for lane := 0; lane < 16 && nextIdx < nActive; lane++ {
		job := active[nextIdx]
		nextIdx++
		ci := int(job.chainIdx)
		cid[lane] = job.chainIdx
		rem[lane] = job.steps
		w[8][lane] = (uint32(ci) << 16) | uint32(Cap-int(job.steps))
		off := 22 + ci*16
		w[9][lane] = binary.BigEndian.Uint32(sigBytes[off : off+4])
		w[10][lane] = binary.BigEndian.Uint32(sigBytes[off+4 : off+8])
		w[11][lane] = binary.BigEndian.Uint32(sigBytes[off+8 : off+12])
		w[12][lane] = binary.BigEndian.Uint32(sigBytes[off+12 : off+16])
	}

	for {
		minRem := uint8(255)
		for lane := 0; lane < 16; lane++ {
			if rem[lane] > 0 && rem[lane] < minRem {
				minRem = rem[lane]
			}
		}
		if minRem == 255 {
			break
		}
		sha256Chain52x16AVX512(&w, uint64(minRem))
		for lane := 0; lane < 16; lane++ {
			if rem[lane] == 0 {
				continue
			}
			rem[lane] -= minRem
			if rem[lane] == 0 {
				dst := CtxIDLen + int(cid[lane])*16
				binary.BigEndian.PutUint32(rootBuf[dst:dst+4], w[9][lane])
				binary.BigEndian.PutUint32(rootBuf[dst+4:dst+8], w[10][lane])
				binary.BigEndian.PutUint32(rootBuf[dst+8:dst+12], w[11][lane])
				binary.BigEndian.PutUint32(rootBuf[dst+12:dst+16], w[12][lane])
				if nextIdx < nActive {
					job := active[nextIdx]
					nextIdx++
					ci := int(job.chainIdx)
					cid[lane] = job.chainIdx
					rem[lane] = job.steps
					w[8][lane] = (uint32(ci) << 16) | uint32(Cap-int(job.steps))
					off := 22 + ci*16
					w[9][lane] = binary.BigEndian.Uint32(sigBytes[off : off+4])
					w[10][lane] = binary.BigEndian.Uint32(sigBytes[off+4 : off+8])
					w[11][lane] = binary.BigEndian.Uint32(sigBytes[off+8 : off+12])
					w[12][lane] = binary.BigEndian.Uint32(sigBytes[off+12 : off+16])
				}
			}
		}
	}

	leafFull := sha256.Sum256(rootBuf[:])
	var leafPK [16]byte
	copy(leafPK[:], leafFull[0:16])
	candRoot := foldXmssMerklePath(win, height, leafIdx, leafPK, sigBytes)
	return subtle.ConstantTimeCompare(candRoot[:], treeRoot[:]) == 1
}

func verifyXmssBatchAVX2(items []XmssVerifyItem, results []bool) {
	n := len(items)
	sc := getBatchScratch(n)
	defer batchScratchPool.Put(sc)

	ctxWords := sc.ctxWords
	rootBufs := sc.rootBufs
	hdrOK := sc.hdrOK

	for idx := 0; idx < n; idx++ {
		it := &items[idx]
		sb := it.SigBytes
		if len(sb) < XmssHeaderLen || sb[0] != XmssSchemeID {
			hdrOK[idx] = false
			results[idx] = false
			continue
		}
		height := sb[1]
		if height == 0 || height > XmssMaxHeight || len(sb) != XmssSigLen(height) {
			hdrOK[idx] = false
			results[idx] = false
			continue
		}
		leafIdx := binary.BigEndian.Uint32(sb[2:6])
		if leafIdx >= (1 << height) {
			hdrOK[idx] = false
			results[idx] = false
			continue
		}
		hdrOK[idx] = true

		var salt [16]byte
		copy(salt[:], sb[6:22])
		digest16 := computeXmssChallenge128(it.Window, leafIdx, it.TreeRoot, salt, it.PayloadHash)
		digits := UnrankV1(digest16)
		ctxID := computeXmssContextID(it.Window, leafIdx)
		copy(rootBufs[idx][0:CtxIDLen], ctxID[:])
		for k := 0; k < 8; k++ {
			ctxWords[idx][k] = binary.BigEndian.Uint32(ctxID[k*4 : k*4+4])
		}

		for c := 0; c < L; c++ {
			d := digits[c]
			if d == 0 {
				off := 22 + c*16
				copy(rootBufs[idx][CtxIDLen+c*16:CtxIDLen+(c+1)*16], sb[off:off+16])
			} else {
				sc.buckets[d] = append(sc.buckets[d], chainJob{
					itemIdx:  int32(idx),
					chainIdx: uint8(c),
					steps:    d,
				})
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
				off := 22 + ci*16
				sb := items[ii].SigBytes
				w[9][lane] = binary.BigEndian.Uint32(sb[off : off+4])
				w[10][lane] = binary.BigEndian.Uint32(sb[off+4 : off+8])
				w[11][lane] = binary.BigEndian.Uint32(sb[off+8 : off+12])
				w[12][lane] = binary.BigEndian.Uint32(sb[off+12 : off+16])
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
			off := 22 + ci*16
			sb := items[ii].SigBytes
			w[9][lane] = binary.BigEndian.Uint32(sb[off : off+4])
			w[10][lane] = binary.BigEndian.Uint32(sb[off+4 : off+8])
			w[11][lane] = binary.BigEndian.Uint32(sb[off+8 : off+12])
			w[12][lane] = binary.BigEndian.Uint32(sb[off+12 : off+16])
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
				sb := it.SigBytes
				var leafPK [16]byte
				binary.BigEndian.PutUint32(leafPK[0:4], h[0][l])
				binary.BigEndian.PutUint32(leafPK[4:8], h[1][l])
				binary.BigEndian.PutUint32(leafPK[8:12], h[2][l])
				binary.BigEndian.PutUint32(leafPK[12:16], h[3][l])
				leafIdx := binary.BigEndian.Uint32(sb[2:6])
				candRoot := foldXmssMerklePath(it.Window, sb[1], leafIdx, leafPK, sb)
				results[idx] = subtle.ConstantTimeCompare(candRoot[:], it.TreeRoot[:]) == 1
			}
		}
	}
	for idx := full8; idx < n; idx++ {
		if !hdrOK[idx] {
			continue
		}
		it := &items[idx]
		sb := it.SigBytes
		leafFull := sha256.Sum256(rootBufs[idx][:])
		var leafPK [16]byte
		copy(leafPK[:], leafFull[0:16])
		leafIdx := binary.BigEndian.Uint32(sb[2:6])
		candRoot := foldXmssMerklePath(it.Window, sb[1], leafIdx, leafPK, sb)
		results[idx] = subtle.ConstantTimeCompare(candRoot[:], it.TreeRoot[:]) == 1
	}
}

func verifyXmssBatchAVX512(items []XmssVerifyItem, results []bool) {
	n := len(items)
	sc := getBatchScratch(n)
	defer batchScratchPool.Put(sc)

	ctxWords := sc.ctxWords
	rootBufs := sc.rootBufs
	hdrOK := sc.hdrOK

	for idx := 0; idx < n; idx++ {
		it := &items[idx]
		sb := it.SigBytes
		if len(sb) < XmssHeaderLen || sb[0] != XmssSchemeID {
			hdrOK[idx] = false
			results[idx] = false
			continue
		}
		height := sb[1]
		if height == 0 || height > XmssMaxHeight || len(sb) != XmssSigLen(height) {
			hdrOK[idx] = false
			results[idx] = false
			continue
		}
		leafIdx := binary.BigEndian.Uint32(sb[2:6])
		if leafIdx >= (1 << height) {
			hdrOK[idx] = false
			results[idx] = false
			continue
		}
		hdrOK[idx] = true

		var salt [16]byte
		copy(salt[:], sb[6:22])
		digest16 := computeXmssChallenge128(it.Window, leafIdx, it.TreeRoot, salt, it.PayloadHash)
		digits := UnrankV1(digest16)
		ctxID := computeXmssContextID(it.Window, leafIdx)
		copy(rootBufs[idx][0:CtxIDLen], ctxID[:])
		for k := 0; k < 8; k++ {
			ctxWords[idx][k] = binary.BigEndian.Uint32(ctxID[k*4 : k*4+4])
		}

		for c := 0; c < L; c++ {
			d := digits[c]
			if d == 0 {
				off := 22 + c*16
				copy(rootBufs[idx][CtxIDLen+c*16:CtxIDLen+(c+1)*16], sb[off:off+16])
			} else {
				sc.buckets[d] = append(sc.buckets[d], chainJob{
					itemIdx:  int32(idx),
					chainIdx: uint8(c),
					steps:    d,
				})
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
				off := 22 + ci*16
				sb := items[ii].SigBytes
				w[9][lane] = binary.BigEndian.Uint32(sb[off : off+4])
				w[10][lane] = binary.BigEndian.Uint32(sb[off+4 : off+8])
				w[11][lane] = binary.BigEndian.Uint32(sb[off+8 : off+12])
				w[12][lane] = binary.BigEndian.Uint32(sb[off+12 : off+16])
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
			off := 22 + ci*16
			sb := items[ii].SigBytes
			w[9][lane] = binary.BigEndian.Uint32(sb[off : off+4])
			w[10][lane] = binary.BigEndian.Uint32(sb[off+4 : off+8])
			w[11][lane] = binary.BigEndian.Uint32(sb[off+8 : off+12])
			w[12][lane] = binary.BigEndian.Uint32(sb[off+12 : off+16])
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
				sb := it.SigBytes
				var leafPK [16]byte
				binary.BigEndian.PutUint32(leafPK[0:4], h[0][l])
				binary.BigEndian.PutUint32(leafPK[4:8], h[1][l])
				binary.BigEndian.PutUint32(leafPK[8:12], h[2][l])
				binary.BigEndian.PutUint32(leafPK[12:16], h[3][l])
				leafIdx := binary.BigEndian.Uint32(sb[2:6])
				candRoot := foldXmssMerklePath(it.Window, sb[1], leafIdx, leafPK, sb)
				results[idx] = subtle.ConstantTimeCompare(candRoot[:], it.TreeRoot[:]) == 1
			}
		}
	}
	for idx := full16; idx < n; idx++ {
		if !hdrOK[idx] {
			continue
		}
		it := &items[idx]
		sb := it.SigBytes
		leafFull := sha256.Sum256(rootBufs[idx][:])
		var leafPK [16]byte
		copy(leafPK[:], leafFull[0:16])
		leafIdx := binary.BigEndian.Uint32(sb[2:6])
		candRoot := foldXmssMerklePath(it.Window, sb[1], leafIdx, leafPK, sb)
		results[idx] = subtle.ConstantTimeCompare(candRoot[:], it.TreeRoot[:]) == 1
	}
}
