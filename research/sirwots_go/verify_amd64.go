//go:build amd64

package sirwots

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/binary"
	"sync"
)

//go:noescape
func sha256Chain52x8AVX2(w *[16][8]uint32, steps uint64)

//go:noescape
func sha256Chain52x16AVX512(w *[16][16]uint32, steps uint64)

// Verify verifies a single 498-byte SirWOTS-128 v1 authorization using the fastest
// available backend on this CPU (AVX-512F -> AVX2 -> Generic).
func Verify(ctx Context, pkRoot [16]byte, action Action, authBytes []byte) bool {
	return VerifyWithBackend(DefaultBackend(), ctx, pkRoot, action, authBytes)
}

// VerifyWithBackend verifies a single authorization using the specified backend.
func VerifyWithBackend(b Backend, ctx Context, pkRoot [16]byte, action Action, authBytes []byte) bool {
	if b == BackendAuto {
		b = DefaultBackend()
	}
	switch b {
	case BackendAVX512:
		if HasAVX512F {
			return verifySingleAVX512(ctx, pkRoot, action, authBytes)
		}
		if HasAVX2 {
			return verifySingleAVX2(ctx, pkRoot, action, authBytes)
		}
		return VerifyGeneric(ctx, pkRoot, action, authBytes)
	case BackendAVX2:
		if HasAVX2 {
			return verifySingleAVX2(ctx, pkRoot, action, authBytes)
		}
		return VerifyGeneric(ctx, pkRoot, action, authBytes)
	default:
		return VerifyGeneric(ctx, pkRoot, action, authBytes)
	}
}

// VerifyBatch verifies a batch of distinct authorizations using the fastest available
// backend and writes per-item results into results (len(results) must equal len(items)).
func VerifyBatch(items []VerifyItem, results []bool) {
	VerifyBatchWithBackend(DefaultBackend(), items, results)
}

// VerifyBatchWithBackend verifies a batch of distinct authorizations using the specified backend.
func VerifyBatchWithBackend(b Backend, items []VerifyItem, results []bool) {
	if len(items) == 0 {
		return
	}
	if b == BackendAuto {
		b = DefaultBackend()
	}
	if len(items) == 1 {
		results[0] = VerifyWithBackend(b, items[0].Ctx, items[0].PKRoot, items[0].Action, items[0].AuthBytes[:])
		return
	}
	switch b {
	case BackendAVX512:
		if HasAVX512F {
			verifyBatchAVX512(items, results)
			return
		}
		if HasAVX2 {
			verifyBatchAVX2(items, results)
			return
		}
		VerifyBatchGeneric(items, results)
	case BackendAVX2:
		if HasAVX2 {
			verifyBatchAVX2(items, results)
			return
		}
		VerifyBatchGeneric(items, results)
	default:
		VerifyBatchGeneric(items, results)
	}
}

type chainJob struct {
	itemIdx  int32
	chainIdx uint8
	steps    uint8
}

// sortJobsDesc insertion-sorts a small slice of chainJobs by descending steps.
func sortJobsDesc(jobs []chainJob) {
	for i := 1; i < len(jobs); i++ {
		key := jobs[i]
		j := i - 1
		for j >= 0 && jobs[j].steps < key.steps {
			jobs[j+1] = jobs[j]
			j--
		}
		jobs[j+1] = key
	}
}

func verifySingleAVX2(ctx Context, pkRoot [16]byte, action Action, authBytes []byte) bool {
	if len(authBytes) != AuthLen || authBytes[0] != SchemeID || uint32(authBytes[1]) != ctx.LaneID {
		return false
	}

	var nextPK, salt [16]byte
	copy(nextPK[:], authBytes[2:18])
	copy(salt[:], authBytes[18:34])

	digest16 := ComputeChallenge128(ctx, pkRoot, nextPK, salt, action)
	digits := UnrankV1(digest16)
	ctxID := ComputeContextID(ctx)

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
			off := 34 + i*16
			copy(rootBuf[CtxIDLen+i*16:CtxIDLen+(i+1)*16], authBytes[off:off+16])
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
		off := 34 + ci*16
		w[9][lane] = binary.BigEndian.Uint32(authBytes[off : off+4])
		w[10][lane] = binary.BigEndian.Uint32(authBytes[off+4 : off+8])
		w[11][lane] = binary.BigEndian.Uint32(authBytes[off+8 : off+12])
		w[12][lane] = binary.BigEndian.Uint32(authBytes[off+12 : off+16])
	}

	// Dynamic LPT lane-refill: as soon as any lane finishes, immediately load the next queued chain.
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
					off := 34 + ci*16
					w[9][lane] = binary.BigEndian.Uint32(authBytes[off : off+4])
					w[10][lane] = binary.BigEndian.Uint32(authBytes[off+4 : off+8])
					w[11][lane] = binary.BigEndian.Uint32(authBytes[off+8 : off+12])
					w[12][lane] = binary.BigEndian.Uint32(authBytes[off+12 : off+16])
				}
			}
		}
	}

	rootFull := sha256.Sum256(rootBuf[:])
	return subtle.ConstantTimeCompare(rootFull[0:16], pkRoot[:]) == 1
}

func verifySingleAVX512(ctx Context, pkRoot [16]byte, action Action, authBytes []byte) bool {
	if len(authBytes) != AuthLen || authBytes[0] != SchemeID || uint32(authBytes[1]) != ctx.LaneID {
		return false
	}

	var nextPK, salt [16]byte
	copy(nextPK[:], authBytes[2:18])
	copy(salt[:], authBytes[18:34])

	digest16 := ComputeChallenge128(ctx, pkRoot, nextPK, salt, action)
	digits := UnrankV1(digest16)
	ctxID := ComputeContextID(ctx)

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
			off := 34 + i*16
			copy(rootBuf[CtxIDLen+i*16:CtxIDLen+(i+1)*16], authBytes[off:off+16])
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
		off := 34 + ci*16
		w[9][lane] = binary.BigEndian.Uint32(authBytes[off : off+4])
		w[10][lane] = binary.BigEndian.Uint32(authBytes[off+4 : off+8])
		w[11][lane] = binary.BigEndian.Uint32(authBytes[off+8 : off+12])
		w[12][lane] = binary.BigEndian.Uint32(authBytes[off+12 : off+16])
	}

	// Dynamic LPT lane-refill: immediately refills any freed SIMD lane with the next queued chain.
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
					off := 34 + ci*16
					w[9][lane] = binary.BigEndian.Uint32(authBytes[off : off+4])
					w[10][lane] = binary.BigEndian.Uint32(authBytes[off+4 : off+8])
					w[11][lane] = binary.BigEndian.Uint32(authBytes[off+8 : off+12])
					w[12][lane] = binary.BigEndian.Uint32(authBytes[off+12 : off+16])
				}
			}
		}
	}

	rootFull := sha256.Sum256(rootBuf[:])
	return subtle.ConstantTimeCompare(rootFull[0:16], pkRoot[:]) == 1
}

type batchScratch struct {
	ctxWords [][8]uint32
	rootBufs [][RootBufLen]byte
	hdrOK    []bool
	buckets  [Cap + 1][]chainJob
	tails    []chainJob
}

var batchScratchPool = sync.Pool{
	New: func() any { return &batchScratch{} },
}

func getBatchScratch(n int) *batchScratch {
	sc := batchScratchPool.Get().(*batchScratch)
	if cap(sc.ctxWords) < n {
		sc.ctxWords = make([][8]uint32, n)
		sc.rootBufs = make([][RootBufLen]byte, n)
		sc.hdrOK = make([]bool, n)
	} else {
		sc.ctxWords = sc.ctxWords[:n]
		sc.rootBufs = sc.rootBufs[:n]
		sc.hdrOK = sc.hdrOK[:n]
	}
	for d := 1; d <= Cap; d++ {
		sc.buckets[d] = sc.buckets[d][:0]
	}
	sc.tails = sc.tails[:0]
	return sc
}

func verifyBatchAVX2(items []VerifyItem, results []bool) {
	n := len(items)
	sc := getBatchScratch(n)
	defer batchScratchPool.Put(sc)

	ctxWords := sc.ctxWords
	rootBufs := sc.rootBufs
	hdrOK := sc.hdrOK

	// 1. Vectorized 8-way AVX2 ContextID + Challenge128 for full 8-item chunks
	fullItems := (n / 8) * 8
	var chal8 [8][16]byte
	for base := 0; base < fullItems; base += 8 {
		hashCtxAndChalx8AVX2(items[base:base+8], ctxWords[base:base+8], rootBufs[base:base+8], &chal8)
		for l := 0; l < 8; l++ {
			idx := base + l
			it := &items[idx]
			ab := it.AuthBytes[:]
			if ab[0] != SchemeID || uint32(ab[1]) != it.Ctx.LaneID {
				hdrOK[idx] = false
				results[idx] = false
				continue
			}
			hdrOK[idx] = true
			digits := UnrankV1(chal8[l])
			for c := 0; c < L; c++ {
				d := digits[c]
				if d == 0 {
					off := 34 + c*16
					copy(rootBufs[idx][CtxIDLen+c*16:CtxIDLen+(c+1)*16], ab[off:off+16])
				} else {
					sc.buckets[d] = append(sc.buckets[d], chainJob{
						itemIdx:  int32(idx),
						chainIdx: uint8(c),
						steps:    d,
					})
				}
			}
		}
	}
	for idx := fullItems; idx < n; idx++ {
		it := &items[idx]
		ab := it.AuthBytes[:]
		if ab[0] != SchemeID || uint32(ab[1]) != it.Ctx.LaneID {
			hdrOK[idx] = false
			results[idx] = false
			continue
		}
		hdrOK[idx] = true

		var nextPK, salt [16]byte
		copy(nextPK[:], ab[2:18])
		copy(salt[:], ab[18:34])

		digest16 := ComputeChallenge128(it.Ctx, it.PKRoot, nextPK, salt, it.Action)
		digits := UnrankV1(digest16)
		ctxID := ComputeContextID(it.Ctx)
		copy(rootBufs[idx][0:CtxIDLen], ctxID[:])
		for k := 0; k < 8; k++ {
			ctxWords[idx][k] = binary.BigEndian.Uint32(ctxID[k*4 : k*4+4])
		}

		for c := 0; c < L; c++ {
			d := digits[c]
			if d == 0 {
				off := 34 + c*16
				copy(rootBufs[idx][CtxIDLen+c*16:CtxIDLen+(c+1)*16], ab[off:off+16])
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
				off := 34 + ci*16
				ab := items[ii].AuthBytes[:]
				w[9][lane] = binary.BigEndian.Uint32(ab[off : off+4])
				w[10][lane] = binary.BigEndian.Uint32(ab[off+4 : off+8])
				w[11][lane] = binary.BigEndian.Uint32(ab[off+8 : off+12])
				w[12][lane] = binary.BigEndian.Uint32(ab[off+12 : off+16])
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
			off := 34 + ci*16
			ab := items[ii].AuthBytes[:]
			w[9][lane] = binary.BigEndian.Uint32(ab[off : off+4])
			w[10][lane] = binary.BigEndian.Uint32(ab[off+4 : off+8])
			w[11][lane] = binary.BigEndian.Uint32(ab[off+8 : off+12])
			w[12][lane] = binary.BigEndian.Uint32(ab[off+12 : off+16])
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

	// 3. Vectorized 8-way AVX2 RootCommit496B for full 8-item chunks
	for base := 0; base < fullItems; base += 8 {
		hashRoot496x8AVX2(items[base:base+8], rootBufs[base:base+8], hdrOK[base:base+8], results[base:base+8])
	}
	for idx := fullItems; idx < n; idx++ {
		if !hdrOK[idx] {
			continue
		}
		rootFull := sha256.Sum256(rootBufs[idx][:])
		results[idx] = subtle.ConstantTimeCompare(rootFull[0:16], items[idx].PKRoot[:]) == 1
	}
}

func verifyBatchAVX512(items []VerifyItem, results []bool) {
	n := len(items)
	sc := getBatchScratch(n)
	defer batchScratchPool.Put(sc)

	ctxWords := sc.ctxWords
	rootBufs := sc.rootBufs
	hdrOK := sc.hdrOK

	// 1. Vectorized 16-way AVX-512F ContextID + Challenge128 for full 16-item chunks
	fullItems := (n / 16) * 16
	var chal16 [16][16]byte
	for base := 0; base < fullItems; base += 16 {
		hashCtxAndChalx16AVX512(items[base:base+16], ctxWords[base:base+16], rootBufs[base:base+16], &chal16)
		for l := 0; l < 16; l++ {
			idx := base + l
			it := &items[idx]
			ab := it.AuthBytes[:]
			if ab[0] != SchemeID || uint32(ab[1]) != it.Ctx.LaneID {
				hdrOK[idx] = false
				results[idx] = false
				continue
			}
			hdrOK[idx] = true
			digits := UnrankV1(chal16[l])
			for c := 0; c < L; c++ {
				d := digits[c]
				if d == 0 {
					off := 34 + c*16
					copy(rootBufs[idx][CtxIDLen+c*16:CtxIDLen+(c+1)*16], ab[off:off+16])
				} else {
					sc.buckets[d] = append(sc.buckets[d], chainJob{
						itemIdx:  int32(idx),
						chainIdx: uint8(c),
						steps:    d,
					})
				}
			}
		}
	}
	for idx := fullItems; idx < n; idx++ {
		it := &items[idx]
		ab := it.AuthBytes[:]
		if ab[0] != SchemeID || uint32(ab[1]) != it.Ctx.LaneID {
			hdrOK[idx] = false
			results[idx] = false
			continue
		}
		hdrOK[idx] = true

		var nextPK, salt [16]byte
		copy(nextPK[:], ab[2:18])
		copy(salt[:], ab[18:34])

		digest16 := ComputeChallenge128(it.Ctx, it.PKRoot, nextPK, salt, it.Action)
		digits := UnrankV1(digest16)
		ctxID := ComputeContextID(it.Ctx)
		copy(rootBufs[idx][0:CtxIDLen], ctxID[:])
		for k := 0; k < 8; k++ {
			ctxWords[idx][k] = binary.BigEndian.Uint32(ctxID[k*4 : k*4+4])
		}

		for c := 0; c < L; c++ {
			d := digits[c]
			if d == 0 {
				off := 34 + c*16
				copy(rootBufs[idx][CtxIDLen+c*16:CtxIDLen+(c+1)*16], ab[off:off+16])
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
				off := 34 + ci*16
				ab := items[ii].AuthBytes[:]
				w[9][lane] = binary.BigEndian.Uint32(ab[off : off+4])
				w[10][lane] = binary.BigEndian.Uint32(ab[off+4 : off+8])
				w[11][lane] = binary.BigEndian.Uint32(ab[off+8 : off+12])
				w[12][lane] = binary.BigEndian.Uint32(ab[off+12 : off+16])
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
			off := 34 + ci*16
			ab := items[ii].AuthBytes[:]
			w[9][lane] = binary.BigEndian.Uint32(ab[off : off+4])
			w[10][lane] = binary.BigEndian.Uint32(ab[off+4 : off+8])
			w[11][lane] = binary.BigEndian.Uint32(ab[off+8 : off+12])
			w[12][lane] = binary.BigEndian.Uint32(ab[off+12 : off+16])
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

	// 3. Vectorized 16-way AVX-512F RootCommit496B for full 16-item chunks
	for base := 0; base < fullItems; base += 16 {
		hashRoot496x16AVX512(items[base:base+16], rootBufs[base:base+16], hdrOK[base:base+16], results[base:base+16])
	}
	for idx := fullItems; idx < n; idx++ {
		if !hdrOK[idx] {
			continue
		}
		rootFull := sha256.Sum256(rootBufs[idx][:])
		results[idx] = subtle.ConstantTimeCompare(rootFull[0:16], items[idx].PKRoot[:]) == 1
	}
}
