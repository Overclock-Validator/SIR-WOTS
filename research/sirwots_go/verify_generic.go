package sirwots

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/binary"
)

// VerifyGeneric is the portable pure-Go reference verifier using crypto/sha256.
// Used as the fallback on non-SIMD CPUs and as the differential-testing oracle
// for the AVX2 and AVX-512 Plan9 assembly backends.
func VerifyGeneric(ctx Context, pkRoot [16]byte, action Action, authBytes []byte) bool {
	if len(authBytes) != AuthLen || authBytes[0] != SchemeID || uint32(authBytes[1]) != ctx.LaneID {
		return false
	}

	var nextPK, salt [16]byte
	copy(nextPK[:], authBytes[2:18])
	copy(salt[:], authBytes[18:34])

	digest16 := ComputeChallenge128(ctx, pkRoot, nextPK, salt, action)
	digits := UnrankV1(digest16)
	ctxID := ComputeContextID(ctx)

	var rootBuf [RootBufLen]byte
	copy(rootBuf[0:CtxIDLen], ctxID[:])

	var stepBuf [StepBufLen]byte
	copy(stepBuf[0:CtxIDLen], ctxID[:])

	for i := 0; i < L; i++ {
		d := int(digits[i])
		startStep := Cap - d
		off := 34 + i*16
		copy(stepBuf[CtxIDLen+4:StepBufLen], authBytes[off:off+16])
		binary.BigEndian.PutUint16(stepBuf[CtxIDLen:CtxIDLen+2], uint16(i))
		for s := startStep; s < Cap; s++ {
			binary.BigEndian.PutUint16(stepBuf[CtxIDLen+2:CtxIDLen+4], uint16(s))
			h := sha256.Sum256(stepBuf[:])
			copy(stepBuf[CtxIDLen+4:StepBufLen], h[0:16])
		}
		copy(rootBuf[CtxIDLen+i*16:CtxIDLen+(i+1)*16], stepBuf[CtxIDLen+4:StepBufLen])
	}

	rootFull := sha256.Sum256(rootBuf[:])
	return subtle.ConstantTimeCompare(rootFull[0:16], pkRoot[:]) == 1
}

// VerifyBatchGeneric verifies each item independently with VerifyGeneric and writes
// per-item validity into results (must have len(results) == len(items)).
func VerifyBatchGeneric(items []VerifyItem, results []bool) {
	for i := range items {
		results[i] = VerifyGeneric(items[i].Ctx, items[i].PKRoot, items[i].Action, items[i].AuthBytes[:])
	}
}
