package sirwots

import (
	"crypto/hmac"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/binary"
	"errors"
)

const (
	// XmssSchemeID identifies tree-indexed XMSS-SirWOTS signatures ('X').
	XmssSchemeID byte = 0x58
	// XmssMaxHeight is the maximum supported Merkle tree height (2^16 = 65,536 leaves).
	XmssMaxHeight = 16
	// XmssHeaderLen is 1 B scheme + 1 B height + 4 B leaf_idx + 16 B salt + 464 B openings = 486 B.
	XmssHeaderLen = 1 + 1 + 4 + 16 + L*16
)

var (
	DomainXmssChain = [4]byte{'M', 'X', 'H', '1'}
	DomainXmssChal  = [4]byte{'M', 'X', 'M', '2'}

	ErrInvalidXmssHeight = errors.New("sirwots: XMSS height must be in [1..16]")
	ErrInvalidXmssLeaf   = errors.New("sirwots: XMSS leaf index out of range")
)

// XmssWindowContext identifies a validator's out-of-order signing window (e.g. a 4-slot
// leader window of 64–256 FEC sets, or an epoch of gossip/consensus messages).
type XmssWindowContext struct {
	NetworkID   uint32
	ValidatorID [32]byte
	WindowID    uint32
	Epoch       uint32
}

// XmssVerifyItem bundles one out-of-order shred/gossip signature for batch verification.
type XmssVerifyItem struct {
	Window      XmssWindowContext
	TreeRoot    [16]byte
	PayloadHash [32]byte
	SigBytes    []byte
}

// XmssSigLen returns the exact wire signature size in bytes for tree height h:
//   h=6 (64 FEC sets)   -> 582 B
//   h=8 (256 FEC sets)  -> 614 B  (< Falcon-512's 666 B!)
//   h=16 (65,536 msgs)  -> 742 B
func XmssSigLen(height uint8) int {
	return XmssHeaderLen + int(height)*16
}

func buildXmssContext64(domain [4]byte, w XmssWindowContext, leafIdx uint32) [64]byte {
	return BuildContext64(domain, Context{
		NetworkID:     w.NetworkID,
		WalletPDA:     w.ValidatorID,
		LaneID:        w.WindowID,
		RecoveryEpoch: w.Epoch,
		Gen:           uint64(leafIdx),
	})
}

func computeXmssContextID(w XmssWindowContext, leafIdx uint32) [CtxIDLen]byte {
	c64 := buildXmssContext64(DomainXmssChain, w, leafIdx)
	return sha256.Sum256(c64[:])
}

func computeXmssChallenge128(
	w XmssWindowContext,
	leafIdx uint32,
	treeRoot [16]byte,
	salt [16]byte,
	payloadHash [32]byte,
) [16]byte {
	var buf [64 + 16 + 16 + 32]byte
	c64 := buildXmssContext64(DomainXmssChal, w, leafIdx)
	copy(buf[0:64], c64[:])
	copy(buf[64:80], treeRoot[:])
	copy(buf[80:96], salt[:])
	copy(buf[96:128], payloadHash[:])
	h := sha256.Sum256(buf[:])
	var d [16]byte
	copy(d[:], h[0:16])
	return d
}

func hashXmssMerkleNode(w XmssWindowContext, lvl uint16, pos uint32, left, right [16]byte) [16]byte {
	var buf [4 + 4 + 32 + 4 + 4 + 2 + 4 + 16 + 16]byte
	copy(buf[0:4], "MXM1")
	binary.BigEndian.PutUint32(buf[4:8], w.NetworkID)
	copy(buf[8:40], w.ValidatorID[:])
	binary.BigEndian.PutUint32(buf[40:44], w.WindowID)
	binary.BigEndian.PutUint32(buf[44:48], w.Epoch)
	binary.BigEndian.PutUint16(buf[48:50], lvl)
	binary.BigEndian.PutUint32(buf[50:54], pos)
	copy(buf[54:70], left[:])
	copy(buf[70:86], right[:])
	h := sha256.Sum256(buf[:])
	var out [16]byte
	copy(out[:], h[0:16])
	return out
}

func foldXmssMerklePath(
	w XmssWindowContext,
	height uint8,
	leafIdx uint32,
	leafPK [16]byte,
	sigBytes []byte,
) [16]byte {
	cur := leafPK
	idx := leafIdx
	for lvl := uint8(0); lvl < height; lvl++ {
		off := XmssHeaderLen + int(lvl)*16
		var sib [16]byte
		copy(sib[:], sigBytes[off:off+16])
		pos := idx >> 1
		if (idx & 1) == 0 {
			cur = hashXmssMerkleNode(w, uint16(lvl), pos, cur, sib)
		} else {
			cur = hashXmssMerkleNode(w, uint16(lvl), pos, sib, cur)
		}
		idx >>= 1
	}
	return cur
}

// XmssWindowSigner holds a pre-built height-h Merkle tree for out-of-order signing
// (e.g. a 4-slot leader window of 64–256 FEC sets).
type XmssWindowSigner struct {
	MasterSeed [32]byte
	Window     XmssWindowContext
	Height     uint8
	TreeRoot   [16]byte
	// levels[0] has 2^h leaf commitments; levels[h] has 1 element (TreeRoot).
	levels [][][16]byte
}

// NewXmssWindow derives all 2^height WOTS-CS leaves and builds the Merkle tree.
func NewXmssWindow(masterSeed [32]byte, w XmssWindowContext, height uint8) (*XmssWindowSigner, error) {
	if height == 0 || height > XmssMaxHeight {
		return nil, ErrInvalidXmssHeight
	}
	numLeaves := 1 << height
	levels := make([][][16]byte, height+1)
	levels[0] = make([][16]byte, numLeaves)

	for i := 0; i < numLeaves; i++ {
		_, pk := deriveXmssLeafKeypair(masterSeed, w, uint32(i))
		levels[0][i] = pk
	}
	for lvl := uint8(0); lvl < height; lvl++ {
		prev := levels[lvl]
		next := make([][16]byte, len(prev)/2)
		for p := 0; p < len(next); p++ {
			next[p] = hashXmssMerkleNode(w, uint16(lvl), uint32(p), prev[2*p], prev[2*p+1])
		}
		levels[lvl+1] = next
	}
	return &XmssWindowSigner{
		MasterSeed: masterSeed,
		Window:     w,
		Height:     height,
		TreeRoot:   levels[height][0],
		levels:     levels,
	}, nil
}

func deriveXmssLeafKeypair(masterSeed [32]byte, w XmssWindowContext, leafIdx uint32) ([L][16]byte, [16]byte) {
	ctx64 := buildXmssContext64(DomainXmssChain, w, leafIdx)
	ctxID := sha256.Sum256(ctx64[:])

	var sk [L][16]byte
	var rootBuf [RootBufLen]byte
	copy(rootBuf[0:CtxIDLen], ctxID[:])

	var stepBuf [StepBufLen]byte
	copy(stepBuf[0:CtxIDLen], ctxID[:])

	var skIn [32 + 64 + 4]byte
	copy(skIn[0:32], masterSeed[:])
	copy(skIn[32:96], ctx64[:])
	skIn[96] = 'X'
	skIn[97] = 'K'

	for i := 0; i < L; i++ {
		skIn[98] = byte(i >> 8)
		skIn[99] = byte(i & 0xff)
		sFull := sha256.Sum256(skIn[:])
		copy(sk[i][:], sFull[0:16])

		binary.BigEndian.PutUint16(stepBuf[CtxIDLen:CtxIDLen+2], uint16(i))
		copy(stepBuf[CtxIDLen+4:StepBufLen], sk[i][:])
		for step := 0; step < Cap; step++ {
			binary.BigEndian.PutUint16(stepBuf[CtxIDLen+2:CtxIDLen+4], uint16(step))
			h := sha256.Sum256(stepBuf[:])
			copy(stepBuf[CtxIDLen+4:StepBufLen], h[0:16])
		}
		off := CtxIDLen + i*16
		copy(rootBuf[off:off+16], stepBuf[CtxIDLen+4:StepBufLen])
	}

	rootFull := sha256.Sum256(rootBuf[:])
	var pk [16]byte
	copy(pk[:], rootFull[0:16])
	return sk, pk
}

// SignOutOfOrder signs payloadHash at any leafIdx in [0, 2^Height) in any order.
// Callers must enforce one-time discipline per leafIdx (e.g. leafIdx = fec_set_index).
func (s *XmssWindowSigner) SignOutOfOrder(
	leafIdx uint32,
	optRand [16]byte,
	payloadHash [32]byte,
) ([]byte, error) {
	if leafIdx >= (1 << s.Height) {
		return nil, ErrInvalidXmssLeaf
	}
	sk, _ := deriveXmssLeafKeypair(s.MasterSeed, s.Window, leafIdx)

	// RFC 2104 HMAC-SHA-256 hedged randomizer
	ctx64 := buildXmssContext64(DomainXmssChain, s.Window, leafIdx)
	mac := hmac.New(sha256.New, s.MasterSeed[:])
	mac.Write([]byte("MXS1"))
	mac.Write(optRand[:])
	mac.Write(ctx64[:])
	mac.Write(s.TreeRoot[:])
	mac.Write(payloadHash[:])
	sum := mac.Sum(nil)
	var salt [16]byte
	copy(salt[:], sum[0:16])

	digest16 := computeXmssChallenge128(s.Window, leafIdx, s.TreeRoot, salt, payloadHash)
	digits := UnrankV1(digest16)
	ctxID := computeXmssContextID(s.Window, leafIdx)

	out := make([]byte, XmssSigLen(s.Height))
	out[0] = XmssSchemeID
	out[1] = s.Height
	binary.BigEndian.PutUint32(out[2:6], leafIdx)
	copy(out[6:22], salt[:])

	var stepBuf [StepBufLen]byte
	copy(stepBuf[0:CtxIDLen], ctxID[:])
	for i := 0; i < L; i++ {
		revealSteps := Cap - int(digits[i])
		binary.BigEndian.PutUint16(stepBuf[CtxIDLen:CtxIDLen+2], uint16(i))
		copy(stepBuf[CtxIDLen+4:StepBufLen], sk[i][:])
		for step := 0; step < revealSteps; step++ {
			binary.BigEndian.PutUint16(stepBuf[CtxIDLen+2:CtxIDLen+4], uint16(step))
			h := sha256.Sum256(stepBuf[:])
			copy(stepBuf[CtxIDLen+4:StepBufLen], h[0:16])
		}
		copy(out[22+i*16:22+(i+1)*16], stepBuf[CtxIDLen+4:StepBufLen])
	}

	idx := leafIdx
	for lvl := uint8(0); lvl < s.Height; lvl++ {
		sib := s.levels[lvl][idx^1]
		copy(out[XmssHeaderLen+int(lvl)*16:XmssHeaderLen+int(lvl+1)*16], sib[:])
		idx >>= 1
	}
	return out, nil
}

// VerifyXmssGeneric is the portable pure-Go reference verifier for out-of-order XMSS-SirWOTS.
func VerifyXmssGeneric(w XmssWindowContext, treeRoot [16]byte, payloadHash [32]byte, sigBytes []byte) bool {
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
	digest16 := computeXmssChallenge128(w, leafIdx, treeRoot, salt, payloadHash)
	digits := UnrankV1(digest16)
	ctxID := computeXmssContextID(w, leafIdx)

	var rootBuf [RootBufLen]byte
	copy(rootBuf[0:CtxIDLen], ctxID[:])
	var stepBuf [StepBufLen]byte
	copy(stepBuf[0:CtxIDLen], ctxID[:])

	for i := 0; i < L; i++ {
		d := int(digits[i])
		startStep := Cap - d
		off := 22 + i*16
		copy(stepBuf[CtxIDLen+4:StepBufLen], sigBytes[off:off+16])
		binary.BigEndian.PutUint16(stepBuf[CtxIDLen:CtxIDLen+2], uint16(i))
		for s := startStep; s < Cap; s++ {
			binary.BigEndian.PutUint16(stepBuf[CtxIDLen+2:CtxIDLen+4], uint16(s))
			h := sha256.Sum256(stepBuf[:])
			copy(stepBuf[CtxIDLen+4:StepBufLen], h[0:16])
		}
		copy(rootBuf[CtxIDLen+i*16:CtxIDLen+(i+1)*16], stepBuf[CtxIDLen+4:StepBufLen])
	}

	leafFull := sha256.Sum256(rootBuf[:])
	var leafPK [16]byte
	copy(leafPK[:], leafFull[0:16])

	candRoot := foldXmssMerklePath(w, height, leafIdx, leafPK, sigBytes)
	return subtle.ConstantTimeCompare(candRoot[:], treeRoot[:]) == 1
}

// VerifyXmssBatchGeneric verifies a batch of out-of-order XMSS-SirWOTS signatures with Generic.
func VerifyXmssBatchGeneric(items []XmssVerifyItem, results []bool) {
	for i := range items {
		results[i] = VerifyXmssGeneric(items[i].Window, items[i].TreeRoot, items[i].PayloadHash, items[i].SigBytes)
	}
}
