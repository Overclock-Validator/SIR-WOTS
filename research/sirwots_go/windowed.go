package sirwots

import (
	"crypto/hmac"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/binary"
	"errors"
)

const (
	DW2Magic         byte  = 0x57 // 'W'
	DualWindowHeight uint8 = 5    // 2^5 = 32 leaves (0..30 ordinary + 31 rotation-only)
	DualWindowLeaves       = 1 << DualWindowHeight
	OrdinaryLeaves   uint8 = 31 // leaves 0..30 for payments / replacements
	RotationOnlyLeaf uint8 = 31 // reserved escape-hatch leaf (moves no funds!)

	FlagRollover     uint8 = 0x01
	FlagRotationOnly uint8 = 0x02

	// Complete serialized wire authorization sizes (honest full wire size, not just inner sig!):
	// magic(1) + flags(1) + payment_slot(1) + leaf_idx(1) + target_window(8) + salt(16) + 29*16(464) + 5*16(80) = 572 B
	DW2WireNormalLen   = 1 + 1 + 1 + 1 + 8 + 16 + L*16 + int(DualWindowHeight)*16 // 572 B
	DW2WireRolloverLen = DW2WireNormalLen + 16                                    // 588 B
)

// ChainMode is bound to the on-chain wallet state (NOT caller-supplied in auth payloads).
type ChainMode uint8

const (
	ChainModeSolanaExpiry  ChainMode = 1
	ChainModeEthereumNonce ChainMode = 2
	ChainModeBitcoinUtxo   ChainMode = 3
)

var (
	DomainDW2Chain   = [4]byte{'M', 'W', 'C', '2'}
	DomainDW2Merkle  = [4]byte{'M', 'W', 'M', '2'}
	DomainDW2Chal    = [4]byte{'M', 'W', 'K', '2'}
	DomainDW2Payload = [4]byte{'M', 'W', 'P', '2'}

	ErrWindowWireFormat     = errors.New("sirwots: invalid DW2 wire format")
	ErrWindowLeafOutOfRange = errors.New("sirwots: DW2 leaf index out of range")
	ErrWindowSlotOutOfRange = errors.New("sirwots: DW2 payment_slot out of range")
	ErrWindowStale          = errors.New("sirwots: target window is already retired")
	ErrWindowTooFarAhead    = errors.New("sirwots: target window > window_id + 1")
	ErrWindowLeafSpent      = errors.New("sirwots: signing leaf already used in active window")
	ErrWindowIntentSpent    = errors.New("sirwots: payment_slot already executed in active window")
	ErrWindowMissingFuture  = errors.New("sirwots: rollover requires non-zero future_root")
	ErrWindowFutureMismatch = errors.New("sirwots: concurrent rollover future_root mismatch")
	ErrWindowBadRotOnly     = errors.New("sirwots: invalid rotation-only payload")
	ErrWindowExpired        = errors.New("sirwots: action expired")
	ErrWindowInvalidNonce   = errors.New("sirwots: ethereum exec_nonce mismatch")
	ErrWindowInvalidSig     = errors.New("sirwots: invalid DW2 signature")
	ErrSignerExhausted      = errors.New("sirwots: all 31 ordinary leaves in window exhausted")
	ErrSignerNotFound       = errors.New("sirwots: payment_slot not found in signer journal")
)

// DualWindowState holds the compact on-chain mutable state for Dual-Window v2 (DW2).
// IntentBitmap tracks consumed `payment_slot` IDs (0..30), NOT one-time signing leaves!
type DualWindowState struct {
	Mode            ChainMode
	NetworkID       uint32
	AccountID       [32]byte
	RecoveryEpoch   uint32
	CurRoot         [16]byte
	NextRoot        [16]byte
	IntentBitmap    uint32
	SpentLeafBitmap uint32
	WindowID        uint64
	ExecNonce       uint64
}

// DualWindowAuth is a complete DW2 authorization (572 B normal, 588 B rollover/rotation-only).
type DualWindowAuth struct {
	Flags        uint8
	PaymentSlot  uint8
	LeafIdx      uint8
	TargetWindow uint64
	Salt         [16]byte
	Openings     [L][16]byte
	MerklePath   [DualWindowHeight][16]byte
	FutureRoot   [16]byte
	ExecNonce    uint64
	ExpirySlot   uint64
	ActionHash   [32]byte
}

// DualWindowOutcome reports the result of a successful state transition.
type DualWindowOutcome struct {
	WindowID     uint64
	PaymentSlot  uint8
	LeafIdx      uint8
	RolledOver   bool
	RotationOnly bool
	NewExecNonce uint64
}

func (a *DualWindowAuth) HasFutureRoot() bool {
	return (a.Flags & (FlagRollover | FlagRotationOnly)) != 0
}

func (a *DualWindowAuth) IsRollover() bool {
	return (a.Flags & FlagRollover) != 0
}

func (a *DualWindowAuth) IsRotationOnly() bool {
	return (a.Flags & FlagRotationOnly) != 0
}

// MarshalWire serializes the complete DW2 wire authorization (572 B normal, 588 B rollover).
func (a *DualWindowAuth) MarshalWire() []byte {
	n := DW2WireNormalLen
	if a.HasFutureRoot() {
		n = DW2WireRolloverLen
	}
	out := make([]byte, n)
	out[0] = DW2Magic
	out[1] = a.Flags
	out[2] = a.PaymentSlot
	out[3] = a.LeafIdx
	binary.BigEndian.PutUint64(out[4:12], a.TargetWindow)
	copy(out[12:28], a.Salt[:])
	off := 28
	for i := 0; i < L; i++ {
		copy(out[off:off+16], a.Openings[i][:])
		off += 16
	}
	for lvl := 0; lvl < int(DualWindowHeight); lvl++ {
		copy(out[off:off+16], a.MerklePath[lvl][:])
		off += 16
	}
	if a.HasFutureRoot() {
		copy(out[off:off+16], a.FutureRoot[:])
	}
	return out
}

// UnmarshalDW2Wire deserializes a complete 572 B or 588 B DW2 wire authorization.
func UnmarshalDW2Wire(b []byte, execNonce, expirySlot uint64, actionHash [32]byte) (*DualWindowAuth, error) {
	if len(b) < DW2WireNormalLen || b[0] != DW2Magic {
		return nil, ErrWindowWireFormat
	}
	flags := b[1]
	if (flags & ^(FlagRollover | FlagRotationOnly)) != 0 {
		return nil, ErrWindowWireFormat
	}
	hasFR := (flags & (FlagRollover | FlagRotationOnly)) != 0
	wantLen := DW2WireNormalLen
	if hasFR {
		wantLen = DW2WireRolloverLen
	}
	if len(b) != wantLen {
		return nil, ErrWindowWireFormat
	}
	a := &DualWindowAuth{
		Flags:        flags,
		PaymentSlot:  b[2],
		LeafIdx:      b[3],
		TargetWindow: binary.BigEndian.Uint64(b[4:12]),
		ExecNonce:    execNonce,
		ExpirySlot:   expirySlot,
		ActionHash:   actionHash,
	}
	copy(a.Salt[:], b[12:28])
	off := 28
	for i := 0; i < L; i++ {
		copy(a.Openings[i][:], b[off:off+16])
		off += 16
	}
	for lvl := 0; lvl < int(DualWindowHeight); lvl++ {
		copy(a.MerklePath[lvl][:], b[off:off+16])
		off += 16
	}
	if hasFR {
		copy(a.FutureRoot[:], b[off:off+16])
	}
	return a, nil
}

// BuildDW2Context64 builds the exact 64-byte context with FULL 64-bit window_id (zero truncation).
func BuildDW2Context64(
	domain [4]byte,
	networkID uint32,
	accountID [32]byte,
	recoveryEpoch uint32,
	windowID uint64,
	leafIdx uint8,
) [64]byte {
	var ctx [64]byte
	copy(ctx[0:4], domain[:])
	binary.BigEndian.PutUint32(ctx[4:8], networkID)
	copy(ctx[8:40], accountID[:])
	binary.BigEndian.PutUint32(ctx[40:44], recoveryEpoch)
	binary.BigEndian.PutUint64(ctx[44:52], windowID)
	binary.BigEndian.PutUint32(ctx[52:56], uint32(leafIdx))
	return ctx
}

// ComputeDW2PayloadHash computes the exact 79-byte payload digest (bit-identical to Rust `compute_dw2_payload_hash`).
func ComputeDW2PayloadHash(
	mode ChainMode,
	flags uint8,
	paymentSlot uint8,
	targetWindow uint64,
	futureRoot [16]byte,
	execNonce uint64,
	expirySlot uint64,
	actionHash [32]byte,
) [32]byte {
	var buf [79]byte
	copy(buf[0:4], DomainDW2Payload[:])
	buf[4] = byte(mode)
	buf[5] = flags
	buf[6] = paymentSlot
	binary.BigEndian.PutUint64(buf[7:15], targetWindow)
	copy(buf[15:31], futureRoot[:])
	binary.BigEndian.PutUint64(buf[31:39], execNonce)
	binary.BigEndian.PutUint64(buf[39:47], expirySlot)
	copy(buf[47:79], actionHash[:])
	return sha256.Sum256(buf[:])
}

func hashDW2MerkleNode(
	networkID uint32,
	accountID [32]byte,
	recoveryEpoch uint32,
	windowID uint64,
	lvl uint16,
	pos uint32,
	left, right [16]byte,
) [16]byte {
	var buf [90]byte
	copy(buf[0:4], DomainDW2Merkle[:])
	binary.BigEndian.PutUint32(buf[4:8], networkID)
	copy(buf[8:40], accountID[:])
	binary.BigEndian.PutUint32(buf[40:44], recoveryEpoch)
	binary.BigEndian.PutUint64(buf[44:52], windowID)
	binary.BigEndian.PutUint16(buf[52:54], lvl)
	binary.BigEndian.PutUint32(buf[54:58], pos)
	copy(buf[58:74], left[:])
	copy(buf[74:90], right[:])
	full := sha256.Sum256(buf[:])
	var out [16]byte
	copy(out[:], full[0:16])
	return out
}

// VerifyDW2Sig verifies a complete DW2 authorization against `treeRoot` (bit-exact with Rust).
func VerifyDW2Sig(
	mode ChainMode,
	networkID uint32,
	accountID [32]byte,
	recoveryEpoch uint32,
	treeRoot [16]byte,
	auth *DualWindowAuth,
) bool {
	if auth.LeafIdx >= DualWindowLeaves {
		return false
	}
	payloadHash := ComputeDW2PayloadHash(
		mode,
		auth.Flags,
		auth.PaymentSlot,
		auth.TargetWindow,
		auth.FutureRoot,
		auth.ExecNonce,
		auth.ExpirySlot,
		auth.ActionHash,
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

	digits := UnrankV1(digest16)

	chainCtx := BuildDW2Context64(DomainDW2Chain, networkID, accountID, recoveryEpoch, auth.TargetWindow, auth.LeafIdx)
	ctxID := sha256.Sum256(chainCtx[:])

	var rootBuf [RootBufLen]byte
	copy(rootBuf[0:CtxIDLen], ctxID[:])
	var stepBuf [StepBufLen]byte
	copy(stepBuf[0:CtxIDLen], ctxID[:])

	for i := 0; i < L; i++ {
		d := int(digits[i])
		startStep := Cap - d
		binary.BigEndian.PutUint16(stepBuf[CtxIDLen:CtxIDLen+2], uint16(i))
		copy(stepBuf[CtxIDLen+4:StepBufLen], auth.Openings[i][:])
		for s := startStep; s < Cap; s++ {
			binary.BigEndian.PutUint16(stepBuf[CtxIDLen+2:CtxIDLen+4], uint16(s))
			h := sha256.Sum256(stepBuf[:])
			copy(stepBuf[CtxIDLen+4:StepBufLen], h[0:16])
		}
		off := CtxIDLen + i*16
		copy(rootBuf[off:off+16], stepBuf[CtxIDLen+4:StepBufLen])
	}

	leafFull := sha256.Sum256(rootBuf[:])
	var cur [16]byte
	copy(cur[:], leafFull[0:16])

	idx := uint32(auth.LeafIdx)
	for lvl := uint16(0); lvl < uint16(DualWindowHeight); lvl++ {
		sib := auth.MerklePath[lvl]
		pos := idx >> 1
		if (idx & 1) == 0 {
			cur = hashDW2MerkleNode(networkID, accountID, recoveryEpoch, auth.TargetWindow, lvl, pos, cur, sib)
		} else {
			cur = hashDW2MerkleNode(networkID, accountID, recoveryEpoch, auth.TargetWindow, lvl, pos, sib, cur)
		}
		idx >>= 1
	}
	return subtle.ConstantTimeCompare(cur[:], treeRoot[:]) == 1
}

// NewDualWindowState initializes a DW2 wallet account with mode bound to wallet state.
func NewDualWindowState(
	mode ChainMode,
	networkID uint32,
	accountID [32]byte,
	recoveryEpoch uint32,
	curRoot [16]byte,
	nextRoot [16]byte,
) DualWindowState {
	return DualWindowState{
		Mode:          mode,
		NetworkID:     networkID,
		AccountID:     accountID,
		RecoveryEpoch: recoveryEpoch,
		CurRoot:       curRoot,
		NextRoot:      nextRoot,
	}
}

// AuthorizeAndApply verifies and applies a DW2 authorization against wallet state.
func (s *DualWindowState) AuthorizeAndApply(auth *DualWindowAuth, currentSlot uint64) (DualWindowOutcome, error) {
	if auth.LeafIdx >= DualWindowLeaves {
		return DualWindowOutcome{}, ErrWindowLeafOutOfRange
	}
	var zeroRoot [16]byte
	var zeroAction [32]byte

	if auth.IsRotationOnly() {
		if auth.LeafIdx != RotationOnlyLeaf || auth.PaymentSlot != RotationOnlyLeaf ||
			auth.ActionHash != zeroAction || auth.IsRollover() {
			return DualWindowOutcome{}, ErrWindowBadRotOnly
		}
		if auth.FutureRoot == zeroRoot {
			return DualWindowOutcome{}, ErrWindowMissingFuture
		}
		if auth.TargetWindow < s.WindowID {
			return DualWindowOutcome{}, ErrWindowStale
		}
		if auth.TargetWindow != s.WindowID {
			return DualWindowOutcome{}, ErrWindowTooFarAhead
		}
		if s.Mode == ChainModeSolanaExpiry && currentSlot > auth.ExpirySlot {
			return DualWindowOutcome{}, ErrWindowExpired
		}
		if !VerifyDW2SigFast(BackendAuto, s.Mode, s.NetworkID, s.AccountID, s.RecoveryEpoch, s.CurRoot, auth) {
			return DualWindowOutcome{}, ErrWindowInvalidSig
		}
		s.CurRoot = s.NextRoot
		s.NextRoot = auth.FutureRoot
		s.WindowID++
		s.IntentBitmap = 0
		s.SpentLeafBitmap = 0
		return DualWindowOutcome{
			WindowID:     s.WindowID,
			PaymentSlot:  RotationOnlyLeaf,
			LeafIdx:      RotationOnlyLeaf,
			RolledOver:   true,
			RotationOnly: true,
			NewExecNonce: s.ExecNonce,
		}, nil
	}

	if auth.LeafIdx >= OrdinaryLeaves {
		return DualWindowOutcome{}, ErrWindowLeafOutOfRange
	}
	if auth.PaymentSlot >= OrdinaryLeaves {
		return DualWindowOutcome{}, ErrWindowSlotOutOfRange
	}

	switch s.Mode {
	case ChainModeSolanaExpiry:
		if currentSlot > auth.ExpirySlot {
			return DualWindowOutcome{}, ErrWindowExpired
		}
	case ChainModeEthereumNonce:
		if auth.ExecNonce != s.ExecNonce {
			return DualWindowOutcome{}, ErrWindowInvalidNonce
		}
	case ChainModeBitcoinUtxo:
		if auth.TargetWindow != s.WindowID {
			return DualWindowOutcome{}, ErrWindowStale
		}
	}

	var targetRoot [16]byte
	doRollover := false
	switch {
	case auth.TargetWindow == s.WindowID:
		if (s.IntentBitmap & (uint32(1) << auth.PaymentSlot)) != 0 {
			return DualWindowOutcome{}, ErrWindowIntentSpent
		}
		// A legacy state with settled intents and no recorded leaves must roll forward.
		if s.SpentLeafBitmap == 0 && s.IntentBitmap != 0 || s.SpentLeafBitmap&(uint32(1)<<auth.LeafIdx) != 0 {
			return DualWindowOutcome{}, ErrWindowLeafSpent
		}
		if auth.IsRollover() && auth.FutureRoot != s.NextRoot {
			return DualWindowOutcome{}, ErrWindowFutureMismatch
		}
		targetRoot = s.CurRoot
	case auth.TargetWindow == s.WindowID+1:
		if !auth.IsRollover() || auth.FutureRoot == zeroRoot {
			return DualWindowOutcome{}, ErrWindowMissingFuture
		}
		targetRoot = s.NextRoot
		doRollover = true
	case auth.TargetWindow < s.WindowID:
		return DualWindowOutcome{}, ErrWindowStale
	default:
		return DualWindowOutcome{}, ErrWindowTooFarAhead
	}

	if !VerifyDW2SigFast(BackendAuto, s.Mode, s.NetworkID, s.AccountID, s.RecoveryEpoch, targetRoot, auth) {
		return DualWindowOutcome{}, ErrWindowInvalidSig
	}

	if doRollover {
		s.CurRoot = s.NextRoot
		s.NextRoot = auth.FutureRoot
		s.WindowID = auth.TargetWindow
		s.SpentLeafBitmap = uint32(1) << auth.LeafIdx
		s.IntentBitmap = uint32(1) << auth.PaymentSlot
	} else {
		s.SpentLeafBitmap |= uint32(1) << auth.LeafIdx
		s.IntentBitmap |= uint32(1) << auth.PaymentSlot
	}
	if s.Mode == ChainModeEthereumNonce {
		s.ExecNonce++
	}
	return DualWindowOutcome{
		WindowID:     s.WindowID,
		PaymentSlot:  auth.PaymentSlot,
		LeafIdx:      auth.LeafIdx,
		RolledOver:   doRollover,
		RotationOnly: false,
		NewExecNonce: s.ExecNonce,
	}, nil
}

// DW2WindowTree holds the pre-built height-5 Merkle tree for a 64-bit window_id.
type DW2WindowTree struct {
	WindowID uint64
	Root     [16]byte
	levels   [DualWindowHeight + 1][DualWindowLeaves][16]byte
}

// DW2Signer owns one-time leaf allocation and retry caching (callers NEVER supply leaf_idx!).
type DW2Signer struct {
	Mode          ChainMode
	MasterSeed    [32]byte
	NetworkID     uint32
	AccountID     [32]byte
	RecoveryEpoch uint32
	usedLeaves    map[uint64]uint32
	cached        map[[2]uint64]*DualWindowAuth
}

func NewDW2Signer(mode ChainMode, masterSeed [32]byte, networkID uint32, accountID [32]byte, epoch uint32) *DW2Signer {
	return &DW2Signer{
		Mode:          mode,
		MasterSeed:    masterSeed,
		NetworkID:     networkID,
		AccountID:     accountID,
		RecoveryEpoch: epoch,
		usedLeaves:    make(map[uint64]uint32),
		cached:        make(map[[2]uint64]*DualWindowAuth),
	}
}

func (s *DW2Signer) deriveLeaf(windowID uint64, leafIdx uint8) ([L][16]byte, [16]byte) {
	ctx64 := BuildDW2Context64(DomainDW2Chain, s.NetworkID, s.AccountID, s.RecoveryEpoch, windowID, leafIdx)
	ctxID := sha256.Sum256(ctx64[:])
	var sk [L][16]byte
	var rootBuf [RootBufLen]byte
	copy(rootBuf[0:CtxIDLen], ctxID[:])
	var stepBuf [StepBufLen]byte
	copy(stepBuf[0:CtxIDLen], ctxID[:])

	var skIn [100]byte
	copy(skIn[0:32], s.MasterSeed[:])
	copy(skIn[32:96], ctx64[:])
	skIn[96] = 'W'
	skIn[97] = '2'

	for i := 0; i < L; i++ {
		skIn[98] = byte(i >> 8)
		skIn[99] = byte(i & 0xff)
		sf := sha256.Sum256(skIn[:])
		copy(sk[i][:], sf[0:16])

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
	rf := sha256.Sum256(rootBuf[:])
	var pk [16]byte
	copy(pk[:], rf[0:16])
	return sk, pk
}

func (s *DW2Signer) BuildWindow(windowID uint64) *DW2WindowTree {
	t := &DW2WindowTree{WindowID: windowID}
	for i := 0; i < DualWindowLeaves; i++ {
		_, pk := s.deriveLeaf(windowID, uint8(i))
		t.levels[0][i] = pk
	}
	for lvl := uint16(0); lvl < uint16(DualWindowHeight); lvl++ {
		nParent := DualWindowLeaves >> (lvl + 1)
		for p := 0; p < nParent; p++ {
			t.levels[lvl+1][p] = hashDW2MerkleNode(
				s.NetworkID, s.AccountID, s.RecoveryEpoch, windowID,
				lvl, uint32(p), t.levels[lvl][2*p], t.levels[lvl][2*p+1],
			)
		}
	}
	t.Root = t.levels[DualWindowHeight][0]
	return t
}

func (s *DW2Signer) reserveOrdinaryLeaf(windowID uint64) (uint8, error) {
	mask := s.usedLeaves[windowID]
	for leaf := uint8(0); leaf < OrdinaryLeaves; leaf++ {
		if (mask & (uint32(1) << leaf)) == 0 {
			s.usedLeaves[windowID] = mask | (uint32(1) << leaf)
			return leaf, nil
		}
	}
	return 0, ErrSignerExhausted
}

func (s *DW2Signer) signLeafInternal(
	t *DW2WindowTree,
	leafIdx, paymentSlot, flags uint8,
	futureRoot [16]byte,
	execNonce, expirySlot uint64,
	actionHash [32]byte,
	optRand [16]byte,
) (*DualWindowAuth, error) {
	payloadHash := ComputeDW2PayloadHash(s.Mode, flags, paymentSlot, t.WindowID, futureRoot, execNonce, expirySlot, actionHash)
	sk, _ := s.deriveLeaf(t.WindowID, leafIdx)
	chainCtx := BuildDW2Context64(DomainDW2Chain, s.NetworkID, s.AccountID, s.RecoveryEpoch, t.WindowID, leafIdx)

	mac := hmac.New(sha256.New, s.MasterSeed[:])
	mac.Write([]byte("MWS2"))
	mac.Write(optRand[:])
	mac.Write(chainCtx[:])
	mac.Write(t.Root[:])
	mac.Write(payloadHash[:])
	sum := mac.Sum(nil)
	var salt [16]byte
	copy(salt[:], sum[0:16])

	chalCtx := BuildDW2Context64(DomainDW2Chal, s.NetworkID, s.AccountID, s.RecoveryEpoch, t.WindowID, leafIdx)
	var chalBuf [128]byte
	copy(chalBuf[0:64], chalCtx[:])
	copy(chalBuf[64:80], t.Root[:])
	copy(chalBuf[80:96], salt[:])
	copy(chalBuf[96:128], payloadHash[:])
	chalFull := sha256.Sum256(chalBuf[:])
	var digest16 [16]byte
	copy(digest16[:], chalFull[0:16])

	digits := UnrankV1(digest16)
	ctxID := sha256.Sum256(chainCtx[:])

	var openings [L][16]byte
	var stepBuf [StepBufLen]byte
	copy(stepBuf[0:CtxIDLen], ctxID[:])
	for i := 0; i < L; i++ {
		reveal := Cap - int(digits[i])
		binary.BigEndian.PutUint16(stepBuf[CtxIDLen:CtxIDLen+2], uint16(i))
		copy(stepBuf[CtxIDLen+4:StepBufLen], sk[i][:])
		for step := 0; step < reveal; step++ {
			binary.BigEndian.PutUint16(stepBuf[CtxIDLen+2:CtxIDLen+4], uint16(step))
			h := sha256.Sum256(stepBuf[:])
			copy(stepBuf[CtxIDLen+4:StepBufLen], h[0:16])
		}
		copy(openings[i][:], stepBuf[CtxIDLen+4:StepBufLen])
	}

	var path [DualWindowHeight][16]byte
	idx := int(leafIdx)
	for lvl := 0; lvl < int(DualWindowHeight); lvl++ {
		path[lvl] = t.levels[lvl][idx^1]
		idx >>= 1
	}

	auth := &DualWindowAuth{
		Flags:        flags,
		PaymentSlot:  paymentSlot,
		LeafIdx:      leafIdx,
		TargetWindow: t.WindowID,
		Salt:         salt,
		Openings:     openings,
		MerklePath:   path,
		FutureRoot:   futureRoot,
		ExecNonce:    execNonce,
		ExpirySlot:   expirySlot,
		ActionHash:   actionHash,
	}
	if !VerifyDW2Sig(s.Mode, s.NetworkID, s.AccountID, s.RecoveryEpoch, t.Root, auth) {
		return nil, ErrWindowInvalidSig
	}
	s.cached[[2]uint64{t.WindowID, uint64(paymentSlot)}] = auth
	return auth, nil
}

// SignPayment allocates the next unused leaf (0..30), sets payment_slot = leaf_idx, and caches the result.
func (s *DW2Signer) SignPayment(
	t *DW2WindowTree,
	isRollover bool,
	futureRoot [16]byte,
	execNonce, expirySlot uint64,
	actionHash [32]byte,
	optRand [16]byte,
) (*DualWindowAuth, error) {
	leaf, err := s.reserveOrdinaryLeaf(t.WindowID)
	if err != nil {
		return nil, err
	}
	var flags uint8
	if isRollover {
		flags = FlagRollover
	}
	return s.signLeafInternal(t, leaf, leaf, flags, futureRoot, execNonce, expirySlot, actionHash, optRand)
}

// ReplacePayment allocates a FRESH leaf (0..30) for an existing payment_slot (zero key reuse!).
func (s *DW2Signer) ReplacePayment(
	t *DW2WindowTree,
	paymentSlot uint8,
	isRollover bool,
	futureRoot [16]byte,
	execNonce, expirySlot uint64,
	newActionHash [32]byte,
	optRand [16]byte,
) (*DualWindowAuth, error) {
	if paymentSlot >= OrdinaryLeaves {
		return nil, ErrWindowSlotOutOfRange
	}
	freshLeaf, err := s.reserveOrdinaryLeaf(t.WindowID)
	if err != nil {
		return nil, err
	}
	var flags uint8
	if isRollover {
		flags = FlagRollover
	}
	return s.signLeafInternal(t, freshLeaf, paymentSlot, flags, futureRoot, execNonce, expirySlot, newActionHash, optRand)
}

// RetryPayment returns the exact persisted authorization without consuming any key.
func (s *DW2Signer) RetryPayment(windowID uint64, paymentSlot uint8) (*DualWindowAuth, error) {
	a, ok := s.cached[[2]uint64{windowID, uint64(paymentSlot)}]
	if !ok {
		return nil, ErrSignerNotFound
	}
	return a, nil
}

// SignRotationOnly uses reserved leaf 31 (moves no funds, advances window_id -> window_id + 1).
func (s *DW2Signer) SignRotationOnly(
	t *DW2WindowTree,
	futureRoot [16]byte,
	expirySlot uint64,
	optRand [16]byte,
) (*DualWindowAuth, error) {
	if prev, ok := s.cached[[2]uint64{t.WindowID, uint64(RotationOnlyLeaf)}]; ok {
		return prev, nil
	}
	s.usedLeaves[t.WindowID] |= (uint32(1) << RotationOnlyLeaf)
	var zeroAction [32]byte
	return s.signLeafInternal(t, RotationOnlyLeaf, RotationOnlyLeaf, FlagRotationOnly, futureRoot, 0, expirySlot, zeroAction, optRand)
}
