// Package sirwots implements the frozen SirWOTS-128 v1 post-quantum authentication
// scheme (L=29, cap=25, R=302, 498-byte wire authorization, 32-byte ctx_id, 52-byte
// single-block SHA-256 chain steps) with Narya-style Go + Plan9 ASM (AVX-512 & AVX2)
// verification for the Mithril Solana client.
package sirwots

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/binary"
	"errors"
)

const (
	// L is the number of Winternitz hash chains.
	L = 29
	// Cap is the maximum number of steps per chain.
	Cap = 25
	// ConstantSum is the fixed sum of the 29 decoded digits.
	ConstantSum = 302

	// SchemeID is the wire format identifier byte ('S').
	SchemeID byte = 0x53
	// AuthLen is the exact wire authorization size in bytes (2 + 16 + 16 + 29*16).
	AuthLen = 498

	// CtxIDLen is the full untruncated 256-bit context ID length in bytes.
	CtxIDLen = 32
	// StepBufLen is the single-block SHA-256 chain step input length (32 + 2 + 2 + 16).
	StepBufLen = 52
	// RootBufLen is the public-key root commitment input length (32 + 29*16).
	RootBufLen = 496
	// ChalBufLen is the challenge digest input length (64 + 16 + 16 + 16 + 8 + 32).
	ChalBufLen = 152

	// MaxCpiAccounts is the bounded account-meta list size for MCA2 CPI action binding.
	MaxCpiAccounts = 16
)

var (
	// DomainChain is the 4-byte domain tag for chain steps and root commitments ("MTH1").
	DomainChain = [4]byte{'M', 'T', 'H', '1'}
	// DomainChallenge is the 4-byte domain tag for message challenge digests ("MTM1").
	DomainChallenge = [4]byte{'M', 'T', 'M', '1'}

	// ErrInvalidAuthLen is returned when an authorization slice is not 498 bytes.
	ErrInvalidAuthLen = errors.New("sirwots: invalid authorization length (expected 498 bytes)")
	// ErrInvalidSchemeID is returned when byte 0 of an authorization is not 0x53.
	ErrInvalidSchemeID = errors.New("sirwots: invalid scheme_id (expected 0x53)")
	// ErrTooManyCpiAccounts is returned when MCA2 receives > MaxCpiAccounts metas.
	ErrTooManyCpiAccounts = errors.New("sirwots: too many CPI accounts (max 16)")
)

// Context identifies a unique one-time signing position (network, wallet, lane, epoch, gen).
type Context struct {
	NetworkID     uint32
	WalletPDA     [32]byte
	LaneID        uint32
	RecoveryEpoch uint32
	Gen           uint64
}

// Action is the authenticated payload committed in the 152-byte challenge.
type Action struct {
	ExpirySlot uint64
	ActionHash [32]byte
}

// CpiAccountMeta represents one ordered account entry in a Solana CPI intent (MCA2).
type CpiAccountMeta struct {
	Pubkey     [32]byte
	IsWritable bool
	IsSigner   bool
}

// Auth is the decoded 498-byte SirWOTS-128 v1 wire authorization.
type Auth struct {
	SchemeID byte
	LaneID   byte
	NextPK   [16]byte
	Salt     [16]byte
	Openings [L][16]byte
}

// VerifyItem bundles all inputs for one authorization in a batch verification call.
type VerifyItem struct {
	Ctx       Context
	PKRoot    [16]byte
	Action    Action
	AuthBytes [AuthLen]byte
}

// ParseAuth parses a 498-byte slice into an Auth struct.
func ParseAuth(b []byte) (Auth, error) {
	if len(b) != AuthLen {
		return Auth{}, ErrInvalidAuthLen
	}
	if b[0] != SchemeID {
		return Auth{}, ErrInvalidSchemeID
	}
	var a Auth
	a.SchemeID = b[0]
	a.LaneID = b[1]
	copy(a.NextPK[:], b[2:18])
	copy(a.Salt[:], b[18:34])
	for i := 0; i < L; i++ {
		off := 34 + i*16
		copy(a.Openings[i][:], b[off:off+16])
	}
	return a, nil
}

// ToBytes serializes an Auth into the canonical 498-byte wire format.
func (a *Auth) ToBytes() [AuthLen]byte {
	var out [AuthLen]byte
	out[0] = a.SchemeID
	out[1] = a.LaneID
	copy(out[2:18], a.NextPK[:])
	copy(out[18:34], a.Salt[:])
	for i := 0; i < L; i++ {
		off := 34 + i*16
		copy(out[off:off+16], a.Openings[i][:])
	}
	return out
}

// BuildContext64 builds the canonical 64-byte context block for the given domain tag.
func BuildContext64(domain [4]byte, ctx Context) [64]byte {
	var out [64]byte
	copy(out[0:4], domain[:])
	binary.BigEndian.PutUint32(out[4:8], ctx.NetworkID)
	copy(out[8:40], ctx.WalletPDA[:])
	binary.BigEndian.PutUint32(out[40:44], ctx.LaneID)
	binary.BigEndian.PutUint32(out[44:48], ctx.RecoveryEpoch)
	binary.BigEndian.PutUint64(out[48:56], ctx.Gen)
	// out[56:64] remains zero
	return out
}

// ComputeContextID computes the full 32-byte (256-bit) ctx_id = SHA256(ctx64("MTH1", ctx)).
func ComputeContextID(ctx Context) [CtxIDLen]byte {
	c64 := BuildContext64(DomainChain, ctx)
	return sha256.Sum256(c64[:])
}

// ComputeChallenge128 computes the 16-byte challenge digest from the 152-byte transcript.
func ComputeChallenge128(ctx Context, pkRoot, nextPK, salt [16]byte, action Action) [16]byte {
	var buf [ChalBufLen]byte
	c64 := BuildContext64(DomainChallenge, ctx)
	copy(buf[0:64], c64[:])
	copy(buf[64:80], pkRoot[:])
	copy(buf[80:96], nextPK[:])
	copy(buf[96:112], salt[:])
	binary.BigEndian.PutUint64(buf[112:120], action.ExpirySlot)
	copy(buf[120:152], action.ActionHash[:])
	h := sha256.Sum256(buf[:])
	var d [16]byte
	copy(d[:], h[0:16])
	return d
}

// ComputeCpiActionHash computes the canonical MCA2 Solana CPI action hash binding
// amount, target program ID, ordered account metas (pubkey + requested writable/signer flags),
// and instruction data.
func ComputeCpiActionHash(
	amountLamports uint64,
	targetProgram [32]byte,
	accounts []CpiAccountMeta,
	cpiData []byte,
) ([32]byte, error) {
	if len(accounts) > MaxCpiAccounts {
		return [32]byte{}, ErrTooManyCpiAccounts
	}
	h := sha256.New()
	var hdr [4 + 8 + 32 + 1]byte
	copy(hdr[0:4], "MCA2")
	binary.BigEndian.PutUint64(hdr[4:12], amountLamports)
	copy(hdr[12:44], targetProgram[:])
	hdr[44] = byte(len(accounts))
	h.Write(hdr[:])
	var meta [34]byte
	for _, a := range accounts {
		copy(meta[0:32], a.Pubkey[:])
		if a.IsWritable {
			meta[32] = 1
		} else {
			meta[32] = 0
		}
		if a.IsSigner {
			meta[33] = 1
		} else {
			meta[33] = 0
		}
		h.Write(meta[:])
	}
	h.Write(cpiData)
	var out [32]byte
	copy(out[:], h.Sum(nil))
	return out, nil
}

// DeriveKeypair deterministically derives the 29 secret chain starts and 16-byte pk_root
// matching Rust's SirWotsClientSigner::derive_keypair bit-for-bit.
func DeriveKeypair(masterSeed [32]byte, ctx Context) (sk [L][16]byte, pkRoot [16]byte) {
	ctx64 := BuildContext64(DomainChain, ctx)
	ctxID := sha256.Sum256(ctx64[:])

	var rootBuf [RootBufLen]byte
	copy(rootBuf[0:CtxIDLen], ctxID[:])

	var stepBuf [StepBufLen]byte
	copy(stepBuf[0:CtxIDLen], ctxID[:])

	var skIn [32 + 64 + 4]byte
	copy(skIn[0:32], masterSeed[:])
	copy(skIn[32:96], ctx64[:])
	skIn[96] = 'S'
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
	copy(pkRoot[:], rootFull[0:16])
	return sk, pkRoot
}

// DeriveHedgedSalt derives an unpredictable 128-bit challenge randomizer via RFC 2104
// HMAC-SHA-256 (matching Rust's derive_hedged_salt and FIPS 205 §11.2.1).
func DeriveHedgedSalt(
	masterSeed [32]byte,
	ctx Context,
	pkCur, pkNext, optRand [16]byte,
	action Action,
) [16]byte {
	ctx64 := BuildContext64(DomainChain, ctx)
	mac := hmac.New(sha256.New, masterSeed[:])
	mac.Write([]byte("MTS1"))
	mac.Write(optRand[:])
	mac.Write(ctx64[:])
	mac.Write(pkCur[:])
	mac.Write(pkNext[:])
	var exp [8]byte
	binary.BigEndian.PutUint64(exp[:], action.ExpirySlot)
	mac.Write(exp[:])
	mac.Write(action.ActionHash[:])
	sum := mac.Sum(nil)
	var salt [16]byte
	copy(salt[:], sum[0:16])
	return salt
}

// SignWithRawSalt signs an action using an explicit 16-byte salt (for test vectors / benchmarks).
// Production callers should use SignHedged with durable journal reservation.
func SignWithRawSalt(masterSeed [32]byte, ctx Context, salt [16]byte, action Action) ([AuthLen]byte, [16]byte) {
	skCur, pkCur := DeriveKeypair(masterSeed, ctx)
	nextCtx := ctx
	nextCtx.Gen++
	_, pkNext := DeriveKeypair(masterSeed, nextCtx)

	auth := Auth{
		SchemeID: SchemeID,
		LaneID:   byte(ctx.LaneID),
		NextPK:   pkNext,
		Salt:     salt,
	}

	digest16 := ComputeChallenge128(ctx, pkCur, pkNext, salt, action)
	digits := UnrankV1(digest16)

	ctxID := ComputeContextID(ctx)
	var stepBuf [StepBufLen]byte
	copy(stepBuf[0:CtxIDLen], ctxID[:])

	for i := 0; i < L; i++ {
		revealSteps := Cap - int(digits[i])
		binary.BigEndian.PutUint16(stepBuf[CtxIDLen:CtxIDLen+2], uint16(i))
		copy(stepBuf[CtxIDLen+4:StepBufLen], skCur[i][:])
		for step := 0; step < revealSteps; step++ {
			binary.BigEndian.PutUint16(stepBuf[CtxIDLen+2:CtxIDLen+4], uint16(step))
			h := sha256.Sum256(stepBuf[:])
			copy(stepBuf[CtxIDLen+4:StepBufLen], h[0:16])
		}
		copy(auth.Openings[i][:], stepBuf[CtxIDLen+4:StepBufLen])
	}

	return auth.ToBytes(), pkCur
}

// SignHedged signs an action using the RFC 2104 HMAC-SHA-256 hedged randomizer.
func SignHedged(masterSeed [32]byte, ctx Context, optRand [16]byte, action Action) ([AuthLen]byte, [16]byte) {
	_, pkCur := DeriveKeypair(masterSeed, ctx)
	nextCtx := ctx
	nextCtx.Gen++
	_, pkNext := DeriveKeypair(masterSeed, nextCtx)
	salt := DeriveHedgedSalt(masterSeed, ctx, pkCur, pkNext, optRand, action)
	return SignWithRawSalt(masterSeed, ctx, salt, action)
}
