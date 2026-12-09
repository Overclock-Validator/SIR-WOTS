package sirwots

import (
	"encoding/binary"
	"math/bits"
)

// u128 is a stack-allocated unsigned 128-bit integer (zero heap allocations).
type u128 struct {
	hi uint64
	lo uint64
}

func u128Add(a, b u128) u128 {
	lo, carry := bits.Add64(a.lo, b.lo, 0)
	hi, _ := bits.Add64(a.hi, b.hi, carry)
	return u128{hi: hi, lo: lo}
}

func u128Sub(a, b u128) u128 {
	lo, borrow := bits.Sub64(a.lo, b.lo, 0)
	hi, _ := bits.Sub64(a.hi, b.hi, borrow)
	return u128{hi: hi, lo: lo}
}

func u128Cmp(a, b u128) int {
	if a.hi < b.hi {
		return -1
	}
	if a.hi > b.hi {
		return 1
	}
	if a.lo < b.lo {
		return -1
	}
	if a.lo > b.lo {
		return 1
	}
	return 0
}

func u128MulU32(a u128, m uint32) (u128, bool) {
	hi0, lo0 := bits.Mul64(a.lo, uint64(m))
	hi1, lo1 := bits.Mul64(a.hi, uint64(m))
	if hi1 != 0 {
		return u128{}, true
	}
	hiSum, carry := bits.Add64(lo1, hi0, 0)
	return u128{hi: hiSum, lo: lo0}, carry != 0
}

func u128Shl(a u128, shift uint) u128 {
	if shift == 0 {
		return a
	}
	if shift >= 128 {
		return u128{}
	}
	if shift >= 64 {
		return u128{hi: a.lo << (shift - 64), lo: 0}
	}
	return u128{
		hi: (a.hi << shift) | (a.lo >> (64 - shift)),
		lo: a.lo << shift,
	}
}

func u128SaturatingAdd(a, b u128) u128 {
	lo, c1 := bits.Add64(a.lo, b.lo, 0)
	hi, c2 := bits.Add64(a.hi, b.hi, c1)
	if c2 != 0 {
		return u128{hi: ^uint64(0), lo: ^uint64(0)}
	}
	return u128{hi: hi, lo: lo}
}

var (
	pairW [51]uint16
	quadW [101]uint32
	dpRem [7][ConstantSum + 1]u128
)

func init() {
	for p := 0; p <= 50; p++ {
		if p <= 25 {
			pairW[p] = uint16(p + 1)
		} else {
			pairW[p] = uint16(50 - p + 1)
		}
	}
	for qs := 0; qs <= 100; qs++ {
		lo := qs - 50
		if lo < 0 {
			lo = 0
		}
		hi := qs
		if hi > 50 {
			hi = 50
		}
		var acc uint32
		for p1 := lo; p1 <= hi; p1++ {
			acc += uint32(pairW[p1]) * uint32(pairW[qs-p1])
		}
		quadW[qs] = acc
	}
	for s := 0; s <= Cap; s++ {
		dpRem[0][s] = u128{lo: 1}
	}
	for g := 1; g < 7; g++ {
		for s := 0; s <= ConstantSum; s++ {
			var acc u128
			maxQS := s
			if maxQS > 100 {
				maxQS = 100
			}
			for qs := 0; qs <= maxQS; qs++ {
				prod, ovf := u128MulU32(dpRem[g-1][s-qs], quadW[qs])
				if ovf {
					acc = u128{hi: ^uint64(0), lo: ^uint64(0)}
					break
				}
				acc = u128SaturatingAdd(acc, prod)
			}
			dpRem[g][s] = acc
		}
	}
}

// divModSmall128 computes q = r / sub (guaranteed q < quadW[qs] <= 11,726 < 2^14)
// and rem = r % sub using a branch-light 14-bit shift-subtract loop (no big.Int).
func divModSmall128(r, sub u128) (uint32, u128) {
	if r.hi == 0 && sub.hi == 0 {
		q := uint32(r.lo / sub.lo)
		return q, u128{lo: r.lo - uint64(q)*sub.lo}
	}
	var q uint32
	for bit := uint(13); ; bit-- {
		// Check if sub << bit <= r without overflowing 128 bits:
		// sub << bit overflows only if sub.hi >> (64 - bit) != 0 (for bit > 0).
		if bit == 0 || (sub.hi>>(64-bit)) == 0 {
			shifted := u128Shl(sub, bit)
			if u128Cmp(r, shifted) >= 0 {
				r = u128Sub(r, shifted)
				q |= 1 << bit
			}
		}
		if bit == 0 {
			break
		}
	}
	return q, r
}

// UnrankV1 maps a 16-byte (128-bit) big-endian challenge digest injectively onto 29
// Winternitz digits in [0..25] summing to 302 (canonical 4-chain grouped order).
// Matches Rust (`unrank_sirwots_29_25_302`), C++ (`DecoderV1::unrank`), and Lean (`unrankV1`).
func UnrankV1(digest [16]byte) [L]uint8 {
	r := u128{
		hi: binary.BigEndian.Uint64(digest[0:8]),
		lo: binary.BigEndian.Uint64(digest[8:16]),
	}
	var out [L]uint8
	remS := ConstantSum

	for q := 0; q < 7; q++ {
		gRem := 6 - q
		maxAfter := gRem*100 + Cap
		qsLo := remS - maxAfter
		if qsLo < 0 {
			qsLo = 0
		}
		qsHi := remS
		if qsHi > 100 {
			qsHi = 100
		}

		chosenQS := qsHi
		var chosenSub u128
		for qs := qsLo; qs <= qsHi; qs++ {
			sub := dpRem[gRem][remS-qs]
			w := quadW[qs]
			block, ovf := u128MulU32(sub, w)
			if ovf || u128Cmp(r, block) < 0 {
				chosenQS = qs
				chosenSub = sub
				break
			}
			r = u128Sub(r, block)
		}

		var qRank uint32
		qRank, r = divModSmall128(r, chosenSub)

		// Decode quad rank lexicographically into (a, b, c, d)
		p1Lo := chosenQS - 50
		if p1Lo < 0 {
			p1Lo = 0
		}
		p1Hi := chosenQS
		if p1Hi > 50 {
			p1Hi = 50
		}
		chosenP1 := p1Hi
		for p1 := p1Lo; p1 <= p1Hi; p1++ {
			p2 := chosenQS - p1
			cnt := uint32(pairW[p1]) * uint32(pairW[p2])
			if qRank < cnt {
				chosenP1 = p1
				break
			}
			qRank -= cnt
		}
		p2 := chosenQS - chosenP1
		w2 := uint32(pairW[p2])
		r1 := int(qRank / w2)
		r2 := int(qRank % w2)

		aMin := chosenP1 - Cap
		if aMin < 0 {
			aMin = 0
		}
		a := aMin + r1
		b := chosenP1 - a

		cMin := p2 - Cap
		if cMin < 0 {
			cMin = 0
		}
		c := cMin + r2
		d := p2 - c

		out[4*q] = uint8(a)
		out[4*q+1] = uint8(b)
		out[4*q+2] = uint8(c)
		out[4*q+3] = uint8(d)
		remS -= chosenQS
	}
	out[28] = uint8(remS)
	return out
}
