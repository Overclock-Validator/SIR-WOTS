//! BabyBear prime field (`p = 2^31 - 2^27 + 1 = 2,013,265,921`),
//! quartic extension `EF4 = F_p[X] / (X^4 - 11)` (~124-bit algebraic soundness),
//! and radix-2 NTT / INTT / Coset LDE for FRI STARK proving & verification.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// BabyBear prime: `p = 15 * 2^27 + 1 = 0x7800_0001`.
pub const BABYBEAR_P: u32 = 0x7800_0001;
/// Multiplicative generator of `F_p^*` (Plonky3 standard).
pub const BABYBEAR_GEN: u32 = 31;
/// Quartic non-residue `W = 11` for `EF4 = F_p[X] / (X^4 - 11)`.
pub const EF4_W: u32 = 11;
/// Coset shift generator for LDE (avoids vanishing on trace subgroup `H`).
pub const COSET_SHIFT: u32 = BABYBEAR_GEN;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Fp(pub u32);

impl Fp {
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    #[inline(always)]
    pub const fn new(x: u32) -> Self {
        Self(x % BABYBEAR_P)
    }

    #[inline(always)]
    pub const fn from_u64(x: u64) -> Self {
        Self((x % (BABYBEAR_P as u64)) as u32)
    }

    #[inline(always)]
    pub const fn as_u32(self) -> u32 {
        self.0
    }

    #[inline(always)]
    pub const fn add(self, rhs: Self) -> Self {
        let mut s = self.0.wrapping_add(rhs.0);
        if s >= BABYBEAR_P {
            s = s.wrapping_sub(BABYBEAR_P);
        }
        Self(s)
    }

    #[inline(always)]
    pub const fn sub(self, rhs: Self) -> Self {
        if self.0 >= rhs.0 {
            Self(self.0 - rhs.0)
        } else {
            Self(self.0.wrapping_add(BABYBEAR_P).wrapping_sub(rhs.0))
        }
    }

    #[inline(always)]
    pub const fn neg(self) -> Self {
        if self.0 == 0 {
            Self::ZERO
        } else {
            Self(BABYBEAR_P - self.0)
        }
    }

    #[inline(always)]
    pub const fn mul(self, rhs: Self) -> Self {
        Self((((self.0 as u64) * (rhs.0 as u64)) % (BABYBEAR_P as u64)) as u32)
    }

    #[inline(always)]
    pub const fn square(self) -> Self {
        self.mul(self)
    }

    /// S-box `x^7` (4 multiplications).
    #[inline(always)]
    pub const fn pow7(self) -> Self {
        let x2 = self.square();
        let x3 = x2.mul(self);
        let x4 = x2.square();
        x3.mul(x4)
    }

    pub const fn pow(self, mut exp: u64) -> Self {
        let mut base = self;
        let mut acc = Self::ONE;
        while exp > 0 {
            if (exp & 1) != 0 {
                acc = acc.mul(base);
            }
            base = base.square();
            exp >>= 1;
        }
        acc
    }

    #[inline(always)]
    pub const fn inv(self) -> Self {
        // Fermat's little theorem: a^(p-2) mod p
        self.pow((BABYBEAR_P - 2) as u64)
    }

    /// Primitive `2^log_n`-th root of unity in BabyBear (`log_n <= 27`).
    pub const fn two_adic_root(log_n: u32) -> Self {
        // g^15 has exact order 2^27
        let omega27 = Self(BABYBEAR_GEN).pow(15);
        let mut r = omega27;
        let mut k = 27 - log_n;
        while k > 0 {
            r = r.square();
            k -= 1;
        }
        r
    }
}

/// Quartic extension field `EF4 = F_p[X] / (X^4 - 11)` (~124-bit soundness).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct EF4(pub [Fp; 4]);

impl EF4 {
    pub const ZERO: Self = Self([Fp::ZERO; 4]);
    pub const ONE: Self = Self([Fp::ONE, Fp::ZERO, Fp::ZERO, Fp::ZERO]);

    #[inline(always)]
    pub const fn from_fp(x: Fp) -> Self {
        Self([x, Fp::ZERO, Fp::ZERO, Fp::ZERO])
    }

    #[inline(always)]
    pub const fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0].add(rhs.0[0]),
            self.0[1].add(rhs.0[1]),
            self.0[2].add(rhs.0[2]),
            self.0[3].add(rhs.0[3]),
        ])
    }

    #[inline(always)]
    pub const fn sub(self, rhs: Self) -> Self {
        Self([
            self.0[0].sub(rhs.0[0]),
            self.0[1].sub(rhs.0[1]),
            self.0[2].sub(rhs.0[2]),
            self.0[3].sub(rhs.0[3]),
        ])
    }

    #[inline(always)]
    pub const fn scale(self, s: Fp) -> Self {
        Self([
            self.0[0].mul(s),
            self.0[1].mul(s),
            self.0[2].mul(s),
            self.0[3].mul(s),
        ])
    }

    #[inline(always)]
    pub const fn mul(self, rhs: Self) -> Self {
        let a = self.0;
        let b = rhs.0;
        let w = Fp(EF4_W);

        let c0 = a[0]
            .mul(b[0])
            .add(w.mul(a[1].mul(b[3]).add(a[2].mul(b[2])).add(a[3].mul(b[1]))));
        let c1 = a[0]
            .mul(b[1])
            .add(a[1].mul(b[0]))
            .add(w.mul(a[2].mul(b[3]).add(a[3].mul(b[2]))));
        let c2 = a[0]
            .mul(b[2])
            .add(a[1].mul(b[1]))
            .add(a[2].mul(b[0]))
            .add(w.mul(a[3].mul(b[3])));
        let c3 = a[0]
            .mul(b[3])
            .add(a[1].mul(b[2]))
            .add(a[2].mul(b[1]))
            .add(a[3].mul(b[0]));
        Self([c0, c1, c2, c3])
    }

    #[inline(always)]
    pub const fn square(self) -> Self {
        self.mul(self)
    }

    pub const fn pow(self, mut exp: u64) -> Self {
        let mut base = self;
        let mut acc = Self::ONE;
        while exp > 0 {
            if (exp & 1) != 0 {
                acc = acc.mul(base);
            }
            base = base.square();
            exp >>= 1;
        }
        acc
    }

    /// Exact inverse in `F_p[X]/(X^4 - 11)` via Frobenius norm tower:
    /// `a^{-1} = conj(a) * norm_half^{-1}` in `F_{p^2}`.
    pub const fn inv(self) -> Self {
        // Compute a^{p^4 - 2} or use tower inverse.
        // Tower: a = (u0 + u1*X^2) + X*(v0 + v1*X^2) with X^4 = w.
        // Simpler: Frobenius conj: sigma(a) = (a0, -a1, a2, -a3) -> a*sigma(a) in F_{p^2} (even coeffs only!)
        let conj = Self([self.0[0], self.0[1].neg(), self.0[2], self.0[3].neg()]);
        let prod = self.mul(conj); // prod = (e0, 0, e2, 0) where e0 + e2*X^2 in F_{p^2}
        let e0 = prod.0[0];
        let e2 = prod.0[2];
        // Inverse of (e0 + e2*Y) mod (Y^2 - w): (e0 - e2*Y) / (e0^2 - w*e2^2)
        let denom = e0.square().sub(Fp(EF4_W).mul(e2.square())).inv();
        let inv_even = Self([e0.mul(denom), Fp::ZERO, e2.neg().mul(denom), Fp::ZERO]);
        conj.mul(inv_even)
    }

    #[inline]
    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        for i in 0..4 {
            out[i * 4..(i + 1) * 4].copy_from_slice(&self.0[i].0.to_le_bytes());
        }
        out
    }

    #[inline]
    pub fn from_le_bytes(b: &[u8; 16]) -> Self {
        Self([
            Fp::new(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Fp::new(u32::from_le_bytes([b[4], b[5], b[6], b[7]])),
            Fp::new(u32::from_le_bytes([b[8], b[9], b[10], b[11]])),
            Fp::new(u32::from_le_bytes([b[12], b[13], b[14], b[15]])),
        ])
    }
}

/// In-place radix-2 Cooley-Tukey NTT over BabyBear.
pub fn ntt_in_place(a: &mut [Fp]) {
    let n = a.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }
    let log_n = n.trailing_zeros();

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            a.swap(i, j);
        }
    }

    let mut len = 2usize;
    let mut stage = 1u32;
    while len <= n {
        let wlen = Fp::two_adic_root(stage);
        let half = len >> 1;
        for start in (0..n).step_by(len) {
            let mut w = Fp::ONE;
            for k in 0..half {
                let u = a[start + k];
                let v = a[start + k + half].mul(w);
                a[start + k] = u.add(v);
                a[start + k + half] = u.sub(v);
                w = w.mul(wlen);
            }
        }
        len <<= 1;
        stage += 1;
    }
    let _ = log_n;
}

/// In-place inverse radix-2 NTT over BabyBear.
pub fn intt_in_place(a: &mut [Fp]) {
    let n = a.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }
    ntt_in_place(a);
    a[1..].reverse();
    let inv_n = Fp::new(n as u32).inv();
    for x in a.iter_mut() {
        *x = x.mul(inv_n);
    }
}

/// Low-Degree Extension (LDE) of evaluations on `H` (size `n`) onto coset `g * D` (size `n * blowup`).
pub fn coset_lde(evals_on_h: &[Fp], blowup: usize) -> Vec<Fp> {
    let n = evals_on_h.len();
    let lde_n = n * blowup;
    let mut coeffs = evals_on_h.to_vec();
    intt_in_place(&mut coeffs);

    let mut padded = Vec::with_capacity(lde_n);
    let shift = Fp(COSET_SHIFT);
    let mut s_pow = Fp::ONE;
    for c in coeffs.iter() {
        padded.push(c.mul(s_pow));
        s_pow = s_pow.mul(shift);
    }
    padded.resize(lde_n, Fp::ZERO);
    ntt_in_place(&mut padded);
    padded
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_babybear_ef4_and_ntt() {
        // Verify W = 11 is a quartic non-residue mod p
        let w = Fp(EF4_W);
        assert_ne!(w.pow(((BABYBEAR_P - 1) / 4) as u64), Fp::ONE);
        assert_eq!(w.pow(((BABYBEAR_P - 1) / 2) as u64), Fp::ONE.neg());

        // Verify EF4 inverse
        let a = EF4([Fp(12345), Fp(67890), Fp(111111), Fp(999999)]);
        let a_inv = a.inv();
        assert_eq!(a.mul(a_inv), EF4::ONE);

        // Verify NTT / INTT round-trip
        let mut poly: Vec<Fp> = (0..64).map(|i| Fp::new(i * 17 + 3)).collect();
        let orig = poly.clone();
        ntt_in_place(&mut poly);
        intt_in_place(&mut poly);
        assert_eq!(poly, orig);
    }
}
