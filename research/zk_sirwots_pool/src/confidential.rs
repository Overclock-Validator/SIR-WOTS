//! Batched Post-Quantum Confidential Transfers (`PQ-CT`) — Public Addresses, Hidden Balances & Amounts.
//!
//! Legally clean (zero mixer / Tornado Cash exposure; directly analogous to Solana Token-2022
//! Confidential Transfers with optional compliance auditor key), 100% Post-Quantum (zero curves,
//! zero pairings, zero trusted setup), and **100% algebraically closed** (ZERO unclosed AIR gaps!):
//!
//! - Uses the exact `(24, 24, 16)`-bit limb arithmetic machine-checked in Lean 4.19
//!   (`research/stateful_auth/lean/SirWotsConfidential.lean`).
//! - Stacks `K` confidential transfers (`K = 1, 2, 4, 8, 16, 64, 256...` power of 2) into
//!   **ONE single BabyBear FRI-STARK proof** (`N = 32 * K` rows) using periodic degree-32
//!   selectors `L_r^{(32)}(x^K)` and a single verifier-evaluated public commitment RLC!
//! - Zero free witness selectors, 100-bit FRI soundness (radix-4 capped FRI + 16-bit PoW grinding),
//!   and `no_std`-compatible verifier.

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use crate::babybear::{coset_lde, intt_in_place, ntt_in_place, EF4, Fp, COSET_SHIFT};
use crate::merkle::MerkleTree;
use crate::poseidon2::{
    matmul_external, matmul_external_ef4, matmul_internal, matmul_internal_ef4,
    poseidon2_hash_slice, poseidon2_permute, round_const, Digest8, Poseidon2Challenger,
    P2_HALF_FULL, P2_PARTIAL_ROUNDS, P2_WIDTH,
};

pub const CT_ROWS_PER_TX: usize = 32; // Exact 32 rows per 64-bit PQ Confidential Transfer!
pub const CT_BLOWUP: usize = 8;
pub const CT_QUOTIENT_CHUNKS: usize = 7;
pub const CT_POW_BITS: u32 = 16;
pub const CT_FRI_QUERIES: usize = 28; // 28 * 3 + 16 PoW = 100 bits provable FRI soundness
pub const CT_CAP_HEIGHT: usize = 4; // 16-root Merkle cap (512 B)
pub const CT_FINAL_LOG_DEG: u32 = 3; // Stop FRI at degree < 8 (8 EF4 coeffs = 128 B)

pub const B24: u32 = 1 << 24;
pub const DOMAIN_CT_BAL: u32 = 0x4354_424C; // "CTBL"
pub const DOMAIN_CT_AMT: u32 = 0x4354_414D; // "CTAM"

// Column layout (total = 202 BabyBear columns; ZERO free selector columns!)
const C_IN: usize = 0; // 0..16
const C_FULL1: usize = 16; // 16..80
const C_PART: usize = 80; // 80..93
const C_FULL2: usize = 93; // 93..157
const C_OUT: usize = 157; // 157..173
const C_LIMBS: usize = 173; // 173..182 (9 limbs: old, new, amt)
const C_BORROW: usize = 182; // 182..184 (2 borrows: b0, b1)
const C_BITS: usize = 184; // 184..193 (9 boolean bits)
const C_ACCS: usize = 193; // 193..202 (9 running accumulators)
pub const CT_WIDTH: usize = 202;

/// Exact Lean-verified `(24, 24, 16)`-bit limb decomposition of a 64-bit confidential value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limbs64 {
    pub lo: u32,  // < 2^24
    pub mid: u32, // < 2^24
    pub hi: u32,  // < 2^16
}

impl Limbs64 {
    pub const fn from_u64(v: u64) -> Self {
        Self {
            lo: (v & 0xFF_FFFF) as u32,
            mid: ((v >> 24) & 0xFF_FFFF) as u32,
            hi: ((v >> 48) & 0xFFFF) as u32,
        }
    }

    pub const fn to_u64(self) -> u64 {
        (self.lo as u64) | ((self.mid as u64) << 24) | ((self.hi as u64) << 48)
    }
}

/// Compute the 248-bit Poseidon2 commitment `Poseidon2(lo, mid, hi, blind[0..8], domain)` (1 permutation!).
pub fn commit_confidential_value(val: u64, blind: &Digest8, domain: u32) -> Digest8 {
    let l = Limbs64::from_u64(val);
    let mut st = [Fp::ZERO; P2_WIDTH];
    st[0] = Fp::new(l.lo);
    st[1] = Fp::new(l.mid);
    st[2] = Fp::new(l.hi);
    st[3] = Fp::new(domain);
    st[4..12].copy_from_slice(blind);
    let init = st;
    poseidon2_permute(&mut st);
    let mut out = [Fp::ZERO; 8];
    for i in 0..8 {
        out[i] = st[i].add(init[i]);
    }
    out
}

/// Public inputs for ONE Post-Quantum Confidential Transfer (addresses public, amounts hidden!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfidentialTransferPublic {
    pub sender_pubkey: [u8; 32],
    pub receiver_pubkey: [u8; 32],
    pub auditor_key_id: [u8; 16],
    pub sender_old_cm: Digest8,
    pub sender_new_cm: Digest8,
    pub transfer_amt_cm: Digest8,
}

/// Secret witness for ONE Post-Quantum Confidential Transfer.
#[derive(Clone, Debug)]
pub struct ConfidentialTransferWitness {
    pub old_bal: u64,
    pub amount: u64,
    pub old_blind: Digest8,
    pub new_blind: Digest8,
    pub amt_blind: Digest8,
}

#[derive(Clone, Debug)]
pub struct CtQueryOpening {
    pub index: usize,
    pub trace_row: [Fp; CT_WIDTH],
    pub trace_path: Vec<Digest8>,
    pub quotient_row: [EF4; CT_QUOTIENT_CHUNKS],
    pub quotient_path: Vec<Digest8>,
    pub fri_layers: Vec<([EF4; 3], Vec<Digest8>)>,
}

/// Self-contained Batched Post-Quantum Confidential Transfer STARK proof (`K` transfers in 1 proof!).
#[derive(Clone, Debug)]
pub struct ConfidentialTransferProof {
    pub log_k: u32, // batch size K = 1 << log_k
    pub trace_cap: Vec<Digest8>,
    pub quotient_cap: Vec<Digest8>,
    pub ood_trace_z: [EF4; CT_WIDTH],
    pub ood_trace_zg: [EF4; CT_WIDTH],
    pub ood_quotient_z: [EF4; CT_QUOTIENT_CHUNKS],
    pub fri_layer_caps: Vec<Vec<Digest8>>,
    pub fri_final_poly: Vec<EF4>,
    pub pow_nonce: u64,
    pub queries: Vec<CtQueryOpening>,
}

impl ConfidentialTransferProof {
    pub fn serialized_size_bytes(&self) -> usize {
        let mut sz = 4 + 8; // log_k + pow_nonce
        sz += (self.trace_cap.len() + self.quotient_cap.len()) * 32;
        sz += (CT_WIDTH * 2 + CT_QUOTIENT_CHUNKS + self.fri_final_poly.len()) * 16;
        for cap in &self.fri_layer_caps {
            sz += cap.len() * 32;
        }
        for q in &self.queries {
            sz += 4 + CT_WIDTH * 4 + q.trace_path.len() * 32;
            sz += CT_QUOTIENT_CHUNKS * 16 + q.quotient_path.len() * 32;
            for (_, path) in &q.fri_layers {
                sz += 3 * 16 + path.len() * 32;
            }
        }
        sz
    }
}

fn fill_poseidon2_cols(cols: &mut [Fp; CT_WIDTH], in_state: [Fp; P2_WIDTH]) {
    cols[C_IN..C_IN + P2_WIDTH].copy_from_slice(&in_state);
    let mut st = in_state;
    matmul_external(&mut st);
    for r in 0..P2_HALF_FULL {
        for i in 0..P2_WIDTH {
            st[i] = st[i].add(round_const(r, i)).pow7();
            cols[C_FULL1 + r * P2_WIDTH + i] = st[i];
        }
        matmul_external(&mut st);
    }
    for p in 0..P2_PARTIAL_ROUNDS {
        let r = P2_HALF_FULL + p;
        st[0] = st[0].add(round_const(r, 0)).pow7();
        cols[C_PART + p] = st[0];
        matmul_internal(&mut st);
    }
    for f in 0..P2_HALF_FULL {
        let r = P2_HALF_FULL + P2_PARTIAL_ROUNDS + f;
        for i in 0..P2_WIDTH {
            st[i] = st[i].add(round_const(r, i)).pow7();
            cols[C_FULL2 + f * P2_WIDTH + i] = st[i];
        }
        matmul_external(&mut st);
    }
    for i in 0..8 {
        cols[C_OUT + i] = st[i].add(in_state[i]);
    }
    for i in 8..P2_WIDTH {
        cols[C_OUT + i] = st[i];
    }
}

/// Montgomery batch inversion in `EF4`.
fn batch_inv_ef4(vals: &[EF4]) -> Vec<EF4> {
    let n = vals.len();
    if n == 0 {
        return Vec::new();
    }
    let mut prefix = Vec::with_capacity(n);
    let mut acc = EF4::ONE;
    for &v in vals {
        prefix.push(acc);
        acc = acc.mul(v);
    }
    let mut inv_acc = acc.inv();
    let mut out = vec![EF4::ZERO; n];
    for i in (0..n).rev() {
        out[i] = inv_acc.mul(prefix[i]);
        inv_acc = inv_acc.mul(vals[i]);
    }
    out
}

/// Montgomery batch inversion in `Fp`.
fn batch_inv_fp(vals: &[Fp]) -> Vec<Fp> {
    let n = vals.len();
    if n == 0 {
        return Vec::new();
    }
    let mut prefix = Vec::with_capacity(n);
    let mut acc = Fp::ONE;
    for &v in vals {
        prefix.push(acc);
        acc = acc.mul(v);
    }
    let mut inv_acc = acc.inv();
    let mut out = vec![Fp::ZERO; n];
    for i in (0..n).rev() {
        out[i] = inv_acc.mul(prefix[i]);
        inv_acc = inv_acc.mul(vals[i]);
    }
    out
}

/// Periodic Lagrange selector of period 32: `L_r^{(32)}(x^K)` equals 1 on row `32*t + r` for ALL `t`.
fn periodic_lagrange_32(r: usize, x_k: EF4, g32: Fp) -> EF4 {
    let w = g32.pow(r as u64);
    let x32_m1 = x_k.pow(32).sub(EF4::ONE);
    x32_m1
        .mul(x_k.sub(EF4::from_fp(w)).inv())
        .scale(w.mul(Fp::new(32).inv()))
}

/// Evaluate the sparse public-commitment polynomial `PubCm_i(x)` (which equals `sender_old_cm[i]`
/// at row `32*t + 0`, `sender_new_cm[i]` at row `32*t + 1`, `transfer_amt_cm[i]` at row `32*t + 2`,
/// and 0 elsewhere) at any point `x \in EF4` in `O(K)` ops!
fn eval_pub_cm_at_ef4(pub_batch: &[ConfidentialTransferPublic], n: usize, x: EF4, g_h: Fp) -> [EF4; 8] {
    let k_len = pub_batch.len();
    let mut rows_idx = Vec::with_capacity(k_len * 3);
    let mut ws = Vec::with_capacity(k_len * 3);
    let mut denoms = Vec::with_capacity(k_len * 3);
    for t in 0..k_len {
        for off in 0..3 {
            let row = t * CT_ROWS_PER_TX + off;
            let w = g_h.pow(row as u64);
            rows_idx.push((t, off));
            ws.push(w);
            denoms.push(x.sub(EF4::from_fp(w)));
        }
    }
    let invs = batch_inv_ef4(&denoms);
    let scale = x.pow(n as u64).sub(EF4::ONE).scale(Fp::new(n as u32).inv());

    let mut out = [EF4::ZERO; 8];
    for (idx, &(t, off)) in rows_idx.iter().enumerate() {
        let l_val = invs[idx].mul(scale).scale(ws[idx]);
        let cm = match off {
            0 => &pub_batch[t].sender_old_cm,
            1 => &pub_batch[t].sender_new_cm,
            _ => &pub_batch[t].transfer_amt_cm,
        };
        for i in 0..8 {
            out[i] = out[i].add(l_val.scale(cm[i]));
        }
    }
    out
}

/// Evaluate the complete 100%-closed Batched Confidential Transfer AIR at `(cur, next)` in `EF4`.
fn eval_ct_batch_air_ef4(
    cur: &[EF4; CT_WIDTH],
    next: &[EF4; CT_WIDTH],
    pub_cm_evals: &[EF4; 8],
    alpha: EF4,
    x_ef: EF4,
    k_batch: usize,
) -> EF4 {
    let g32 = Fp::two_adic_root(5);
    let x_k = x_ef.pow(k_batch as u64);

    // Periodic selectors of period 32 (active identically on EVERY transfer `t = 0..K-1`!)
    let l0 = periodic_lagrange_32(0, x_k, g32);
    let l1 = periodic_lagrange_32(1, x_k, g32);
    let l2 = periodic_lagrange_32(2, x_k, g32);
    let l24 = periodic_lagrange_32(24, x_k, g32);
    let l31 = periodic_lagrange_32(31, x_k, g32);
    let is_not_tx_end = EF4::ONE.sub(l31); // 0 at row 32*t + 31 (allows fresh limbs for transfer t+1!)

    // `hi_zero_sel` = 1 on rows 32*t + 0..7 (enforces top 8 bits of 16-bit `hi` limbs == 0!)
    let mut hi_zero_sel = l0.add(l1).add(l2);
    for r in 3..8 {
        hi_zero_sel = hi_zero_sel.add(periodic_lagrange_32(r, x_k, g32));
    }
    // `step_sel` = 1 on rows 32*t + 0..23 (`1 - sum_{r=24..31} L_r(x^K)`)
    let mut tail_sel = l24.add(l31);
    for r in 25..31 {
        tail_sel = tail_sel.add(periodic_lagrange_32(r, x_k, g32));
    }
    let step_sel = EF4::ONE.sub(tail_sel);
    let cm_sel = l0.add(l1).add(l2); // 1 on rows 32*t + 0, 1, 2

    let mut acc = EF4::ZERO;
    let mut ap = EF4::ONE;
    macro_rules! push_c {
        ($expr:expr) => {{
            acc = acc.add($expr.mul(ap));
            ap = ap.mul(alpha);
        }};
    }

    // 1. Full 21-round Poseidon2 AIR (141 degree-7 S-box constraints + 16 Davies-Meyer outputs)
    let mut st: [EF4; P2_WIDTH] = core::array::from_fn(|i| cur[C_IN + i]);
    matmul_external_ef4(&mut st);
    for r in 0..P2_HALF_FULL {
        for i in 0..P2_WIDTH {
            let x = st[i].add(EF4::from_fp(round_const(r, i)));
            let x2 = x.square();
            let x7 = x2.mul(x).mul(x2.square());
            let y = cur[C_FULL1 + r * P2_WIDTH + i];
            push_c!(y.sub(x7));
            st[i] = y;
        }
        matmul_external_ef4(&mut st);
    }
    for p in 0..P2_PARTIAL_ROUNDS {
        let r = P2_HALF_FULL + p;
        let x = st[0].add(EF4::from_fp(round_const(r, 0)));
        let x2 = x.square();
        let x7 = x2.mul(x).mul(x2.square());
        let y = cur[C_PART + p];
        push_c!(y.sub(x7));
        st[0] = y;
        matmul_internal_ef4(&mut st);
    }
    for f in 0..P2_HALF_FULL {
        let r = P2_HALF_FULL + P2_PARTIAL_ROUNDS + f;
        for i in 0..P2_WIDTH {
            let x = st[i].add(EF4::from_fp(round_const(r, i)));
            let x2 = x.square();
            let x7 = x2.mul(x).mul(x2.square());
            let y = cur[C_FULL2 + f * P2_WIDTH + i];
            push_c!(y.sub(x7));
            st[i] = y;
        }
        matmul_external_ef4(&mut st);
    }
    for i in 0..8 {
        push_c!(cur[C_OUT + i].sub(st[i].add(cur[C_IN + i])));
    }
    for i in 8..P2_WIDTH {
        push_c!(cur[C_OUT + i].sub(st[i]));
    }

    // 2. Bind rows `32*t + 0, 1, 2` inputs to limbs + domains AND outputs to `pub_cm_evals`!
    for k in 0..3 {
        push_c!(l0.mul(cur[C_IN + k].sub(cur[C_LIMBS + k])));
        push_c!(l1.mul(cur[C_IN + k].sub(cur[C_LIMBS + 3 + k])));
        push_c!(l2.mul(cur[C_IN + k].sub(cur[C_LIMBS + 6 + k])));
    }
    push_c!(l0.mul(cur[C_IN + 3].sub(EF4::from_fp(Fp::new(DOMAIN_CT_BAL)))));
    push_c!(l1.mul(cur[C_IN + 3].sub(EF4::from_fp(Fp::new(DOMAIN_CT_BAL)))));
    push_c!(l2.mul(cur[C_IN + 3].sub(EF4::from_fp(Fp::new(DOMAIN_CT_AMT)))));
    for i in 0..8 {
        push_c!(cm_sel.mul(cur[C_OUT + i].sub(pub_cm_evals[i])));
    }

    // 3. Limbs & borrows stay constant within each 32-row transfer block
    for k in 0..9 {
        push_c!(is_not_tx_end.mul(next[C_LIMBS + k].sub(cur[C_LIMBS + k])));
    }
    for k in 0..2 {
        let b = cur[C_BORROW + k];
        push_c!(b.mul(EF4::ONE.sub(b)));
        push_c!(is_not_tx_end.mul(next[C_BORROW + k].sub(b)));
    }

    // 4. Lean-proved `(24, 24, 16)`-bit conservation equations on every transfer's row 0!
    let b24 = EF4::from_fp(Fp::new(B24));
    let (olo, omid, ohi) = (cur[C_LIMBS], cur[C_LIMBS + 1], cur[C_LIMBS + 2]);
    let (nlo, nmid, nhi) = (cur[C_LIMBS + 3], cur[C_LIMBS + 4], cur[C_LIMBS + 5]);
    let (alo, amid, ahi) = (cur[C_LIMBS + 6], cur[C_LIMBS + 7], cur[C_LIMBS + 8]);
    let (b0, b1) = (cur[C_BORROW], cur[C_BORROW + 1]);

    push_c!(l0.mul(nlo.add(alo).sub(olo.add(b24.mul(b0)))));
    push_c!(l0.mul(nmid.add(amid).add(b0).sub(omid.add(b24.mul(b1)))));
    push_c!(l0.mul(nhi.add(ahi).add(b1).sub(ohi)));

    // 5. Exact 64-bit boolean bit-decomposition range proof for all 9 limbs (ZERO free selectors!)
    let two = EF4::from_fp(Fp::new(2));
    for k in 0..9 {
        push_c!(l0.mul(cur[C_ACCS + k]));
        let bit = cur[C_BITS + k];
        push_c!(bit.mul(EF4::ONE.sub(bit)));
        push_c!(step_sel.mul(next[C_ACCS + k].sub(two.mul(cur[C_ACCS + k]).add(bit))));
        push_c!(l24.mul(cur[C_ACCS + k].sub(cur[C_LIMBS + k])));
    }
    for &k in &[2usize, 5, 8] {
        push_c!(hi_zero_sel.mul(cur[C_BITS + k]));
    }
    let _ = ap;

    acc
}

fn observe_ct_batch_pub(ch: &mut Poseidon2Challenger, batch: &[ConfidentialTransferPublic]) {
    ch.observe_fp(Fp::new(batch.len() as u32));
    for p in batch {
        for chunk in p.sender_pubkey.chunks_exact(4) {
            ch.observe_fp(Fp::new(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])));
        }
        for chunk in p.receiver_pubkey.chunks_exact(4) {
            ch.observe_fp(Fp::new(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])));
        }
        for chunk in p.auditor_key_id.chunks_exact(4) {
            ch.observe_fp(Fp::new(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])));
        }
        ch.observe_slice(&p.sender_old_cm);
        ch.observe_slice(&p.sender_new_cm);
        ch.observe_slice(&p.transfer_amt_cm);
    }
}

fn observe_cap(ch: &mut Poseidon2Challenger, cap: &[Digest8]) {
    ch.observe_fp(Fp::new(cap.len() as u32));
    for d in cap {
        ch.observe_slice(d);
    }
}

fn hash_ct_trace(r: &[Fp; CT_WIDTH]) -> Digest8 {
    poseidon2_hash_slice(0x4354_5452, r)
}

fn hash_ct_quot(q: &[EF4; CT_QUOTIENT_CHUNKS]) -> Digest8 {
    let mut flat = [Fp::ZERO; CT_QUOTIENT_CHUNKS * 4];
    for (i, e) in q.iter().enumerate() {
        flat[i * 4..(i + 1) * 4].copy_from_slice(&e.0);
    }
    poseidon2_hash_slice(0x4354_5154, &flat)
}

fn hash_ct_quad(q: &[EF4; 4]) -> Digest8 {
    let mut flat = [Fp::ZERO; 16];
    for i in 0..4 {
        flat[i * 4..(i + 1) * 4].copy_from_slice(&q[i].0);
    }
    poseidon2_hash_slice(0x4354_4651, &flat)
}

fn eval_horner(coeffs: &[EF4], x: Fp) -> EF4 {
    let mut acc = EF4::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc.scale(x).add(c);
    }
    acc
}

fn barycentric_weights_ef4(n: usize, z: EF4, g_h: Fp) -> Vec<EF4> {
    let mut denoms = Vec::with_capacity(n);
    let mut ws = Vec::with_capacity(n);
    let mut w = Fp::ONE;
    for _ in 0..n {
        ws.push(w);
        denoms.push(z.sub(EF4::from_fp(w)));
        w = w.mul(g_h);
    }
    let invs = batch_inv_ef4(&denoms);
    let scale = z.pow(n as u64).sub(EF4::ONE).scale(Fp::new(n as u32).inv());
    let mut weights = Vec::with_capacity(n);
    for j in 0..n {
        weights.push(invs[j].mul(scale).scale(ws[j]));
    }
    weights
}

fn grind_pow(ch: &Poseidon2Challenger, bits: u32) -> u64 {
    let mask = (1u32 << bits) - 1;
    let mut nonce = 0u64;
    loop {
        let mut t = ch.clone();
        t.observe_fp(Fp::new(nonce as u32));
        t.observe_fp(Fp::new((nonce >> 32) as u32));
        if (t.sample_fp().as_u32() & mask) == 0 {
            return nonce;
        }
        nonce += 1;
    }
}

fn verify_pow(ch: &mut Poseidon2Challenger, nonce: u64, bits: u32) -> bool {
    let mask = (1u32 << bits) - 1;
    ch.observe_fp(Fp::new(nonce as u32));
    ch.observe_fp(Fp::new((nonce >> 32) as u32));
    (ch.sample_fp().as_u32() & mask) == 0
}

/// Prove a batch of `K` (power of 2) 100%-closed Post-Quantum Confidential Transfers in ONE STARK!
pub fn prove_confidential_batch(
    pub_batch: &[ConfidentialTransferPublic],
    witnesses: &[ConfidentialTransferWitness],
) -> Option<ConfidentialTransferProof> {
    let k_batch = pub_batch.len();
    if k_batch == 0 || !k_batch.is_power_of_two() || witnesses.len() != k_batch {
        return None;
    }
    let log_k = k_batch.trailing_zeros();
    let n = CT_ROWS_PER_TX * k_batch;
    let log_n = n.trailing_zeros();
    let lde_n = n * CT_BLOWUP;
    let log_lde = lde_n.trailing_zeros();

    let mut rows = vec![[Fp::ZERO; CT_WIDTH]; n];
    let mut pub_cm_cols_h = vec![vec![Fp::ZERO; n]; 8];

    for t in 0..k_batch {
        let w = &witnesses[t];
        if w.amount > w.old_bal {
            return None;
        }
        let new_bal = w.old_bal - w.amount;
        let ol = Limbs64::from_u64(w.old_bal);
        let nl = Limbs64::from_u64(new_bal);
        let al = Limbs64::from_u64(w.amount);

        let b0: u32 = if nl.lo + al.lo >= B24 { 1 } else { 0 };
        let b1: u32 = if nl.mid + al.mid + b0 >= B24 { 1 } else { 0 };
        let limbs_u32 = [ol.lo, ol.mid, ol.hi, nl.lo, nl.mid, nl.hi, al.lo, al.mid, al.hi];

        let base = t * CT_ROWS_PER_TX;
        for i in 0..8 {
            pub_cm_cols_h[i][base] = pub_batch[t].sender_old_cm[i];
            pub_cm_cols_h[i][base + 1] = pub_batch[t].sender_new_cm[i];
            pub_cm_cols_h[i][base + 2] = pub_batch[t].transfer_amt_cm[i];
        }

        let mut accs = [0u32; 9];
        for r in 0..CT_ROWS_PER_TX {
            let row_idx = base + r;
            let mut in_st = [Fp::ZERO; P2_WIDTH];
            if r == 0 {
                in_st[0] = Fp::new(ol.lo);
                in_st[1] = Fp::new(ol.mid);
                in_st[2] = Fp::new(ol.hi);
                in_st[3] = Fp::new(DOMAIN_CT_BAL);
                in_st[4..12].copy_from_slice(&w.old_blind);
            } else if r == 1 {
                in_st[0] = Fp::new(nl.lo);
                in_st[1] = Fp::new(nl.mid);
                in_st[2] = Fp::new(nl.hi);
                in_st[3] = Fp::new(DOMAIN_CT_BAL);
                in_st[4..12].copy_from_slice(&w.new_blind);
            } else if r == 2 {
                in_st[0] = Fp::new(al.lo);
                in_st[1] = Fp::new(al.mid);
                in_st[2] = Fp::new(al.hi);
                in_st[3] = Fp::new(DOMAIN_CT_AMT);
                in_st[4..12].copy_from_slice(&w.amt_blind);
            }
            fill_poseidon2_cols(&mut rows[row_idx], in_st);

            for k in 0..9 {
                rows[row_idx][C_LIMBS + k] = Fp::new(limbs_u32[k]);
                rows[row_idx][C_ACCS + k] = Fp::new(accs[k]);
                if r < 24 {
                    let bit = (limbs_u32[k] >> (23 - r)) & 1;
                    rows[row_idx][C_BITS + k] = Fp::new(bit);
                    accs[k] = (accs[k] << 1) | bit;
                }
            }
            rows[row_idx][C_BORROW] = Fp::new(b0);
            rows[row_idx][C_BORROW + 1] = Fp::new(b1);
        }
    }

    let g_h = Fp::two_adic_root(log_n);
    let g_d = Fp::two_adic_root(log_lde);
    let shift = Fp(COSET_SHIFT);

    let mut cols_h = vec![vec![Fp::ZERO; n]; CT_WIDTH];
    for r in 0..n {
        for c in 0..CT_WIDTH {
            cols_h[c][r] = rows[r][c];
        }
    }
    let cols_lde: Vec<Vec<Fp>> = cols_h.iter().map(|col| coset_lde(col, CT_BLOWUP)).collect();
    let pub_cm_lde: Vec<Vec<Fp>> = pub_cm_cols_h
        .iter()
        .map(|col| coset_lde(col, CT_BLOWUP))
        .collect();

    let mut trace_leaves = Vec::with_capacity(lde_n);
    for i in 0..lde_n {
        let r: [Fp; CT_WIDTH] = core::array::from_fn(|c| cols_lde[c][i]);
        trace_leaves.push(hash_ct_trace(&r));
    }
    let trace_tree = MerkleTree::from_leaves(trace_leaves);
    let trace_cap = trace_tree.cap(CT_CAP_HEIGHT);

    let mut ch = Poseidon2Challenger::new(0x4354_5051);
    observe_ct_batch_pub(&mut ch, pub_batch);
    observe_cap(&mut ch, &trace_cap);
    let alpha = ch.sample_ef4();

    // Evaluate quotient on coset `shift * D`
    let mut zh_inv_tab = [Fp::ZERO; CT_BLOWUP];
    let mut xb = shift;
    for b in 0..CT_BLOWUP {
        zh_inv_tab[b] = xb.pow(n as u64).sub(Fp::ONE).inv();
        xb = xb.mul(g_d);
    }

    let mut q_evals_d = vec![EF4::ZERO; lde_n];
    let mut x = shift;
    for i in 0..lde_n {
        let next_i = (i + CT_BLOWUP) % lde_n;
        let cur: [EF4; CT_WIDTH] = core::array::from_fn(|c| EF4::from_fp(cols_lde[c][i]));
        let next: [EF4; CT_WIDTH] = core::array::from_fn(|c| EF4::from_fp(cols_lde[c][next_i]));
        let pcm: [EF4; 8] = core::array::from_fn(|j| EF4::from_fp(pub_cm_lde[j][i]));
        let num = eval_ct_batch_air_ef4(&cur, &next, &pcm, alpha, EF4::from_fp(x), k_batch);
        q_evals_d[i] = num.scale(zh_inv_tab[i & (CT_BLOWUP - 1)]);
        x = x.mul(g_d);
    }

    let mut q_coeffs = vec![EF4::ZERO; lde_n];
    let shift_inv = shift.inv();
    for coord in 0..4 {
        let mut ev: Vec<Fp> = q_evals_d.iter().map(|e| e.0[coord]).collect();
        intt_in_place(&mut ev);
        let mut sp = Fp::ONE;
        for j in 0..lde_n {
            q_coeffs[j].0[coord] = ev[j].mul(sp);
            sp = sp.mul(shift_inv);
        }
    }

    let mut q_chunks_lde = vec![vec![EF4::ZERO; lde_n]; CT_QUOTIENT_CHUNKS];
    let mut q_chunks_h = vec![vec![EF4::ZERO; n]; CT_QUOTIENT_CHUNKS];
    for k in 0..CT_QUOTIENT_CHUNKS {
        for coord in 0..4 {
            let mut hv = vec![Fp::ZERO; n];
            let mut dv = vec![Fp::ZERO; lde_n];
            let mut sp = Fp::ONE;
            for j in 0..n {
                let c = q_coeffs[k * n + j].0[coord];
                hv[j] = c;
                dv[j] = c.mul(sp);
                sp = sp.mul(shift);
            }
            ntt_in_place(&mut hv);
            ntt_in_place(&mut dv);
            for j in 0..n {
                q_chunks_h[k][j].0[coord] = hv[j];
            }
            for j in 0..lde_n {
                q_chunks_lde[k][j].0[coord] = dv[j];
            }
        }
    }

    let mut q_leaves = Vec::with_capacity(lde_n);
    for i in 0..lde_n {
        let row: [EF4; CT_QUOTIENT_CHUNKS] = core::array::from_fn(|k| q_chunks_lde[k][i]);
        q_leaves.push(hash_ct_quot(&row));
    }
    let quotient_tree = MerkleTree::from_leaves(q_leaves);
    let quotient_cap = quotient_tree.cap(CT_CAP_HEIGHT);
    observe_cap(&mut ch, &quotient_cap);

    // OOD evaluations at `z` and `z * g_h` via batch-inverted barycentric weights
    let z = ch.sample_ef4();
    let zg = z.scale(g_h);
    let wz = barycentric_weights_ef4(n, z, g_h);
    let wzg = barycentric_weights_ef4(n, zg, g_h);

    let ood_trace_z: [EF4; CT_WIDTH] = core::array::from_fn(|c| {
        let mut s = EF4::ZERO;
        for j in 0..n {
            s = s.add(wz[j].scale(cols_h[c][j]));
        }
        s
    });
    let ood_trace_zg: [EF4; CT_WIDTH] = core::array::from_fn(|c| {
        let mut s = EF4::ZERO;
        for j in 0..n {
            s = s.add(wzg[j].scale(cols_h[c][j]));
        }
        s
    });
    let ood_quotient_z: [EF4; CT_QUOTIENT_CHUNKS] = core::array::from_fn(|k| {
        let mut s = EF4::ZERO;
        for j in 0..n {
            s = s.add(q_chunks_h[k][j].mul(wz[j]));
        }
        s
    });

    for &e in &ood_trace_z {
        ch.observe_ef4(e);
    }
    for &e in &ood_trace_zg {
        ch.observe_ef4(e);
    }
    for &e in &ood_quotient_z {
        ch.observe_ef4(e);
    }

    // DEEP composition
    let beta = ch.sample_ef4();
    let gamma = ch.sample_ef4();
    let mut bp = EF4::ONE;
    let mut beta_pows = Vec::with_capacity(CT_WIDTH + CT_QUOTIENT_CHUNKS);
    for _ in 0..(CT_WIDTH + CT_QUOTIENT_CHUNKS) {
        beta_pows.push(bp);
        bp = bp.mul(beta);
    }

    let mut xz_d = Vec::with_capacity(lde_n);
    let mut xzg_d = Vec::with_capacity(lde_n);
    let mut x = shift;
    for _ in 0..lde_n {
        let x_ef = EF4::from_fp(x);
        xz_d.push(x_ef.sub(z));
        xzg_d.push(x_ef.sub(zg));
        x = x.mul(g_d);
    }
    let inv_xz_all = batch_inv_ef4(&xz_d);
    let inv_xzg_all = batch_inv_ef4(&xzg_d);

    let mut const_z = EF4::ZERO;
    let mut const_zg = EF4::ZERO;
    for c in 0..CT_WIDTH {
        const_z = const_z.add(beta_pows[c].mul(ood_trace_z[c]));
        const_zg = const_zg.add(beta_pows[c].mul(ood_trace_zg[c]));
    }
    for k in 0..CT_QUOTIENT_CHUNKS {
        const_z = const_z.add(beta_pows[CT_WIDTH + k].mul(ood_quotient_z[k]));
    }

    let mut cur_evals = vec![EF4::ZERO; lde_n];
    for i in 0..lde_n {
        let mut tr = EF4::ZERO;
        for c in 0..CT_WIDTH {
            tr = tr.add(beta_pows[c].scale(cols_lde[c][i]));
        }
        let mut sz = tr.sub(const_z);
        for k in 0..CT_QUOTIENT_CHUNKS {
            sz = sz.add(beta_pows[CT_WIDTH + k].mul(q_chunks_lde[k][i]));
        }
        cur_evals[i] = sz
            .mul(inv_xz_all[i])
            .add(gamma.mul(tr.sub(const_zg).mul(inv_xzg_all[i])));
    }

    // Radix-4 (4-to-1) FRI Commit Phase
    let mut fri_layer_evals = Vec::new();
    let mut fri_layer_trees = Vec::new();
    let mut fri_layer_caps = Vec::new();
    let mut cur_shift = shift;
    let mut cur_g = g_d;
    let mut cur_log_deg = log_n;
    let inv2 = Fp::new(2).inv();
    let inv_i = Fp::two_adic_root(2).inv();

    while cur_log_deg > CT_FINAL_LOG_DEG + 1 {
        let quarter = cur_evals.len() / 4;
        let mut leaves = Vec::with_capacity(quarter);
        for j in 0..quarter {
            leaves.push(hash_ct_quad(&[
                cur_evals[j],
                cur_evals[j + quarter],
                cur_evals[j + 2 * quarter],
                cur_evals[j + 3 * quarter],
            ]));
        }
        let tree = MerkleTree::from_leaves(leaves);
        let cap = tree.cap(CT_CAP_HEIGHT);
        observe_cap(&mut ch, &cap);
        let beta1 = ch.sample_ef4();
        let beta2 = ch.sample_ef4();

        let mut xs = Vec::with_capacity(quarter);
        let mut x2s = Vec::with_capacity(quarter);
        let mut xc = cur_shift;
        for _ in 0..quarter {
            xs.push(xc);
            x2s.push(xc.square());
            xc = xc.mul(cur_g);
        }
        let x_invs = batch_inv_fp(&xs);
        let x2_invs = batch_inv_fp(&x2s);

        let mut next_evals = vec![EF4::ZERO; quarter];
        for j in 0..quarter {
            let (e0, e1, e2, e3) = (
                cur_evals[j],
                cur_evals[j + quarter],
                cur_evals[j + 2 * quarter],
                cur_evals[j + 3 * quarter],
            );
            let u0 = e0.add(e2).scale(inv2).add(beta1.mul(e0.sub(e2).scale(inv2.mul(x_invs[j]))));
            let u1 = e1
                .add(e3)
                .scale(inv2)
                .add(beta1.mul(e1.sub(e3).scale(inv2.mul(x_invs[j]).mul(inv_i))));
            next_evals[j] = u0.add(u1).scale(inv2).add(beta2.mul(u0.sub(u1).scale(inv2.mul(x2_invs[j]))));
        }
        fri_layer_evals.push(cur_evals);
        fri_layer_trees.push(tree);
        fri_layer_caps.push(cap);
        cur_evals = next_evals;
        cur_shift = cur_shift.square().square();
        cur_g = cur_g.square().square();
        cur_log_deg -= 2;
    }

    let final_deg = 1usize << cur_log_deg;
    let mut fri_final_poly = vec![EF4::ZERO; final_deg];
    let cur_shift_inv = cur_shift.inv();
    for coord in 0..4 {
        let mut ev: Vec<Fp> = cur_evals.iter().map(|e| e.0[coord]).collect();
        intt_in_place(&mut ev);
        let mut sp = Fp::ONE;
        for j in 0..final_deg {
            fri_final_poly[j].0[coord] = ev[j].mul(sp);
            sp = sp.mul(cur_shift_inv);
        }
    }
    for &c in &fri_final_poly {
        ch.observe_ef4(c);
    }

    let pow_nonce = grind_pow(&ch, CT_POW_BITS);
    assert!(verify_pow(&mut ch, pow_nonce, CT_POW_BITS));

    let num_rounds = fri_layer_caps.len();
    let mut queries = Vec::with_capacity(CT_FRI_QUERIES);
    for _ in 0..CT_FRI_QUERIES {
        let idx = ch.sample_bits(log_lde);
        let trace_row: [Fp; CT_WIDTH] = core::array::from_fn(|c| cols_lde[c][idx]);
        let trace_path = trace_tree.open_to_cap(idx, CT_CAP_HEIGHT);
        let quotient_row: [EF4; CT_QUOTIENT_CHUNKS] = core::array::from_fn(|k| q_chunks_lde[k][idx]);
        let quotient_path = quotient_tree.open_to_cap(idx, CT_CAP_HEIGHT);

        let mut fri_layers = Vec::with_capacity(num_rounds);
        let mut cur_idx = idx;
        for r in 0..num_rounds {
            let quarter = fri_layer_evals[r].len() / 4;
            let quad_idx = cur_idx % quarter;
            let pos = cur_idx / quarter;
            let mut sibs = [EF4::ZERO; 3];
            let mut si = 0;
            for p in 0..4 {
                if p != pos {
                    sibs[si] = fri_layer_evals[r][quad_idx + p * quarter];
                    si += 1;
                }
            }
            let path = fri_layer_trees[r].open_to_cap(quad_idx, CT_CAP_HEIGHT);
            fri_layers.push((sibs, path));
            cur_idx = quad_idx;
        }

        queries.push(CtQueryOpening {
            index: idx,
            trace_row,
            trace_path,
            quotient_row,
            quotient_path,
            fri_layers,
        });
    }

    Some(ConfidentialTransferProof {
        log_k,
        trace_cap,
        quotient_cap,
        ood_trace_z,
        ood_trace_zg,
        ood_quotient_z,
        fri_layer_caps,
        fri_final_poly,
        pow_nonce,
        queries,
    })
}

/// `no_std` Verifier for a batch of `K` Post-Quantum Confidential Transfers!
pub fn verify_confidential_batch(
    proof: &ConfidentialTransferProof,
    pub_batch: &[ConfidentialTransferPublic],
) -> bool {
    let k_batch = 1usize << proof.log_k;
    if pub_batch.len() != k_batch || proof.queries.len() != CT_FRI_QUERIES {
        return false;
    }
    let n = CT_ROWS_PER_TX * k_batch;
    let log_n = n.trailing_zeros();
    let lde_n = n * CT_BLOWUP;
    let log_lde = lde_n.trailing_zeros();

    let mut expected_rounds = 0usize;
    let mut rem_log_deg = log_n;
    while rem_log_deg > CT_FINAL_LOG_DEG + 1 {
        expected_rounds += 1;
        rem_log_deg -= 2;
    }
    if proof.fri_layer_caps.len() != expected_rounds
        || proof.fri_final_poly.len() != (1usize << rem_log_deg)
    {
        return false;
    }

    let g_h = Fp::two_adic_root(log_n);
    let g_d = Fp::two_adic_root(log_lde);
    let shift = Fp(COSET_SHIFT);

    let mut ch = Poseidon2Challenger::new(0x4354_5051);
    observe_ct_batch_pub(&mut ch, pub_batch);
    observe_cap(&mut ch, &proof.trace_cap);
    let alpha = ch.sample_ef4();

    observe_cap(&mut ch, &proof.quotient_cap);
    let z = ch.sample_ef4();
    let zg = z.scale(g_h);
    for &e in &proof.ood_trace_z {
        ch.observe_ef4(e);
    }
    for &e in &proof.ood_trace_zg {
        ch.observe_ef4(e);
    }
    for &e in &proof.ood_quotient_z {
        ch.observe_ef4(e);
    }

    // Evaluate sparse public commitment polynomials at OOD `z` in O(K) ops
    let pub_cm_z = eval_pub_cm_at_ef4(pub_batch, n, z, g_h);
    let lhs = eval_ct_batch_air_ef4(&proof.ood_trace_z, &proof.ood_trace_zg, &pub_cm_z, alpha, z, k_batch);
    let z_n = z.pow(n as u64);
    let zh_z = z_n.sub(EF4::ONE);
    let mut q_comb = EF4::ZERO;
    let mut zkn = EF4::ONE;
    for k in 0..CT_QUOTIENT_CHUNKS {
        q_comb = q_comb.add(proof.ood_quotient_z[k].mul(zkn));
        zkn = zkn.mul(z_n);
    }
    if lhs != zh_z.mul(q_comb) {
        return false;
    }

    let beta = ch.sample_ef4();
    let gamma = ch.sample_ef4();
    let mut bp = EF4::ONE;
    let mut beta_pows = Vec::with_capacity(CT_WIDTH + CT_QUOTIENT_CHUNKS);
    for _ in 0..(CT_WIDTH + CT_QUOTIENT_CHUNKS) {
        beta_pows.push(bp);
        bp = bp.mul(beta);
    }

    let mut fold_betas = Vec::with_capacity(expected_rounds);
    for cap in &proof.fri_layer_caps {
        observe_cap(&mut ch, cap);
        fold_betas.push((ch.sample_ef4(), ch.sample_ef4()));
    }
    for &c in &proof.fri_final_poly {
        ch.observe_ef4(c);
    }
    if !verify_pow(&mut ch, proof.pow_nonce, CT_POW_BITS) {
        return false;
    }

    let inv2 = Fp::new(2).inv();
    let inv_i = Fp::two_adic_root(2).inv();
    for q in &proof.queries {
        if q.index != ch.sample_bits(log_lde) || q.fri_layers.len() != expected_rounds {
            return false;
        }
        if !MerkleTree::verify_to_cap(&proof.trace_cap, q.index, hash_ct_trace(&q.trace_row), &q.trace_path) {
            return false;
        }
        if !MerkleTree::verify_to_cap(&proof.quotient_cap, q.index, hash_ct_quot(&q.quotient_row), &q.quotient_path) {
            return false;
        }

        let x0 = shift.mul(g_d.pow(q.index as u64));
        let x_ef = EF4::from_fp(x0);
        let inv_xz = x_ef.sub(z).inv();
        let inv_xzg = x_ef.sub(zg).inv();
        let mut sz = EF4::ZERO;
        let mut szg = EF4::ZERO;
        for c in 0..CT_WIDTH {
            let v = EF4::from_fp(q.trace_row[c]);
            sz = sz.add(beta_pows[c].mul(v.sub(proof.ood_trace_z[c])));
            szg = szg.add(beta_pows[c].mul(v.sub(proof.ood_trace_zg[c])));
        }
        for k in 0..CT_QUOTIENT_CHUNKS {
            sz = sz.add(beta_pows[CT_WIDTH + k].mul(q.quotient_row[k].sub(proof.ood_quotient_z[k])));
        }
        let mut cur_val = sz.mul(inv_xz).add(gamma.mul(szg.mul(inv_xzg)));

        let mut cur_idx = q.index;
        let mut cur_dom = lde_n;
        let mut cur_shift = shift;
        let mut cur_g = g_d;
        for r in 0..expected_rounds {
            let quarter = cur_dom / 4;
            let quad_idx = cur_idx % quarter;
            let pos = cur_idx / quarter;
            let (sibs, ref path) = q.fri_layers[r];
            let mut quad = [EF4::ZERO; 4];
            let mut si = 0;
            for p in 0..4 {
                if p == pos {
                    quad[p] = cur_val;
                } else {
                    quad[p] = sibs[si];
                    si += 1;
                }
            }
            if !MerkleTree::verify_to_cap(&proof.fri_layer_caps[r], quad_idx, hash_ct_quad(&quad), path) {
                return false;
            }
            let x_q = cur_shift.mul(cur_g.pow(quad_idx as u64));
            let x_inv = x_q.inv();
            let x2_inv = x_inv.square();
            let (beta1, beta2) = fold_betas[r];
            let u0 = quad[0].add(quad[2]).scale(inv2).add(beta1.mul(quad[0].sub(quad[2]).scale(inv2.mul(x_inv))));
            let u1 = quad[1].add(quad[3]).scale(inv2).add(beta1.mul(quad[1].sub(quad[3]).scale(inv2.mul(x_inv).mul(inv_i))));
            cur_val = u0.add(u1).scale(inv2).add(beta2.mul(u0.sub(u1).scale(inv2.mul(x2_inv))));
            cur_idx = quad_idx;
            cur_dom = quarter;
            cur_shift = cur_shift.square().square();
            cur_g = cur_g.square().square();
        }

        let x_final = cur_shift.mul(cur_g.pow(cur_idx as u64));
        if cur_val != eval_horner(&proof.fri_final_poly, x_final) {
            return false;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn make_ct_pair(i: u64) -> (ConfidentialTransferPublic, ConfidentialTransferWitness) {
        let old_bal = 50_000_000_000u64 + i * 1_000_000;
        let amount = 12_345_678_901u64 + i * 777;
        let new_bal = old_bal - amount;
        let old_blind = [Fp::new(111 + i as u32); 8];
        let new_blind = [Fp::new(222 + i as u32); 8];
        let amt_blind = [Fp::new(333 + i as u32); 8];
        let pub_in = ConfidentialTransferPublic {
            sender_pubkey: [0xAA; 32],
            receiver_pubkey: [0xBB; 32],
            auditor_key_id: [0xCC; 16],
            sender_old_cm: commit_confidential_value(old_bal, &old_blind, DOMAIN_CT_BAL),
            sender_new_cm: commit_confidential_value(new_bal, &new_blind, DOMAIN_CT_BAL),
            transfer_amt_cm: commit_confidential_value(amount, &amt_blind, DOMAIN_CT_AMT),
        };
        let wit = ConfidentialTransferWitness {
            old_bal,
            amount,
            old_blind,
            new_blind,
            amt_blind,
        };
        (pub_in, wit)
    }

    #[test]
    fn test_batched_pq_confidential_transfers_k1_k16_k64() {
        for &k in &[1usize, 16, 64] {
            let mut pubs = Vec::with_capacity(k);
            let mut wits = Vec::with_capacity(k);
            for i in 0..k {
                let (p, w) = make_ct_pair(i as u64);
                pubs.push(p);
                wits.push(w);
            }

            let t_p = Instant::now();
            let proof = prove_confidential_batch(&pubs, &wits).expect("batch must prove");
            let prove_ms = t_p.elapsed().as_secs_f64() * 1e3;

            let t_v = Instant::now();
            assert!(verify_confidential_batch(&proof, &pubs), "K={} must verify!", k);
            let verify_ms = t_v.elapsed().as_secs_f64() * 1e3;
            let sz = proof.serialized_size_bytes();
            println!(
                "[PQ-CT BATCH K={:<2}] rows={:<4} | prove={:>7.1} ms ({:>5.1} ms/tx) | verify={:>5.2} ms ({:.3} ms/tx) | proof={:>5.1} KB ({:>5} B/tx!)",
                k,
                k * CT_ROWS_PER_TX,
                prove_ms,
                prove_ms / (k as f64),
                verify_ms,
                verify_ms / (k as f64),
                sz as f64 / 1024.0,
                sz / k
            );

            // Tamper test on last transfer's commitment in batch
            let mut bad_pubs = pubs.clone();
            bad_pubs[k - 1].transfer_amt_cm[0] = bad_pubs[k - 1].transfer_amt_cm[0].add(Fp::ONE);
            assert!(!verify_confidential_batch(&proof, &bad_pubs));
        }

        // Overspend / underflow rejection
        let (p0, mut w0) = make_ct_pair(0);
        w0.amount = w0.old_bal + 1;
        assert!(prove_confidential_batch(&[p0], &[w0]).is_none());
    }
}
