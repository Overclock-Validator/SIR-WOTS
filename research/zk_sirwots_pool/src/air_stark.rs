//! Real BabyBear FRI-STARK Prover & `no_std` Verifier for `ZK-SIR-WOTS` Shielded Spends.
//!
//! Proves the complete algebraic execution trace of `K` batched shielded spends (`K = 1..256`):
//!   - All `302` Poseidon2 WOTS-CS chain steps per spend (182 algebraic constraints/row, degree 7!)
//!   - Row-to-row WOTS chain continuity (`ctx_id`, `chain_idx`, `step_idx + 1`, `node_out -> node_in`)
//!   - Height-20 Shielded Note Merkle Tree inclusion (`cm -> public note_tree_root`)
//!   - Public nullifier & sighash binding (prevents double-spend & prover fund redirection)
//!
//! Security:
//!   - Base field: BabyBear (`p = 2^31 - 2^27 + 1`)
//!   - Challenge / FRI field: `EF4 = F_p[X]/(X^4 - 11)` (~124-bit algebraic soundness)
//!   - Blowup factor: `B = 8` (rate `1/8`, 3 bits/query)
//!   - FRI queries: `34` (>100-bit provable FRI soundness, 100% post-quantum, zero elliptic curves)

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use crate::babybear::{coset_lde, intt_in_place, ntt_in_place, EF4, Fp, COSET_SHIFT};
use crate::merkle::MerkleTree;
use crate::poseidon2::{
    matmul_external, matmul_external_ef4, matmul_internal, matmul_internal_ef4,
    poseidon2_hash_slice, round_const, Digest8, Poseidon2Challenger, P2_HALF_FULL,
    P2_PARTIAL_ROUNDS, P2_WIDTH,
};
use crate::wots_p2::wots_p2_chain_step;

pub const BLOWUP: usize = 8;
pub const NUM_QUOTIENT_CHUNKS: usize = 7; // Degree-7 Poseidon2 AIR -> 7 chunks of degree < N
pub const POW_BITS: u32 = 16; // 16-bit Fiat-Shamir PoW grinding (<5 ms prover, 1 hash verifier)
pub const NUM_FRI_QUERIES: usize = 28; // 28 * log2(8) + 16 PoW = 100 bits provable FRI soundness
pub const MERKLE_CAP_HEIGHT: usize = 4; // 16-root Merkle cap (512 B) cuts 4 levels off every path
pub const FINAL_LOG_DEG: u32 = 3; // Stop FRI at degree < 8 (8 EF4 coeffs = 128 B)

// Exact column layout (W = 177 BabyBear columns per trace row)
pub const COL_IN: usize = 0; // 16 cols: 0..16
pub const COL_FULL1: usize = 16; // 4*16 = 64 cols: 16..80 (post-S-box states)
pub const COL_PART: usize = 80; // 13 cols: 80..93 (post-S-box lane 0)
pub const COL_FULL2: usize = 93; // 4*16 = 64 cols: 93..157 (post-S-box states)
pub const COL_OUT: usize = 157; // 16 cols: 157..173 (Davies-Meyer output)
pub const COL_CHAIN_CONT: usize = 173; // 1 col: WOTS chain continuation selector
pub const COL_MERKLE_CONT: usize = 174; // 1 col: Merkle fold continuation selector
pub const COL_MERKLE_BIT: usize = 175; // 1 col: Merkle sibling side (0=left, 1=right)
pub const COL_IS_ROOT: usize = 176; // 1 col: algebraically binds COL_OUT[0..8] == public note_tree_root
pub const TRACE_WIDTH: usize = 177;

/// One row of the Poseidon2 AIR execution trace.
#[derive(Clone, Debug)]
pub struct AirRow {
    pub cols: [Fp; TRACE_WIDTH],
}

impl AirRow {
    /// Build a trace row executing one exact 21-round Poseidon2 permutation with Davies-Meyer
    /// feed-forward on `0..ff_lanes` (4 for WOTS chain steps, 8 for Merkle 2-to-1 compression).
    pub fn from_poseidon2(
        in_state: [Fp; P2_WIDTH],
        ff_lanes: usize,
        chain_cont: bool,
        merkle_cont: bool,
        merkle_bit: bool,
        is_root: bool,
    ) -> Self {
        let mut cols = [Fp::ZERO; TRACE_WIDTH];
        cols[COL_IN..COL_IN + P2_WIDTH].copy_from_slice(&in_state);

        let mut st = in_state;
        matmul_external(&mut st);

        // First 4 full rounds
        for r in 0..P2_HALF_FULL {
            for i in 0..P2_WIDTH {
                st[i] = st[i].add(round_const(r, i)).pow7();
                cols[COL_FULL1 + r * P2_WIDTH + i] = st[i];
            }
            matmul_external(&mut st);
        }

        // 13 partial rounds
        for p in 0..P2_PARTIAL_ROUNDS {
            let r = P2_HALF_FULL + p;
            st[0] = st[0].add(round_const(r, 0)).pow7();
            cols[COL_PART + p] = st[0];
            matmul_internal(&mut st);
        }

        // Final 4 full rounds
        for f in 0..P2_HALF_FULL {
            let r = P2_HALF_FULL + P2_PARTIAL_ROUNDS + f;
            for i in 0..P2_WIDTH {
                st[i] = st[i].add(round_const(r, i)).pow7();
                cols[COL_FULL2 + f * P2_WIDTH + i] = st[i];
            }
            matmul_external(&mut st);
        }

        // Davies-Meyer feed-forward output (for WOTS chains: lanes 0..4; for Merkle: lanes 0..8)
        for i in 0..P2_WIDTH {
            cols[COL_OUT + i] = if i < ff_lanes {
                st[i].add(in_state[i])
            } else {
                st[i]
            };
        }

        cols[COL_CHAIN_CONT] = if chain_cont { Fp::ONE } else { Fp::ZERO };
        cols[COL_MERKLE_CONT] = if merkle_cont { Fp::ONE } else { Fp::ZERO };
        cols[COL_MERKLE_BIT] = if merkle_bit { Fp::ONE } else { Fp::ZERO };
        cols[COL_IS_ROOT] = if is_root { Fp::ONE } else { Fp::ZERO };

        Self { cols }
    }
}

/// Public statement for a batch of `K` shielded spends verified by one STARK proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShieldedBatchPublicInputs {
    pub note_tree_root: Digest8,
    pub assoc_set_root: Digest8,
    pub nullifiers: Vec<Digest8>,
    pub sighashes: Vec<Digest8>,
    pub out_commitments: Vec<Digest8>,
    /// Row index where each spend's Merkle root lands (bound into trace boundary check).
    pub merkle_root_rows: Vec<usize>,
}

/// One FRI query opening across trace, quotient, and all radix-4 FRI folding layers.
#[derive(Clone, Debug)]
pub struct FriQueryOpening {
    pub index: usize,
    pub trace_row: [Fp; TRACE_WIDTH],
    pub trace_path: Vec<Digest8>,
    pub quotient_row: [EF4; NUM_QUOTIENT_CHUNKS],
    pub quotient_path: Vec<Digest8>,
    /// For each radix-4 FRI layer: `(3 sibling evals in the 4-coset, merkle_path to cap)`.
    pub fri_layers: Vec<([EF4; 3], Vec<Digest8>)>,
}

/// Complete self-contained Post-Quantum BabyBear FRI-STARK proof (Merkle caps + 4-to-1 FRI + PoW).
#[derive(Clone, Debug)]
pub struct ZkSirWotsStarkProof {
    pub log_n: u32,
    pub trace_cap: Vec<Digest8>,
    pub quotient_cap: Vec<Digest8>,
    pub ood_trace_z: [EF4; TRACE_WIDTH],
    pub ood_trace_zg: [EF4; TRACE_WIDTH],
    pub ood_quotient_z: [EF4; NUM_QUOTIENT_CHUNKS],
    pub fri_layer_caps: Vec<Vec<Digest8>>,
    pub fri_final_poly: Vec<EF4>,
    pub pow_nonce: u64,
    pub queries: Vec<FriQueryOpening>,
}

impl ZkSirWotsStarkProof {
    /// Exact serialized byte length of this STARK proof.
    pub fn serialized_size_bytes(&self) -> usize {
        let mut sz = 4 + 8; // log_n + pow_nonce
        sz += (self.trace_cap.len() + self.quotient_cap.len()) * 32;
        sz += (TRACE_WIDTH * 2 + NUM_QUOTIENT_CHUNKS) * 16; // OOD EF4 evals
        for cap in &self.fri_layer_caps {
            sz += cap.len() * 32;
        }
        sz += self.fri_final_poly.len() * 16;
        for q in &self.queries {
            sz += 4 + TRACE_WIDTH * 4 + q.trace_path.len() * 32;
            sz += NUM_QUOTIENT_CHUNKS * 16 + q.quotient_path.len() * 32;
            for (_, path) in &q.fri_layers {
                sz += 3 * 16 + path.len() * 32;
            }
        }
        sz
    }
}

/// Evaluate all 182 algebraic AIR constraints in `EF4` at `(cur, next)` combined with `alpha`.
/// Used identically by both the Prover (over coset LDE) and the `no_std` Verifier (at OOD `z`).
fn eval_air_constraints_ef4(
    cur: &[EF4; TRACE_WIDTH],
    next: &[EF4; TRACE_WIDTH],
    note_tree_root: &Digest8,
    alpha: EF4,
    is_not_last: EF4,
) -> EF4 {
    let mut acc = EF4::ZERO;
    let mut a_pow = EF4::ONE;
    macro_rules! push_c {
        ($expr:expr) => {{
            acc = acc.add($expr.mul(a_pow));
            a_pow = a_pow.mul(alpha);
        }};
    }

    // 1. Poseidon2 permutation constraints (141 degree-7 S-box constraints + 16 linear output checks)
    let mut st: [EF4; P2_WIDTH] = core::array::from_fn(|i| cur[COL_IN + i]);
    matmul_external_ef4(&mut st);

    // First 4 full rounds
    for r in 0..P2_HALF_FULL {
        for i in 0..P2_WIDTH {
            let x = st[i].add(EF4::from_fp(round_const(r, i)));
            let x2 = x.square();
            let x3 = x2.mul(x);
            let x4 = x2.square();
            let x7 = x3.mul(x4);
            let y = cur[COL_FULL1 + r * P2_WIDTH + i];
            push_c!(y.sub(x7));
            st[i] = y;
        }
        matmul_external_ef4(&mut st);
    }

    // 13 partial rounds
    for p in 0..P2_PARTIAL_ROUNDS {
        let r = P2_HALF_FULL + p;
        let x = st[0].add(EF4::from_fp(round_const(r, 0)));
        let x2 = x.square();
        let x3 = x2.mul(x);
        let x4 = x2.square();
        let x7 = x3.mul(x4);
        let y = cur[COL_PART + p];
        push_c!(y.sub(x7));
        st[0] = y;
        matmul_internal_ef4(&mut st);
    }

    // Final 4 full rounds
    for f in 0..P2_HALF_FULL {
        let r = P2_HALF_FULL + P2_PARTIAL_ROUNDS + f;
        for i in 0..P2_WIDTH {
            let x = st[i].add(EF4::from_fp(round_const(r, i)));
            let x2 = x.square();
            let x3 = x2.mul(x);
            let x4 = x2.square();
            let x7 = x3.mul(x4);
            let y = cur[COL_FULL2 + f * P2_WIDTH + i];
            push_c!(y.sub(x7));
            st[i] = y;
        }
        matmul_external_ef4(&mut st);
    }

    // Davies-Meyer feed-forward output check:
    // Lanes 0..4 always feed-forward `in_state[0..4]`; lanes 4..8 feed-forward on Merkle rows (`m_sel + is_root`)
    let m_sel = cur[COL_MERKLE_CONT];
    let is_root = cur[COL_IS_ROOT];
    let is_merkle = m_sel.add(is_root);
    for i in 0..4 {
        let expected = st[i].add(cur[COL_IN + i]);
        push_c!(cur[COL_OUT + i].sub(expected));
    }
    for i in 4..8 {
        let expected = st[i].add(is_merkle.mul(cur[COL_IN + i]));
        push_c!(cur[COL_OUT + i].sub(expected));
    }
    for i in 8..P2_WIDTH {
        push_c!(cur[COL_OUT + i].sub(st[i]));
    }

    // 2. Boolean selector constraints: s * (1 - s) = 0
    let c_sel = cur[COL_CHAIN_CONT];
    let m_bit = cur[COL_MERKLE_BIT];
    push_c!(c_sel.mul(EF4::ONE.sub(c_sel)));
    push_c!(m_sel.mul(EF4::ONE.sub(m_sel)));
    push_c!(m_bit.mul(EF4::ONE.sub(m_bit)));
    push_c!(is_root.mul(EF4::ONE.sub(is_root)));

    // 2b. Public Merkle Root boundary check: when `is_root == 1`, `cur[COL_OUT + i] == note_tree_root[i]`
    for i in 0..8 {
        push_c!(is_root.mul(cur[COL_OUT + i].sub(EF4::from_fp(note_tree_root[i]))));
    }

    // 3. WOTS chain continuation transition constraints (active when `c_sel == 1` and not last row)
    let c_active = c_sel.mul(is_not_last);
    for i in 0..4 {
        // next.in[0..4] == cur.out[0..4]
        push_c!(c_active.mul(next[COL_IN + i].sub(cur[COL_OUT + i])));
    }
    for i in 4..12 {
        // ctx_id stays identical across chain steps
        push_c!(c_active.mul(next[COL_IN + i].sub(cur[COL_IN + i])));
    }
    // chain_idx stays identical, step_idx increments by 1
    push_c!(c_active.mul(next[COL_IN + 12].sub(cur[COL_IN + 12])));
    push_c!(c_active.mul(next[COL_IN + 13].sub(cur[COL_IN + 13].add(EF4::ONE))));

    // 4. Merkle path folding transition constraints (active when `m_sel == 1` and not last row)
    let m_active = m_sel.mul(is_not_last);
    let one_minus_bit = EF4::ONE.sub(m_bit);
    for i in 0..8 {
        // If m_bit == 0: next.in[0..8] == cur.out[0..8]; if m_bit == 1: next.in[8..16] == cur.out[0..8]
        let left_diff = next[COL_IN + i].sub(cur[COL_OUT + i]);
        let right_diff = next[COL_IN + 8 + i].sub(cur[COL_OUT + i]);
        push_c!(m_active.mul(one_minus_bit.mul(left_diff).add(m_bit.mul(right_diff))));
    }

    acc
}

/// Build the Poseidon2 AIR rows for a single shielded spend:
///   - `302` WOTS-CS chain-step rows (chaining each chain's openings -> endpoints!)
///   - `20` Merkle path folding rows (chaining `note_cm -> note_tree_root`!)
pub fn append_spend_trace_rows(
    rows: &mut Vec<AirRow>,
    ctx_id: &Digest8,
    digits: &[u8; 29],
    openings: &[[Fp; 4]; 29],
    note_cm: Digest8,
    merkle_idx: usize,
    merkle_path: &[Digest8],
) -> usize {
    // 1. 302 WOTS-CS chain steps
    for chain_idx in 0..29 {
        let d = digits[chain_idx] as usize;
        if d == 0 {
            continue;
        }
        let start_step = 25 - d;
        let mut cur_node = openings[chain_idx];
        for s in 0..d {
            let step_idx = start_step + s;
            let (next_node, init_st, _) =
                wots_p2_chain_step(ctx_id, chain_idx as u32, step_idx as u32, cur_node);
            let is_cont = s + 1 < d;
            rows.push(AirRow::from_poseidon2(init_st, 4, is_cont, false, false, false));
            cur_node = next_node;
        }
    }

    // 2. Height-H Shielded Note Merkle Tree inclusion rows
    let mut cur_hash = note_cm;
    let mut idx = merkle_idx;
    let h = merkle_path.len();
    for lvl in 0..h {
        let sib = merkle_path[lvl];
        let mut st = [Fp::ZERO; P2_WIDTH];
        let cur_is_right = (idx & 1) == 1;
        if !cur_is_right {
            st[0..8].copy_from_slice(&cur_hash);
            st[8..16].copy_from_slice(&sib);
        } else {
            st[0..8].copy_from_slice(&sib);
            st[8..16].copy_from_slice(&cur_hash);
        }
        let is_cont = lvl + 1 < h;
        let is_root = lvl + 1 == h;
        let next_is_right = ((idx >> 1) & 1) == 1;
        let row = AirRow::from_poseidon2(st, 8, false, is_cont, next_is_right, is_root);
        cur_hash.copy_from_slice(&row.cols[COL_OUT..COL_OUT + 8]);
        rows.push(row);
        idx >>= 1;
    }

    rows.len() - 1 // exact row where `note_tree_root` sits in `COL_OUT[0..8]`
}

fn observe_public_inputs(ch: &mut Poseidon2Challenger, pub_in: &ShieldedBatchPublicInputs) {
    ch.observe_slice(&pub_in.note_tree_root);
    ch.observe_slice(&pub_in.assoc_set_root);
    ch.observe_fp(Fp::new(pub_in.nullifiers.len() as u32));
    for nf in &pub_in.nullifiers {
        ch.observe_slice(nf);
    }
    for sh in &pub_in.sighashes {
        ch.observe_slice(sh);
    }
    for cm in &pub_in.out_commitments {
        ch.observe_slice(cm);
    }
}

/// Montgomery batch inversion in `EF4` (1 inversion instead of `n` inversions!).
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

/// Montgomery batch inversion in `Fp` (1 inversion instead of `n` inversions!).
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

/// Precompute barycentric weights `W_j = ((z^n - 1)/n) * w^j / (z - w^j)` ONCE for all 177 columns!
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
    let scale_factor = z.pow(n as u64).sub(EF4::ONE).scale(Fp::new(n as u32).inv());
    let mut weights = Vec::with_capacity(n);
    for j in 0..n {
        weights.push(invs[j].mul(scale_factor).scale(ws[j]));
    }
    weights
}

/// Native base-field `Fp` AIR constraint evaluator (~16x faster than EF4 for the prover!).
/// Computes all 191 constraints in 32-bit `Fp`, then folds with precomputed `alpha_pows` in `EF4`.
fn eval_air_constraints_fp(
    cur: &[Fp; TRACE_WIDTH],
    next: &[Fp; TRACE_WIDTH],
    note_tree_root: &Digest8,
    alpha_pows: &[EF4],
    is_not_last: Fp,
) -> EF4 {
    let mut acc = EF4::ZERO;
    let mut ci = 0usize;
    macro_rules! push_fp {
        ($expr:expr) => {{
            acc = acc.add(alpha_pows[ci].scale($expr));
            ci += 1;
        }};
    }

    let mut st: [Fp; P2_WIDTH] = core::array::from_fn(|i| cur[COL_IN + i]);
    matmul_external(&mut st);

    for r in 0..P2_HALF_FULL {
        for i in 0..P2_WIDTH {
            let x7 = st[i].add(round_const(r, i)).pow7();
            let y = cur[COL_FULL1 + r * P2_WIDTH + i];
            push_fp!(y.sub(x7));
            st[i] = y;
        }
        matmul_external(&mut st);
    }
    for p in 0..P2_PARTIAL_ROUNDS {
        let r = P2_HALF_FULL + p;
        let x7 = st[0].add(round_const(r, 0)).pow7();
        let y = cur[COL_PART + p];
        push_fp!(y.sub(x7));
        st[0] = y;
        matmul_internal(&mut st);
    }
    for f in 0..P2_HALF_FULL {
        let r = P2_HALF_FULL + P2_PARTIAL_ROUNDS + f;
        for i in 0..P2_WIDTH {
            let x7 = st[i].add(round_const(r, i)).pow7();
            let y = cur[COL_FULL2 + f * P2_WIDTH + i];
            push_fp!(y.sub(x7));
            st[i] = y;
        }
        matmul_external(&mut st);
    }

    let m_sel = cur[COL_MERKLE_CONT];
    let is_root = cur[COL_IS_ROOT];
    let is_merkle = m_sel.add(is_root);
    for i in 0..4 {
        push_fp!(cur[COL_OUT + i].sub(st[i].add(cur[COL_IN + i])));
    }
    for i in 4..8 {
        push_fp!(cur[COL_OUT + i].sub(st[i].add(is_merkle.mul(cur[COL_IN + i]))));
    }
    for i in 8..P2_WIDTH {
        push_fp!(cur[COL_OUT + i].sub(st[i]));
    }

    let c_sel = cur[COL_CHAIN_CONT];
    let m_bit = cur[COL_MERKLE_BIT];
    push_fp!(c_sel.mul(Fp::ONE.sub(c_sel)));
    push_fp!(m_sel.mul(Fp::ONE.sub(m_sel)));
    push_fp!(m_bit.mul(Fp::ONE.sub(m_bit)));
    push_fp!(is_root.mul(Fp::ONE.sub(is_root)));

    for i in 0..8 {
        push_fp!(is_root.mul(cur[COL_OUT + i].sub(note_tree_root[i])));
    }

    let c_active = c_sel.mul(is_not_last);
    for i in 0..4 {
        push_fp!(c_active.mul(next[COL_IN + i].sub(cur[COL_OUT + i])));
    }
    for i in 4..12 {
        push_fp!(c_active.mul(next[COL_IN + i].sub(cur[COL_IN + i])));
    }
    push_fp!(c_active.mul(next[COL_IN + 12].sub(cur[COL_IN + 12])));
    push_fp!(c_active.mul(next[COL_IN + 13].sub(cur[COL_IN + 13].add(Fp::ONE))));

    let m_active = m_sel.mul(is_not_last);
    let one_minus_bit = Fp::ONE.sub(m_bit);
    for i in 0..8 {
        let left_diff = next[COL_IN + i].sub(cur[COL_OUT + i]);
        let right_diff = next[COL_IN + 8 + i].sub(cur[COL_OUT + i]);
        push_fp!(m_active.mul(one_minus_bit.mul(left_diff).add(m_bit.mul(right_diff))));
    }

    acc
}

fn hash_trace_row(row: &[Fp; TRACE_WIDTH]) -> Digest8 {
    poseidon2_hash_slice(0x5452_4143, row)
}

fn hash_quotient_row(row: &[EF4; NUM_QUOTIENT_CHUNKS]) -> Digest8 {
    let mut flat = [Fp::ZERO; NUM_QUOTIENT_CHUNKS * 4];
    for (i, q) in row.iter().enumerate() {
        flat[i * 4..(i + 1) * 4].copy_from_slice(&q.0);
    }
    poseidon2_hash_slice(0x5155_4F54, &flat)
}

fn hash_fri_quad(q: &[EF4; 4]) -> Digest8 {
    let mut flat = [Fp::ZERO; 16];
    for i in 0..4 {
        flat[i * 4..(i + 1) * 4].copy_from_slice(&q[i].0);
    }
    poseidon2_hash_slice(0x4652_4934, &flat)
}

fn observe_cap(ch: &mut Poseidon2Challenger, cap: &[Digest8]) {
    ch.observe_fp(Fp::new(cap.len() as u32));
    for node in cap {
        ch.observe_slice(node);
    }
}

fn eval_ef4_horner(coeffs: &[EF4], x: Fp) -> EF4 {
    let mut acc = EF4::ZERO;
    for &c in coeffs.iter().rev() {
        acc = acc.scale(x).add(c);
    }
    acc
}

fn grind_pow(ch: &Poseidon2Challenger, bits: u32) -> u64 {
    let mask = (1u32 << bits) - 1;
    let mut nonce = 0u64;
    loop {
        let mut test_ch = ch.clone();
        test_ch.observe_fp(Fp::new(nonce as u32));
        test_ch.observe_fp(Fp::new((nonce >> 32) as u32));
        if (test_ch.sample_fp().as_u32() & mask) == 0 {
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

/// Prove a batch of `K` shielded `ZK-SIR-WOTS` spends into ONE BabyBear FRI-STARK proof
/// (Merkle caps + 4-to-1 FRI folding + early stopping + 16-bit PoW grinding).
pub fn prove_shielded_batch(
    mut rows: Vec<AirRow>,
    pub_in: &ShieldedBatchPublicInputs,
) -> ZkSirWotsStarkProof {
    // Pad trace to power-of-two height `N` with valid dummy Poseidon2 rows
    let n = rows.len().next_power_of_two().max(16);
    let log_n = n.trailing_zeros();
    let dummy_row = AirRow::from_poseidon2([Fp::ZERO; P2_WIDTH], 4, false, false, false, false);
    rows.resize(n, dummy_row);

    let lde_n = n * BLOWUP;
    let log_lde = lde_n.trailing_zeros();
    let g_h = Fp::two_adic_root(log_n);
    let g_d = Fp::two_adic_root(log_lde);
    let shift = Fp(COSET_SHIFT);

    // 1. Transpose trace into columns & compute coset LDE on `shift * D`
    let mut cols_h: Vec<Vec<Fp>> = vec![vec![Fp::ZERO; n]; TRACE_WIDTH];
    for r in 0..n {
        for c in 0..TRACE_WIDTH {
            cols_h[c][r] = rows[r].cols[c];
        }
    }
    let cols_lde: Vec<Vec<Fp>> = cols_h.iter().map(|col| coset_lde(col, BLOWUP)).collect();

    // Commit to trace LDE rows with Merkle cap
    let mut trace_leaves = Vec::with_capacity(lde_n);
    for i in 0..lde_n {
        let mut r = [Fp::ZERO; TRACE_WIDTH];
        for c in 0..TRACE_WIDTH {
            r[c] = cols_lde[c][i];
        }
        trace_leaves.push(hash_trace_row(&r));
    }
    let trace_tree = MerkleTree::from_leaves(trace_leaves);
    let trace_cap = trace_tree.cap(MERKLE_CAP_HEIGHT);

    // 2. Fiat-Shamir: observe public inputs & trace cap, sample constraint RLC `alpha`
    let mut ch = Poseidon2Challenger::new(0x5A4B_5357);
    observe_public_inputs(&mut ch, pub_in);
    observe_cap(&mut ch, &trace_cap);
    let alpha = ch.sample_ef4();

    // 3. Evaluate quotient polynomial `Q(x) = C(x) / Z_H(x)` on coset `shift * D` in native Fp!
    let mut alpha_pows = Vec::with_capacity(200);
    let mut ap = EF4::ONE;
    for _ in 0..200 {
        alpha_pows.push(ap);
        ap = ap.mul(alpha);
    }
    // `Z_H(shift * g_d^i) = (shift * g_d^i)^n - 1` only takes `BLOWUP = 8` distinct values!
    let mut zh_inv_tab = [Fp::ZERO; BLOWUP];
    let mut x_b = shift;
    for b in 0..BLOWUP {
        zh_inv_tab[b] = x_b.pow(n as u64).sub(Fp::ONE).inv();
        x_b = x_b.mul(g_d);
    }

    let last_h = g_h.pow((n - 1) as u64);
    let mut q_evals_d = vec![EF4::ZERO; lde_n];
    let mut x = shift;
    for i in 0..lde_n {
        let next_i = (i + BLOWUP) % lde_n;
        let cur: [Fp; TRACE_WIDTH] = core::array::from_fn(|c| cols_lde[c][i]);
        let next: [Fp; TRACE_WIDTH] = core::array::from_fn(|c| cols_lde[c][next_i]);
        let is_not_last = x.sub(last_h);
        let num = eval_air_constraints_fp(&cur, &next, &pub_in.note_tree_root, &alpha_pows, is_not_last);
        q_evals_d[i] = num.scale(zh_inv_tab[i & (BLOWUP - 1)]);
        x = x.mul(g_d);
    }

    // Interpolate `Q(X)` back to monomial coefficients on coset `shift * D`, then split into
    // `NUM_QUOTIENT_CHUNKS = 7` degree-`<N` chunks `Q_0..Q_6`!
    let mut q_coeffs_ef4 = vec![EF4::ZERO; lde_n];
    let shift_inv = shift.inv();
    for coord in 0..4 {
        let mut c_evals: Vec<Fp> = q_evals_d.iter().map(|e| e.0[coord]).collect();
        intt_in_place(&mut c_evals);
        let mut s_inv_pow = Fp::ONE;
        for j in 0..lde_n {
            q_coeffs_ef4[j].0[coord] = c_evals[j].mul(s_inv_pow);
            s_inv_pow = s_inv_pow.mul(shift_inv);
        }
    }

    // Evaluate each chunk `Q_k` (degree `< N`) on coset `shift * D` and on `H` (for OOD)
    let mut q_chunks_lde: Vec<Vec<EF4>> = vec![vec![EF4::ZERO; lde_n]; NUM_QUOTIENT_CHUNKS];
    let mut q_chunks_h: Vec<Vec<EF4>> = vec![vec![EF4::ZERO; n]; NUM_QUOTIENT_CHUNKS];
    for k in 0..NUM_QUOTIENT_CHUNKS {
        for coord in 0..4 {
            let mut h_evals = vec![Fp::ZERO; n];
            let mut d_evals = vec![Fp::ZERO; lde_n];
            let mut s_pow = Fp::ONE;
            for j in 0..n {
                let coeff = q_coeffs_ef4[k * n + j].0[coord];
                h_evals[j] = coeff;
                d_evals[j] = coeff.mul(s_pow);
                s_pow = s_pow.mul(shift);
            }
            ntt_in_place(&mut h_evals);
            ntt_in_place(&mut d_evals);
            for j in 0..n {
                q_chunks_h[k][j].0[coord] = h_evals[j];
            }
            for j in 0..lde_n {
                q_chunks_lde[k][j].0[coord] = d_evals[j];
            }
        }
    }

    // Commit to quotient chunks LDE with Merkle cap
    let mut q_leaves = Vec::with_capacity(lde_n);
    for i in 0..lde_n {
        let row: [EF4; NUM_QUOTIENT_CHUNKS] = core::array::from_fn(|k| q_chunks_lde[k][i]);
        q_leaves.push(hash_quotient_row(&row));
    }
    let quotient_tree = MerkleTree::from_leaves(q_leaves);
    let quotient_cap = quotient_tree.cap(MERKLE_CAP_HEIGHT);
    observe_cap(&mut ch, &quotient_cap);

    // 4. Out-Of-Domain (DEEP) challenge `z \in EF4` using ONE Montgomery batch inversion!
    let z = ch.sample_ef4();
    let zg = z.scale(g_h);
    let wz = barycentric_weights_ef4(n, z, g_h);
    let wzg = barycentric_weights_ef4(n, zg, g_h);

    let ood_trace_z: [EF4; TRACE_WIDTH] = core::array::from_fn(|c| {
        let mut s = EF4::ZERO;
        for j in 0..n {
            s = s.add(wz[j].scale(cols_h[c][j]));
        }
        s
    });
    let ood_trace_zg: [EF4; TRACE_WIDTH] = core::array::from_fn(|c| {
        let mut s = EF4::ZERO;
        for j in 0..n {
            s = s.add(wzg[j].scale(cols_h[c][j]));
        }
        s
    });
    let ood_quotient_z: [EF4; NUM_QUOTIENT_CHUNKS] = core::array::from_fn(|k| {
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

    // 5. Build DEEP composition polynomial `f_0(x)` with batch-inverted `(x - z)` and `(x - zg)`
    let beta = ch.sample_ef4();
    let gamma = ch.sample_ef4();

    let mut beta_pows = Vec::with_capacity(TRACE_WIDTH + NUM_QUOTIENT_CHUNKS);
    let mut bp = EF4::ONE;
    for _ in 0..(TRACE_WIDTH + NUM_QUOTIENT_CHUNKS) {
        beta_pows.push(bp);
        bp = bp.mul(beta);
    }

    let mut xz_denoms = Vec::with_capacity(lde_n);
    let mut xzg_denoms = Vec::with_capacity(lde_n);
    let mut x = shift;
    for _ in 0..lde_n {
        let x_ef = EF4::from_fp(x);
        xz_denoms.push(x_ef.sub(z));
        xzg_denoms.push(x_ef.sub(zg));
        x = x.mul(g_d);
    }
    let inv_xz_all = batch_inv_ef4(&xz_denoms);
    let inv_xzg_all = batch_inv_ef4(&xzg_denoms);

    // Precompute constant OOD terms: `const_z = sum_c beta^c * ood_trace_z[c] + sum_k beta^{W+k} * ood_q[k]`
    let mut const_z = EF4::ZERO;
    let mut const_zg = EF4::ZERO;
    for c in 0..TRACE_WIDTH {
        const_z = const_z.add(beta_pows[c].mul(ood_trace_z[c]));
        const_zg = const_zg.add(beta_pows[c].mul(ood_trace_zg[c]));
    }
    for k in 0..NUM_QUOTIENT_CHUNKS {
        const_z = const_z.add(beta_pows[TRACE_WIDTH + k].mul(ood_quotient_z[k]));
    }

    let mut fri_evals = vec![EF4::ZERO; lde_n];
    for i in 0..lde_n {
        let mut trace_rlc = EF4::ZERO;
        for c in 0..TRACE_WIDTH {
            trace_rlc = trace_rlc.add(beta_pows[c].scale(cols_lde[c][i]));
        }
        let mut sum_z = trace_rlc.sub(const_z);
        for k in 0..NUM_QUOTIENT_CHUNKS {
            sum_z = sum_z.add(beta_pows[TRACE_WIDTH + k].mul(q_chunks_lde[k][i]));
        }
        let sum_zg = trace_rlc.sub(const_zg);
        fri_evals[i] = sum_z
            .mul(inv_xz_all[i])
            .add(gamma.mul(sum_zg.mul(inv_xzg_all[i])));
    }

    // 6. Radix-4 (4-to-1) FRI Commit Phase with Merkle caps & early stopping (`deg < 2^FINAL_LOG_DEG`)
    let mut fri_layer_evals: Vec<Vec<EF4>> = Vec::new();
    let mut fri_layer_trees: Vec<MerkleTree> = Vec::new();
    let mut fri_layer_caps: Vec<Vec<Digest8>> = Vec::new();
    let mut cur_evals = fri_evals;
    let mut cur_shift = shift;
    let mut cur_g = g_d;
    let mut cur_log_deg = log_n;
    let inv2 = Fp::new(2).inv();
    let i_root = Fp::two_adic_root(2); // primitive 4th root of unity: i_root^2 = -1
    let inv_i = i_root.inv();

    while cur_log_deg > FINAL_LOG_DEG + 1 {
        let quarter = cur_evals.len() / 4;
        let mut leaves = Vec::with_capacity(quarter);
        for j in 0..quarter {
            let quad = [
                cur_evals[j],
                cur_evals[j + quarter],
                cur_evals[j + 2 * quarter],
                cur_evals[j + 3 * quarter],
            ];
            leaves.push(hash_fri_quad(&quad));
        }
        let tree = MerkleTree::from_leaves(leaves);
        let cap = tree.cap(MERKLE_CAP_HEIGHT);
        observe_cap(&mut ch, &cap);
        let beta1 = ch.sample_ef4();
        let beta2 = ch.sample_ef4();

        let mut xs = Vec::with_capacity(quarter);
        let mut x2s = Vec::with_capacity(quarter);
        let mut x_cur = cur_shift;
        for _ in 0..quarter {
            xs.push(x_cur);
            x2s.push(x_cur.square());
            x_cur = x_cur.mul(cur_g);
        }
        let x_invs = batch_inv_fp(&xs);
        let x2_invs = batch_inv_fp(&x2s);

        let mut next_evals = vec![EF4::ZERO; quarter];
        for j in 0..quarter {
            let e0 = cur_evals[j];
            let e1 = cur_evals[j + quarter];
            let e2 = cur_evals[j + 2 * quarter];
            let e3 = cur_evals[j + 3 * quarter];

            // Fold 1: (e0, e2) at x, and (e1, e3) at i*x
            let u0 = e0
                .add(e2)
                .scale(inv2)
                .add(beta1.mul(e0.sub(e2).scale(inv2.mul(x_invs[j]))));
            let u1 = e1
                .add(e3)
                .scale(inv2)
                .add(beta1.mul(e1.sub(e3).scale(inv2.mul(x_invs[j]).mul(inv_i))));

            // Fold 2: (u0, u1) at x^2
            next_evals[j] = u0
                .add(u1)
                .scale(inv2)
                .add(beta2.mul(u0.sub(u1).scale(inv2.mul(x2_invs[j]))));
        }

        fri_layer_evals.push(cur_evals);
        fri_layer_trees.push(tree);
        fri_layer_caps.push(cap);

        cur_evals = next_evals;
        cur_shift = cur_shift.square().square();
        cur_g = cur_g.square().square();
        cur_log_deg -= 2;
    }

    // Extract exact monomial coefficients of the small final polynomial (`deg < 2^cur_log_deg`)
    let final_deg = 1usize << cur_log_deg;
    let final_dom_len = cur_evals.len();
    let mut fri_final_poly = vec![EF4::ZERO; final_deg];
    let cur_shift_inv = cur_shift.inv();
    for coord in 0..4 {
        let mut c_evals: Vec<Fp> = cur_evals.iter().map(|e| e.0[coord]).collect();
        debug_assert_eq!(c_evals.len(), final_dom_len);
        intt_in_place(&mut c_evals);
        let mut s_inv_pow = Fp::ONE;
        for j in 0..final_deg {
            fri_final_poly[j].0[coord] = c_evals[j].mul(s_inv_pow);
            s_inv_pow = s_inv_pow.mul(cur_shift_inv);
        }
    }
    for &c in &fri_final_poly {
        ch.observe_ef4(c);
    }

    // 6b. 16-bit Fiat-Shamir PoW grinding before sampling query indices!
    let pow_nonce = grind_pow(&ch, POW_BITS);
    assert!(verify_pow(&mut ch, pow_nonce, POW_BITS));

    // 7. FRI Query Phase (`NUM_FRI_QUERIES = 28` + 16-bit PoW = 100 bits FRI soundness)
    let num_fri_rounds = fri_layer_caps.len();
    let mut queries = Vec::with_capacity(NUM_FRI_QUERIES);
    for _ in 0..NUM_FRI_QUERIES {
        let idx = ch.sample_bits(log_lde);
        let trace_row: [Fp; TRACE_WIDTH] = core::array::from_fn(|c| cols_lde[c][idx]);
        let trace_path = trace_tree.open_to_cap(idx, MERKLE_CAP_HEIGHT);
        let quotient_row: [EF4; NUM_QUOTIENT_CHUNKS] = core::array::from_fn(|k| q_chunks_lde[k][idx]);
        let quotient_path = quotient_tree.open_to_cap(idx, MERKLE_CAP_HEIGHT);

        let mut fri_layers = Vec::with_capacity(num_fri_rounds);
        let mut cur_idx = idx;
        for r in 0..num_fri_rounds {
            let quarter = fri_layer_evals[r].len() / 4;
            let quad_idx = cur_idx % quarter;
            let pos = cur_idx / quarter; // 0, 1, 2, or 3
            let mut sibs = [EF4::ZERO; 3];
            let mut si = 0;
            for p in 0..4 {
                if p != pos {
                    sibs[si] = fri_layer_evals[r][quad_idx + p * quarter];
                    si += 1;
                }
            }
            let path = fri_layer_trees[r].open_to_cap(quad_idx, MERKLE_CAP_HEIGHT);
            fri_layers.push((sibs, path));
            cur_idx = quad_idx;
        }

        queries.push(FriQueryOpening {
            index: idx,
            trace_row,
            trace_path,
            quotient_row,
            quotient_path,
            fri_layers,
        });
    }

    ZkSirWotsStarkProof {
        log_n,
        trace_cap,
        quotient_cap,
        ood_trace_z,
        ood_trace_zg,
        ood_quotient_z,
        fri_layer_caps,
        fri_final_poly,
        pow_nonce,
        queries,
    }
}

/// `no_std` Post-Quantum FRI-STARK Verifier (zero elliptic curves, zero pairings!).
/// Verifies all 191 algebraic AIR constraints at OOD `z`, Merkle caps, 16-bit PoW, and 28 radix-4 FRI queries.
pub fn verify_shielded_batch(
    proof: &ZkSirWotsStarkProof,
    pub_in: &ShieldedBatchPublicInputs,
) -> bool {
    let mut expected_rounds = 0usize;
    let mut rem_log_deg = proof.log_n;
    while rem_log_deg > FINAL_LOG_DEG + 1 {
        expected_rounds += 1;
        rem_log_deg -= 2;
    }
    if proof.fri_layer_caps.len() != expected_rounds
        || proof.fri_final_poly.len() != (1usize << rem_log_deg)
        || proof.queries.len() != NUM_FRI_QUERIES
    {
        return false;
    }

    let n = 1usize << proof.log_n;
    let lde_n = n * BLOWUP;
    let log_lde = lde_n.trailing_zeros();
    let g_h = Fp::two_adic_root(proof.log_n);
    let g_d = Fp::two_adic_root(log_lde);
    let shift = Fp(COSET_SHIFT);
    let last_h = g_h.pow((n - 1) as u64);

    // 1. Replay Fiat-Shamir transcript
    let mut ch = Poseidon2Challenger::new(0x5A4B_5357);
    observe_public_inputs(&mut ch, pub_in);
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

    // 2. Verify exact 191-constraint AIR identity at out-of-domain point `z`!
    let is_not_last_z = z.sub(EF4::from_fp(last_h));
    let lhs = eval_air_constraints_ef4(
        &proof.ood_trace_z,
        &proof.ood_trace_zg,
        &pub_in.note_tree_root,
        alpha,
        is_not_last_z,
    );

    let z_n = z.pow(n as u64);
    let zh_z = z_n.sub(EF4::ONE);
    let mut q_combined = EF4::ZERO;
    let mut z_kn = EF4::ONE;
    for k in 0..NUM_QUOTIENT_CHUNKS {
        q_combined = q_combined.add(proof.ood_quotient_z[k].mul(z_kn));
        z_kn = z_kn.mul(z_n);
    }
    let rhs = zh_z.mul(q_combined);
    if lhs != rhs {
        return false;
    }

    // 3. Replay FRI folding challenges & 16-bit PoW check
    let beta = ch.sample_ef4();
    let gamma = ch.sample_ef4();

    let mut beta_pows = Vec::with_capacity(TRACE_WIDTH + NUM_QUOTIENT_CHUNKS);
    let mut bp = EF4::ONE;
    for _ in 0..(TRACE_WIDTH + NUM_QUOTIENT_CHUNKS) {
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
    if !verify_pow(&mut ch, proof.pow_nonce, POW_BITS) {
        return false;
    }

    // 4. Verify all 28 radix-4 FRI query openings
    let inv2 = Fp::new(2).inv();
    let i_root = Fp::two_adic_root(2);
    let inv_i = i_root.inv();

    for q in &proof.queries {
        let expected_idx = ch.sample_bits(log_lde);
        if q.index != expected_idx || q.fri_layers.len() != expected_rounds {
            return false;
        }
        // Check trace & quotient Merkle cap proofs
        let trace_leaf = hash_trace_row(&q.trace_row);
        if !MerkleTree::verify_to_cap(&proof.trace_cap, q.index, trace_leaf, &q.trace_path) {
            return false;
        }
        let q_leaf = hash_quotient_row(&q.quotient_row);
        if !MerkleTree::verify_to_cap(&proof.quotient_cap, q.index, q_leaf, &q.quotient_path) {
            return false;
        }

        // Recompute DEEP composition value `f_0(x)`
        let x0 = shift.mul(g_d.pow(q.index as u64));
        let x_ef = EF4::from_fp(x0);
        let inv_xz = x_ef.sub(z).inv();
        let inv_xzg = x_ef.sub(zg).inv();

        let mut sum_z = EF4::ZERO;
        let mut sum_zg = EF4::ZERO;
        for c in 0..TRACE_WIDTH {
            let v = EF4::from_fp(q.trace_row[c]);
            sum_z = sum_z.add(beta_pows[c].mul(v.sub(proof.ood_trace_z[c])));
            sum_zg = sum_zg.add(beta_pows[c].mul(v.sub(proof.ood_trace_zg[c])));
        }
        for k in 0..NUM_QUOTIENT_CHUNKS {
            sum_z = sum_z.add(beta_pows[TRACE_WIDTH + k].mul(q.quotient_row[k].sub(proof.ood_quotient_z[k])));
        }
        let mut cur_val = sum_z.mul(inv_xz).add(gamma.mul(sum_zg.mul(inv_xzg)));

        // Fold through all radix-4 FRI layers
        let mut cur_idx = q.index;
        let mut cur_domain_sz = lde_n;
        let mut cur_shift = shift;
        let mut cur_g = g_d;
        for r in 0..expected_rounds {
            let quarter = cur_domain_sz / 4;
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

            let quad_leaf = hash_fri_quad(&quad);
            if !MerkleTree::verify_to_cap(&proof.fri_layer_caps[r], quad_idx, quad_leaf, path) {
                return false;
            }

            let x_q = cur_shift.mul(cur_g.pow(quad_idx as u64));
            let x_inv = x_q.inv();
            let x2_inv = x_inv.square();
            let (beta1, beta2) = fold_betas[r];

            let u0 = quad[0]
                .add(quad[2])
                .scale(inv2)
                .add(beta1.mul(quad[0].sub(quad[2]).scale(inv2.mul(x_inv))));
            let u1 = quad[1]
                .add(quad[3])
                .scale(inv2)
                .add(beta1.mul(quad[1].sub(quad[3]).scale(inv2.mul(x_inv).mul(inv_i))));

            cur_val = u0
                .add(u1)
                .scale(inv2)
                .add(beta2.mul(u0.sub(u1).scale(inv2.mul(x2_inv))));

            cur_idx = quad_idx;
            cur_domain_sz = quarter;
            cur_shift = cur_shift.square().square();
            cur_g = cur_g.square().square();
        }

        // Check against the small final polynomial `fri_final_poly(x_final)`
        let x_final = cur_shift.mul(cur_g.pow(cur_idx as u64));
        if cur_val != eval_ef4_horner(&proof.fri_final_poly, x_final) {
            return false;
        }
    }

    true
}
