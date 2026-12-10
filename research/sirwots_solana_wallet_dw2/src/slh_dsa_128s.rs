//! NIST FIPS 205 `SLH-DSA-SHA2-128s` Stateless Post-Quantum Cold-Recovery Verifier (`no_std`).
//!
//! Pairs cleanly with SIR-WOTS (`498 B` hot payments, zero slowdown on everyday txs!) as a
//! 100% NIST-standardized stateless cold-recovery key:
//!   - Public key:  **32 bytes** (`PK.seed[16] || PK.root[16]`) -> fits directly into `wallet.recovery_root`!
//!   - Signature:   **7,856 bytes** (exact FIPS 205 Table 2 `SLH-DSA-SHA2-128s`: `16 B R + 2,912 B FORS + 4,928 B HT`)
//!   - Parameters:  `n=16, h=63, d=7 (h'=9), a=12, k=14, lg_w=4 (w=16, len=35), m=30`
//!   - Primitive:   100% NIST FIPS 180-4 SHA-256 (`sol_sha256` on Solana, zero external crates, zero lattices).
//!
//! Note: On Solana, because `7,856 B > 1,232 B` tx MTU, emergency SLH-DSA recovery passes the
//! 7,856-byte signature via a temporary buffer account; on EVM/Tempo it fits directly in calldata.

use crate::sha256::sol_sha256_slices;
use crate::wallet::RecoveryVerifier;

pub const SLH_N: usize = 16;
pub const SLH_H: usize = 63;
pub const SLH_D: usize = 7;
pub const SLH_HP: usize = 9; // h / d
pub const SLH_A: usize = 12;
pub const SLH_K: usize = 14;
pub const SLH_W: usize = 16;
pub const SLH_LEN1: usize = 32;
pub const SLH_LEN2: usize = 3;
pub const SLH_LEN: usize = SLH_LEN1 + SLH_LEN2; // 35
pub const SLH_M: usize = 30;
pub const SLH_PK_LEN: usize = 32;
pub const SLH_SIG_LEN: usize = SLH_N + SLH_K * (1 + SLH_A) * SLH_N + SLH_D * (SLH_LEN + SLH_HP) * SLH_N; // 7,856 B

// FIPS 205 §4.2 ADRS type constants
const ADRS_WOTS_HASH: u8 = 0;
const ADRS_WOTS_PK: u8 = 1;
const ADRS_TREE: u8 = 2;
const ADRS_FORS_TREE: u8 = 3;
const ADRS_FORS_ROOTS: u8 = 4;
#[cfg(feature = "std")]
const ADRS_WOTS_PRF: u8 = 5;
#[cfg(feature = "std")]
const ADRS_FORS_PRF: u8 = 6;

/// FIPS 205 §11.2.1 compressed 22-byte address `ADRS^c` for SHA2 instantiations.
#[derive(Clone, Copy)]
struct AdrsC {
    b: [u8; 22],
}

impl AdrsC {
    fn new() -> Self {
        Self { b: [0u8; 22] }
    }
    fn set_layer(&mut self, layer: u8) {
        self.b[0] = layer;
    }
    fn set_tree(&mut self, tree: u64) {
        self.b[1..9].copy_from_slice(&tree.to_be_bytes());
    }
    fn set_type_and_clear(&mut self, ty: u8) {
        self.b[9] = ty;
        for x in &mut self.b[10..22] {
            *x = 0;
        }
    }
    fn set_keypair(&mut self, kp: u32) {
        self.b[10..14].copy_from_slice(&kp.to_be_bytes());
    }
    fn set_chain_or_height(&mut self, v: u32) {
        self.b[14..18].copy_from_slice(&v.to_be_bytes());
    }
    fn set_hash_or_index(&mut self, v: u32) {
        self.b[18..22].copy_from_slice(&v.to_be_bytes());
    }
}

const ZERO_PAD_48: [u8; 48] = [0u8; 48];

/// FIPS 205 §11.2.1 `F` / `H` / `T_l` for `SLH-DSA-SHA2-128s`:
/// `Trunc_16(SHA-256(PK.seed || toByte(0, 48) || ADRS^c || M))`
#[inline]
fn sha2_tweak(pk_seed: &[u8; 16], adrs: &AdrsC, msg_slices: &[&[u8]]) -> [u8; 16] {
    let mut slices: [&[u8]; 6] = [&[]; 6];
    slices[0] = pk_seed;
    slices[1] = &ZERO_PAD_48;
    slices[2] = &adrs.b;
    let mut n = 3usize;
    for &s in msg_slices {
        slices[n] = s;
        n += 1;
    }
    let full = sol_sha256_slices(&slices[..n]);
    let mut out = [0u8; 16];
    out.copy_from_slice(&full[0..16]);
    out
}

/// FIPS 205 §11.2.1 `H_msg(R, PK.seed, PK.root, M')` with `m = 30` via MGF1-SHA-256.
/// Uses pure SLH-DSA domain prefix `M' = 0x00 || 0x00 || M` (empty context `ctx = ""`).
fn h_msg_128s(r: &[u8; 16], pk_seed: &[u8; 16], pk_root: &[u8; 16], msg: &[u8]) -> [u8; SLH_M] {
    let dom = [0u8, 0u8];
    let inner = sol_sha256_slices(&[r, pk_seed, pk_root, &dom, msg]);
    let ctr0 = 0u32.to_be_bytes();
    let blk0 = sol_sha256_slices(&[r, pk_seed, &inner, &ctr0]);
    let mut out = [0u8; SLH_M];
    out.copy_from_slice(&blk0[0..SLH_M]);
    out
}

/// FIPS 205 Algorithm 4 `base_2^b` specialized for `b = 4` (WOTS+ nibbles + 3-nibble checksum).
fn wots_digits(msg16: &[u8; 16]) -> [u8; SLH_LEN] {
    let mut d = [0u8; SLH_LEN];
    let mut csum: u32 = 0;
    for i in 0..16 {
        let hi = msg16[i] >> 4;
        let lo = msg16[i] & 0x0F;
        d[2 * i] = hi;
        d[2 * i + 1] = lo;
        csum += (15 - hi as u32) + (15 - lo as u32);
    }
    // len2 = 3 nibbles of `csum` (left-shifted by 4 -> 12 bits)
    d[32] = ((csum >> 8) & 0x0F) as u8;
    d[33] = ((csum >> 4) & 0x0F) as u8;
    d[34] = (csum & 0x0F) as u8;
    d
}

/// FIPS 205 Algorithm 5 `chain(X, i, s, PK.seed, ADRS)`.
fn wots_chain(
    mut x: [u8; 16],
    start: u32,
    steps: u32,
    pk_seed: &[u8; 16],
    adrs: &mut AdrsC,
) -> [u8; 16] {
    for j in start..(start + steps) {
        adrs.set_hash_or_index(j);
        x = sha2_tweak(pk_seed, adrs, &[&x]);
    }
    x
}

/// FIPS 205 Algorithm 8 `wots_pkFromSig`.
fn wots_pk_from_sig(
    sig_wots: &[u8],
    msg16: &[u8; 16],
    pk_seed: &[u8; 16],
    layer: u8,
    tree: u64,
    keypair: u32,
) -> [u8; 16] {
    let digits = wots_digits(msg16);
    let mut adrs = AdrsC::new();
    adrs.set_layer(layer);
    adrs.set_tree(tree);
    adrs.set_type_and_clear(ADRS_WOTS_HASH);
    adrs.set_keypair(keypair);

    let mut tmp = [0u8; SLH_LEN * SLH_N];
    for i in 0..SLH_LEN {
        adrs.set_chain_or_height(i as u32);
        let mut node = [0u8; 16];
        node.copy_from_slice(&sig_wots[i * 16..(i + 1) * 16]);
        let d = digits[i] as u32;
        let ep = wots_chain(node, d, (SLH_W as u32 - 1) - d, pk_seed, &mut adrs);
        tmp[i * 16..(i + 1) * 16].copy_from_slice(&ep);
    }

    let mut pk_adrs = AdrsC::new();
    pk_adrs.set_layer(layer);
    pk_adrs.set_tree(tree);
    pk_adrs.set_type_and_clear(ADRS_WOTS_PK);
    pk_adrs.set_keypair(keypair);
    sha2_tweak(pk_seed, &pk_adrs, &[&tmp])
}

/// FIPS 205 Algorithm 17 `fors_pkFromSig` for `k = 14, a = 12`.
fn fors_pk_from_sig(
    sig_fors: &[u8],
    md21: &[u8],
    pk_seed: &[u8; 16],
    tree: u64,
    keypair: u32,
) -> [u8; 16] {
    let mut roots = [0u8; SLH_K * SLH_N];
    let mut adrs = AdrsC::new();
    adrs.set_layer(0);
    adrs.set_tree(tree);
    adrs.set_type_and_clear(ADRS_FORS_TREE);
    adrs.set_keypair(keypair);

    let mut bit_pos = 0usize;
    let tree_stride = (1 + SLH_A) * SLH_N; // 208 bytes per FORS tree

    for i in 0..SLH_K {
        // Extract 12-bit big-endian index (FIPS 205 Algorithm 4 `base_2^b` with b = 12)
        let mut idx: u32 = 0;
        for _ in 0..SLH_A {
            let byte = md21[bit_pos >> 3];
            let bit = (byte >> (7 - (bit_pos & 7))) & 1;
            idx = (idx << 1) | (bit as u32);
            bit_pos += 1;
        }
        let base = i * tree_stride;
        let sk_slice = &sig_fors[base..base + SLH_N];
        let mut node_idx = (i as u32) * (1u32 << SLH_A) + idx;
        adrs.set_chain_or_height(0);
        adrs.set_hash_or_index(node_idx);
        let mut node = sha2_tweak(pk_seed, &adrs, &[sk_slice]);

        for lvl in 0..SLH_A {
            let sib = &sig_fors[base + (1 + lvl) * SLH_N..base + (2 + lvl) * SLH_N];
            adrs.set_chain_or_height((lvl + 1) as u32);
            let is_right = (idx >> lvl) & 1;
            node_idx >>= 1;
            adrs.set_hash_or_index(node_idx);
            node = if is_right == 0 {
                sha2_tweak(pk_seed, &adrs, &[&node, sib])
            } else {
                sha2_tweak(pk_seed, &adrs, &[sib, &node])
            };
        }
        roots[i * SLH_N..(i + 1) * SLH_N].copy_from_slice(&node);
    }

    let mut pk_adrs = AdrsC::new();
    pk_adrs.set_layer(0);
    pk_adrs.set_tree(tree);
    pk_adrs.set_type_and_clear(ADRS_FORS_ROOTS);
    pk_adrs.set_keypair(keypair);
    sha2_tweak(pk_seed, &pk_adrs, &[&roots])
}

/// FIPS 205 Algorithm 10 `xmss_pkFromSig` for subtree height `h' = 9`.
fn xmss_pk_from_sig(
    idx_leaf: u32,
    sig_xmss: &[u8],
    msg16: &[u8; 16],
    pk_seed: &[u8; 16],
    layer: u8,
    tree: u64,
) -> [u8; 16] {
    let wots_bytes = SLH_LEN * SLH_N; // 560 bytes
    let mut node = wots_pk_from_sig(&sig_xmss[0..wots_bytes], msg16, pk_seed, layer, tree, idx_leaf);

    let mut adrs = AdrsC::new();
    adrs.set_layer(layer);
    adrs.set_tree(tree);
    adrs.set_type_and_clear(ADRS_TREE);

    let mut cur_idx = idx_leaf;
    for lvl in 0..SLH_HP {
        let sib = &sig_xmss[wots_bytes + lvl * SLH_N..wots_bytes + (lvl + 1) * SLH_N];
        adrs.set_chain_or_height((lvl + 1) as u32);
        let is_right = (idx_leaf >> lvl) & 1;
        cur_idx >>= 1;
        adrs.set_hash_or_index(cur_idx);
        node = if is_right == 0 {
            sha2_tweak(pk_seed, &adrs, &[&node, sib])
        } else {
            sha2_tweak(pk_seed, &adrs, &[sib, &node])
        };
    }
    node
}

/// On-chain `no_std` NIST FIPS 205 `SLH-DSA-SHA2-128s` stateless recovery verifier.
/// `recovery_root` is the exact 32-byte SLH-DSA public key (`PK.seed[16] || PK.root[16]`).
pub struct SlhDsaSha2_128sRecoveryVerifier;

impl RecoveryVerifier for SlhDsaSha2_128sRecoveryVerifier {
    fn verify_recovery(
        &self,
        recovery_root: &[u8; 32],
        recovery_msg: &[u8; 32],
        proof: &[u8],
    ) -> bool {
        if proof.len() != SLH_SIG_LEN {
            return false;
        }
        let mut pk_seed = [0u8; 16];
        let mut pk_root = [0u8; 16];
        pk_seed.copy_from_slice(&recovery_root[0..16]);
        pk_root.copy_from_slice(&recovery_root[16..32]);

        let mut r = [0u8; 16];
        r.copy_from_slice(&proof[0..16]);
        let digest = h_msg_128s(&r, &pk_seed, &pk_root, recovery_msg);

        // Split 30-byte digest: md (21 B) | idx_tree (7 B -> 54 bits) | idx_leaf (2 B -> 9 bits)
        let md = &digest[0..21];
        let mut idx_tree: u64 = 0;
        for &b in &digest[21..28] {
            idx_tree = (idx_tree << 8) | (b as u64);
        }
        idx_tree &= (1u64 << (SLH_H - SLH_HP)) - 1; // 54 bits
        let idx_leaf = (((digest[28] as u32) << 8) | (digest[29] as u32)) & ((1u32 << SLH_HP) - 1);

        let fors_len = SLH_K * (1 + SLH_A) * SLH_N; // 2,912 B
        let sig_fors = &proof[16..16 + fors_len];
        let mut cur_root = fors_pk_from_sig(sig_fors, md, &pk_seed, idx_tree, idx_leaf);

        let xmss_len = (SLH_LEN + SLH_HP) * SLH_N; // 704 B
        let ht_base = 16 + fors_len;
        let mut t = idx_tree;
        let mut l = idx_leaf;
        for layer in 0..SLH_D {
            let sig_xmss = &proof[ht_base + layer * xmss_len..ht_base + (layer + 1) * xmss_len];
            cur_root = xmss_pk_from_sig(l, sig_xmss, &cur_root, &pk_seed, layer as u8, t);
            l = (t & ((1u64 << SLH_HP) - 1)) as u32;
            t >>= SLH_HP;
        }
        cur_root == pk_root
    }
}

/* ==================== Off-Chain NIST FIPS 205 SLH-DSA-SHA2-128s Keygen & Signer (`std`) ==================== */
#[cfg(feature = "std")]
pub struct SlhDsaSha2_128sSigner {
    pub sk_seed: [u8; 16],
    pub sk_prf: [u8; 16],
    pub pk_seed: [u8; 16],
    pub pk_root: [u8; 16],
}

#[cfg(feature = "std")]
impl SlhDsaSha2_128sSigner {
    fn prf(pk_seed: &[u8; 16], sk_seed: &[u8; 16], adrs: &AdrsC) -> [u8; 16] {
        let full = crate::sha256::sha256_slices_ref(&[pk_seed, &ZERO_PAD_48, &adrs.b, sk_seed]);
        let mut out = [0u8; 16];
        out.copy_from_slice(&full[0..16]);
        out
    }

    fn sha2_tweak_offchain(pk_seed: &[u8; 16], adrs: &AdrsC, msg_slices: &[&[u8]]) -> [u8; 16] {
        let mut slices: [&[u8]; 6] = [&[]; 6];
        slices[0] = pk_seed;
        slices[1] = &ZERO_PAD_48;
        slices[2] = &adrs.b;
        let mut n = 3usize;
        for &s in msg_slices {
            slices[n] = s;
            n += 1;
        }
        let full = crate::sha256::sha256_slices_ref(&slices[..n]);
        let mut out = [0u8; 16];
        out.copy_from_slice(&full[0..16]);
        out
    }

    fn wots_chain_offchain(
        mut x: [u8; 16],
        start: u32,
        steps: u32,
        pk_seed: &[u8; 16],
        adrs: &mut AdrsC,
    ) -> [u8; 16] {
        for j in start..(start + steps) {
            adrs.set_hash_or_index(j);
            x = Self::sha2_tweak_offchain(pk_seed, adrs, &[&x]);
        }
        x
    }

    fn wots_pk_gen(pk_seed: &[u8; 16], sk_seed: &[u8; 16], layer: u8, tree: u64, kp: u32) -> [u8; 16] {
        let mut prf_adrs = AdrsC::new();
        prf_adrs.set_layer(layer);
        prf_adrs.set_tree(tree);
        prf_adrs.set_type_and_clear(ADRS_WOTS_PRF);
        prf_adrs.set_keypair(kp);

        let mut ch_adrs = AdrsC::new();
        ch_adrs.set_layer(layer);
        ch_adrs.set_tree(tree);
        ch_adrs.set_type_and_clear(ADRS_WOTS_HASH);
        ch_adrs.set_keypair(kp);

        let mut tmp = [0u8; SLH_LEN * SLH_N];
        for i in 0..SLH_LEN {
            prf_adrs.set_chain_or_height(i as u32);
            let sk = Self::prf(pk_seed, sk_seed, &prf_adrs);
            ch_adrs.set_chain_or_height(i as u32);
            let ep = Self::wots_chain_offchain(sk, 0, SLH_W as u32 - 1, pk_seed, &mut ch_adrs);
            tmp[i * 16..(i + 1) * 16].copy_from_slice(&ep);
        }
        let mut pk_adrs = AdrsC::new();
        pk_adrs.set_layer(layer);
        pk_adrs.set_tree(tree);
        pk_adrs.set_type_and_clear(ADRS_WOTS_PK);
        pk_adrs.set_keypair(kp);
        Self::sha2_tweak_offchain(pk_seed, &pk_adrs, &[&tmp])
    }

    fn xmss_build_and_sign(
        pk_seed: &[u8; 16],
        sk_seed: &[u8; 16],
        layer: u8,
        tree: u64,
        sign_leaf_and_msg: Option<(u32, &[u8; 16])>,
    ) -> ([u8; 16], std::vec::Vec<u8>) {
        let n_leaves = 1usize << SLH_HP; // 512
        let mut lvl = std::vec::Vec::with_capacity(n_leaves);
        for kp in 0..n_leaves as u32 {
            lvl.push(Self::wots_pk_gen(pk_seed, sk_seed, layer, tree, kp));
        }

        let mut sig = std::vec::Vec::new();
        if let Some((leaf_idx, msg16)) = sign_leaf_and_msg {
            let digits = wots_digits(msg16);
            let mut prf_adrs = AdrsC::new();
            prf_adrs.set_layer(layer);
            prf_adrs.set_tree(tree);
            prf_adrs.set_type_and_clear(ADRS_WOTS_PRF);
            prf_adrs.set_keypair(leaf_idx);

            let mut ch_adrs = AdrsC::new();
            ch_adrs.set_layer(layer);
            ch_adrs.set_tree(tree);
            ch_adrs.set_type_and_clear(ADRS_WOTS_HASH);
            ch_adrs.set_keypair(leaf_idx);

            for i in 0..SLH_LEN {
                prf_adrs.set_chain_or_height(i as u32);
                let sk = Self::prf(pk_seed, sk_seed, &prf_adrs);
                ch_adrs.set_chain_or_height(i as u32);
                let s = Self::wots_chain_offchain(sk, 0, digits[i] as u32, pk_seed, &mut ch_adrs);
                sig.extend_from_slice(&s);
            }
        }

        let mut adrs = AdrsC::new();
        adrs.set_layer(layer);
        adrs.set_tree(tree);
        adrs.set_type_and_clear(ADRS_TREE);

        let mut idx = sign_leaf_and_msg.map(|(l, _)| l as usize).unwrap_or(0);
        for h in 0..SLH_HP {
            if sign_leaf_and_msg.is_some() {
                sig.extend_from_slice(&lvl[idx ^ 1]);
                idx >>= 1;
            }
            adrs.set_chain_or_height((h + 1) as u32);
            let mut next = std::vec::Vec::with_capacity(lvl.len() / 2);
            for j in 0..(lvl.len() / 2) {
                adrs.set_hash_or_index(j as u32);
                next.push(Self::sha2_tweak_offchain(pk_seed, &adrs, &[&lvl[2 * j], &lvl[2 * j + 1]]));
            }
            lvl = next;
        }
        (lvl[0], sig)
    }

    /// Generate a real FIPS 205 `SLH-DSA-SHA2-128s` keypair (32-byte public key).
    pub fn keygen(sk_seed: [u8; 16], sk_prf: [u8; 16], pk_seed: [u8; 16]) -> Self {
        let (pk_root, _) = Self::xmss_build_and_sign(&pk_seed, &sk_seed, (SLH_D - 1) as u8, 0, None);
        Self {
            sk_seed,
            sk_prf,
            pk_seed,
            pk_root,
        }
    }

    pub fn public_key_32(&self) -> [u8; 32] {
        let mut pk = [0u8; 32];
        pk[0..16].copy_from_slice(&self.pk_seed);
        pk[16..32].copy_from_slice(&self.pk_root);
        pk
    }

    /// Produce a real 7,856-byte NIST FIPS 205 `SLH-DSA-SHA2-128s` stateless signature.
    pub fn sign(&self, msg: &[u8], opt_rand: [u8; 16]) -> [u8; SLH_SIG_LEN] {
        // Exact NIST FIPS 205 §11.2.1 PRF_msg(SK.prf, opt_rand, M') = Trunc_16(HMAC-SHA-256(SK.prf, opt_rand || 0x00 || 0x00 || msg))
        let dom = [0u8, 0u8];
        let r_full = crate::sha256::hmac_sha256_ref(&self.sk_prf, &[&opt_rand, &dom, msg]);
        let mut r = [0u8; 16];
        r.copy_from_slice(&r_full[0..16]);

        let inner = crate::sha256::sha256_slices_ref(&[&r, &self.pk_seed, &self.pk_root, &dom, msg]);
        let ctr0 = 0u32.to_be_bytes();
        let blk0 = crate::sha256::sha256_slices_ref(&[&r, &self.pk_seed, &inner, &ctr0]);
        let mut digest = [0u8; SLH_M];
        digest.copy_from_slice(&blk0[0..SLH_M]);

        let md = &digest[0..21];
        let mut idx_tree: u64 = 0;
        for &b in &digest[21..28] {
            idx_tree = (idx_tree << 8) | (b as u64);
        }
        idx_tree &= (1u64 << (SLH_H - SLH_HP)) - 1;
        let idx_leaf = (((digest[28] as u32) << 8) | (digest[29] as u32)) & ((1u32 << SLH_HP) - 1);

        let mut sig = std::vec::Vec::with_capacity(SLH_SIG_LEN);
        sig.extend_from_slice(&r);

        // 1. FORS sign (14 trees of height 12 = 4,096 leaves each)
        let mut fors_roots = [0u8; SLH_K * SLH_N];
        let mut bit_pos = 0usize;
        let mut prf_adrs = AdrsC::new();
        prf_adrs.set_layer(0);
        prf_adrs.set_tree(idx_tree);
        prf_adrs.set_type_and_clear(ADRS_FORS_PRF);
        prf_adrs.set_keypair(idx_leaf);

        let mut tree_adrs = AdrsC::new();
        tree_adrs.set_layer(0);
        tree_adrs.set_tree(idx_tree);
        tree_adrs.set_type_and_clear(ADRS_FORS_TREE);
        tree_adrs.set_keypair(idx_leaf);

        let fors_leaves = 1usize << SLH_A; // 4,096
        for i in 0..SLH_K {
            let mut leaf_idx: usize = 0;
            for _ in 0..SLH_A {
                let byte = md[bit_pos >> 3];
                let bit = (byte >> (7 - (bit_pos & 7))) & 1;
                leaf_idx = (leaf_idx << 1) | (bit as usize);
                bit_pos += 1;
            }
            let base_idx = (i as u32) * (fors_leaves as u32);
            let mut lvl = std::vec::Vec::with_capacity(fors_leaves);
            let mut chosen_sk = [0u8; 16];
            tree_adrs.set_chain_or_height(0);
            for j in 0..fors_leaves {
                let g_idx = base_idx + (j as u32);
                prf_adrs.set_hash_or_index(g_idx);
                let sk = Self::prf(&self.pk_seed, &self.sk_seed, &prf_adrs);
                if j == leaf_idx {
                    chosen_sk = sk;
                }
                tree_adrs.set_hash_or_index(g_idx);
                lvl.push(Self::sha2_tweak_offchain(&self.pk_seed, &tree_adrs, &[&sk]));
            }
            sig.extend_from_slice(&chosen_sk);

            let mut cur = leaf_idx;
            let mut base_cur = base_idx;
            for h in 0..SLH_A {
                sig.extend_from_slice(&lvl[cur ^ 1]);
                cur >>= 1;
                base_cur >>= 1;
                tree_adrs.set_chain_or_height((h + 1) as u32);
                let mut next = std::vec::Vec::with_capacity(lvl.len() / 2);
                for j in 0..(lvl.len() / 2) {
                    tree_adrs.set_hash_or_index(base_cur + j as u32);
                    next.push(Self::sha2_tweak_offchain(&self.pk_seed, &tree_adrs, &[&lvl[2 * j], &lvl[2 * j + 1]]));
                }
                lvl = next;
            }
            fors_roots[i * SLH_N..(i + 1) * SLH_N].copy_from_slice(&lvl[0]);
        }

        let mut pk_adrs = AdrsC::new();
        pk_adrs.set_layer(0);
        pk_adrs.set_tree(idx_tree);
        pk_adrs.set_type_and_clear(ADRS_FORS_ROOTS);
        pk_adrs.set_keypair(idx_leaf);
        let mut cur_msg = Self::sha2_tweak_offchain(&self.pk_seed, &pk_adrs, &[&fors_roots]);

        // 2. Hypertree sign (7 layers of height 9 XMSS subtrees)
        let mut t = idx_tree;
        let mut l = idx_leaf;
        for layer in 0..SLH_D {
            let (root, xmss_sig) =
                Self::xmss_build_and_sign(&self.pk_seed, &self.sk_seed, layer as u8, t, Some((l, &cur_msg)));
            sig.extend_from_slice(&xmss_sig);
            cur_msg = root;
            l = (t & ((1u64 << SLH_HP) - 1)) as u32;
            t >>= SLH_HP;
        }
        assert_eq!(cur_msg, self.pk_root);
        assert_eq!(sig.len(), SLH_SIG_LEN);
        let mut out = [0u8; SLH_SIG_LEN];
        out.copy_from_slice(&sig);
        out
    }
}
