//! Poseidon2 Merkle Tree (248-bit BabyBear `Digest8` nodes) used for:
//!   - Height-20 Shielded Note Commitment Tree (1,048,576 notes)
//!   - Height-16 Privacy Pools Association-Set Tree (Proof-of-Innocence)
//!   - FRI STARK LDE Trace & Folding Commitments

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use crate::babybear::Fp;
use crate::poseidon2::{poseidon2_compress8, Digest8};

/// Binary Merkle tree over `Digest8` leaves (power-of-two leaf count).
#[derive(Clone, Debug)]
pub struct MerkleTree {
    pub height: usize,
    /// `levels[0]` = leaves, `levels[height]` = `[root]`.
    pub levels: Vec<Vec<Digest8>>,
}

impl MerkleTree {
    pub fn from_leaves(leaves: Vec<Digest8>) -> Self {
        let n = leaves.len();
        assert!(n.is_power_of_two() && n >= 1);
        let height = n.trailing_zeros() as usize;
        let mut levels = Vec::with_capacity(height + 1);
        levels.push(leaves);
        for lvl in 0..height {
            let prev = &levels[lvl];
            let mut next = Vec::with_capacity(prev.len() / 2);
            for p in 0..(prev.len() / 2) {
                next.push(poseidon2_compress8(&prev[2 * p], &prev[2 * p + 1]));
            }
            levels.push(next);
        }
        Self { height, levels }
    }

    #[inline]
    pub fn root(&self) -> Digest8 {
        self.levels[self.height][0]
    }

    /// Return the Merkle cap at `cap_height` (a slice of `2^cap_height` sub-roots).
    pub fn cap(&self, cap_height: usize) -> Vec<Digest8> {
        let ch = cap_height.min(self.height);
        self.levels[self.height - ch].clone()
    }

    pub fn open(&self, mut idx: usize) -> Vec<Digest8> {
        let mut path = Vec::with_capacity(self.height);
        for lvl in 0..self.height {
            path.push(self.levels[lvl][idx ^ 1]);
            idx >>= 1;
        }
        path
    }

    /// Open only up to `cap_height` (omitting the top `cap_height` levels of every path!).
    pub fn open_to_cap(&self, mut idx: usize, cap_height: usize) -> Vec<Digest8> {
        let ch = cap_height.min(self.height);
        let steps = self.height - ch;
        let mut path = Vec::with_capacity(steps);
        for lvl in 0..steps {
            path.push(self.levels[lvl][idx ^ 1]);
            idx >>= 1;
        }
        path
    }

    pub fn verify(root: &Digest8, mut idx: usize, leaf: Digest8, path: &[Digest8]) -> bool {
        let mut cur = leaf;
        for sib in path {
            cur = if (idx & 1) == 0 {
                poseidon2_compress8(&cur, sib)
            } else {
                poseidon2_compress8(sib, &cur)
            };
            idx >>= 1;
        }
        cur == *root
    }

    /// Verify a Merkle opening against a Merkle cap (`cap.len() == 2^cap_height`).
    pub fn verify_to_cap(cap: &[Digest8], mut idx: usize, leaf: Digest8, path: &[Digest8]) -> bool {
        let mut cur = leaf;
        for sib in path {
            cur = if (idx & 1) == 0 {
                poseidon2_compress8(&cur, sib)
            } else {
                poseidon2_compress8(sib, &cur)
            };
            idx >>= 1;
        }
        idx < cap.len() && cur == cap[idx]
    }
}

/// Incremental sparse height-H Merkle tree (for height-20 shielded note pool without allocating 2^20 nodes).
#[derive(Clone, Debug)]
pub struct SparseNoteTree {
    pub height: usize,
    pub next_index: usize,
    pub zero_hashes: Vec<Digest8>,
    pub leaves: Vec<Digest8>,
}

impl SparseNoteTree {
    pub fn new(height: usize) -> Self {
        let mut zero_hashes = Vec::with_capacity(height + 1);
        let mut cur = [Fp::ZERO; 8];
        zero_hashes.push(cur);
        for _ in 0..height {
            cur = poseidon2_compress8(&cur, &cur);
            zero_hashes.push(cur);
        }
        Self {
            height,
            next_index: 0,
            zero_hashes,
            leaves: Vec::new(),
        }
    }

    pub fn append(&mut self, leaf: Digest8) -> usize {
        let idx = self.next_index;
        self.leaves.push(leaf);
        self.next_index += 1;
        idx
    }

    fn node_at(&self, lvl: usize, pos: usize) -> Digest8 {
        let span = 1usize << lvl;
        let start = pos * span;
        if start >= self.leaves.len() {
            return self.zero_hashes[lvl];
        }
        if lvl == 0 {
            return self.leaves[start];
        }
        let left = self.node_at(lvl - 1, 2 * pos);
        let right = self.node_at(lvl - 1, 2 * pos + 1);
        poseidon2_compress8(&left, &right)
    }

    pub fn root(&self) -> Digest8 {
        self.node_at(self.height, 0)
    }

    pub fn open(&self, mut idx: usize) -> Vec<Digest8> {
        let mut path = Vec::with_capacity(self.height);
        for lvl in 0..self.height {
            path.push(self.node_at(lvl, idx ^ 1));
            idx >>= 1;
        }
        path
    }
}
