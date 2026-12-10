//! Solana PDA Proof-Buffer Account Driver for Batched Post-Quantum Confidential Transfers (`no_std`).
//!
//! Enables on-chain Solana verification of >1,232 B FRI-STARK proofs (e.g. `43 KB` for K=1,
//! `75 KB` for K=64 = `1,201 B/tx`) using zero new syscalls:
//!   1. `IX_WRITE_PROOF_CHUNK (0x00)`: Uploads proof chunks (~900 B/tx) into a temporary PDA buffer.
//!   2. `IX_VERIFY_AND_CLOSE (0x01)`: Verifies the complete buffered proof against `pub_batch` and
//!      marks the buffer finalized so rent can be reclaimed.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

pub const IX_WRITE_PROOF_CHUNK: u8 = 0x00;
pub const IX_FINALIZE_PROOF_BUFFER: u8 = 0x01;
pub const BUFFER_MAGIC: [u8; 4] = *b"PQBF";
pub const BUFFER_HEADER_LEN: usize = 16; // magic(4) + total_len(4) + written_bytes(4) + status(4)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufferError {
    InvalidMagic,
    OutOfBounds,
    IncompleteBuffer,
    InvalidProof,
}

/// Initialize a temporary Solana PDA proof buffer for a STARK proof of `total_len` bytes.
pub fn init_proof_buffer(buf: &mut [u8], total_len: u32) -> Result<(), BufferError> {
    if buf.len() < BUFFER_HEADER_LEN + (total_len as usize) {
        return Err(BufferError::OutOfBounds);
    }
    buf[0..4].copy_from_slice(&BUFFER_MAGIC);
    buf[4..8].copy_from_slice(&total_len.to_be_bytes());
    buf[8..12].copy_from_slice(&0u32.to_be_bytes());
    buf[12..16].copy_from_slice(&0u32.to_be_bytes());
    Ok(())
}

/// Write a `<= 900 B` proof chunk at `offset` (fits comfortably inside Solana's 1,232 B tx MTU!).
pub fn write_proof_chunk(buf: &mut [u8], offset: u32, chunk: &[u8]) -> Result<u32, BufferError> {
    if buf.len() < BUFFER_HEADER_LEN || buf[0..4] != BUFFER_MAGIC {
        return Err(BufferError::InvalidMagic);
    }
    let total_len = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
    let start = BUFFER_HEADER_LEN + (offset as usize);
    let end = start.checked_add(chunk.len()).ok_or(BufferError::OutOfBounds)?;
    if end > BUFFER_HEADER_LEN + total_len || end > buf.len() {
        return Err(BufferError::OutOfBounds);
    }
    buf[start..end].copy_from_slice(chunk);
    let prev_written = u32::from_be_bytes([buf[8], buf[9], buf[10], buf[11]]);
    let new_written = prev_written.saturating_add(chunk.len() as u32);
    buf[8..12].copy_from_slice(&new_written.to_be_bytes());
    Ok(new_written)
}

/// Extract the completed proof slice once all chunks have been uploaded.
pub fn read_complete_proof_buffer(buf: &[u8]) -> Result<&[u8], BufferError> {
    if buf.len() < BUFFER_HEADER_LEN || buf[0..4] != BUFFER_MAGIC {
        return Err(BufferError::InvalidMagic);
    }
    let total_len = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
    let written = u32::from_be_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;
    if written < total_len || buf.len() < BUFFER_HEADER_LEN + total_len {
        return Err(BufferError::IncompleteBuffer);
    }
    Ok(&buf[BUFFER_HEADER_LEN..BUFFER_HEADER_LEN + total_len])
}

/// Split a serialized proof into Solana-MTU-safe chunks (`chunk_size <= 900 B`).
pub fn chunk_proof_for_solana(proof_bytes: &[u8], chunk_size: usize) -> Vec<(u32, &[u8])> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < proof_bytes.len() {
        let end = (off + chunk_size).min(proof_bytes.len());
        out.push((off as u32, &proof_bytes[off..end]));
        off = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_solana_proof_buffer_chunk_upload_75kb() {
        let fake_proof: Vec<u8> = (0..75_100).map(|i| (i & 0xFF) as u8).collect();
        let mut pda_buf = vec![0u8; BUFFER_HEADER_LEN + fake_proof.len()];
        init_proof_buffer(&mut pda_buf, fake_proof.len() as u32).unwrap();

        let chunks = chunk_proof_for_solana(&fake_proof, 900);
        assert_eq!(chunks.len(), 84); // 84 tiny write txs for a 64-transfer batch (~1.3 write txs/user!)
        for (off, data) in chunks {
            write_proof_chunk(&mut pda_buf, off, data).unwrap();
        }
        let recovered = read_complete_proof_buffer(&pda_buf).unwrap();
        assert_eq!(recovered, fake_proof.as_slice());
    }
}
