//! Exact 498-byte SirWOTS Wire Format (29/25/302 Explicit-Randomizer Baseline)
//!
//! Layout:
//!   [0..2)     : 2-byte header (byte 0 = scheme_id 0x53 'S', byte 1 = lane_id)
//!   [2..18)    : 16-byte successor public root (`next_pk`)
//!   [18..34)   : 16-byte explicit signer randomizer (`salt`)
//!   [34..498)  : 29 × 16-byte chain openings (`464 B`)
//!   Total      : 498 bytes exact!

use crate::codec::SIRWOTS_L;

pub const SIRWOTS_SCHEME_ID: u8 = 0x53; // 'S' for SirWOTS-29-25-302-SHA256
pub const SIRWOTS_AUTH_LEN: usize = 2 + 16 + 16 + SIRWOTS_L * 16; // 498 bytes exact

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SirWotsAuth {
    pub scheme_id: u8,
    pub lane_id: u8,
    pub next_pk: [u8; 16],
    pub salt: [u8; 16],
    pub openings: [[u8; 16]; SIRWOTS_L],
}

impl SirWotsAuth {
    pub fn to_bytes(&self) -> [u8; SIRWOTS_AUTH_LEN] {
        let mut out = [0u8; SIRWOTS_AUTH_LEN];
        out[0] = self.scheme_id;
        out[1] = self.lane_id;
        out[2..18].copy_from_slice(&self.next_pk);
        out[18..34].copy_from_slice(&self.salt);
        for i in 0..SIRWOTS_L {
            let off = 34 + i * 16;
            out[off..off + 16].copy_from_slice(&self.openings[i]);
        }
        out
    }

    pub fn from_bytes(raw: &[u8]) -> Option<Self> {
        if raw.len() != SIRWOTS_AUTH_LEN || raw[0] != SIRWOTS_SCHEME_ID {
            return None;
        }
        let mut next_pk = [0u8; 16];
        let mut salt = [0u8; 16];
        next_pk.copy_from_slice(&raw[2..18]);
        salt.copy_from_slice(&raw[18..34]);
        let mut openings = [[0u8; 16]; SIRWOTS_L];
        for i in 0..SIRWOTS_L {
            let off = 34 + i * 16;
            openings[i].copy_from_slice(&raw[off..off + 16]);
        }
        Some(Self {
            scheme_id: raw[0],
            lane_id: raw[1],
            next_pk,
            salt,
            openings,
        })
    }
}
