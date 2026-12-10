//! Generate disposable authorizations for the validator integration client.
use sirwots_solana_wallet::solana_program::*;
use sirwots_solana_wallet::windowed::{
    signer::DurableDualWindowSigner, ChainMode, DualWindowAuth, DW2_WIRE_ROLLOVER_LEN,
};
use std::io::{self, Read};

fn emit(label: &str, data: &[u8]) {
    print!("{label} ");
    for b in data {
        print!("{b:02x}");
    }
    println!();
}

fn payment(amount: u64, vault: [u8; 32], recipient: [u8; 32]) -> ([u8; 32], Vec<u8>) {
    let cpi = [&2u32.to_le_bytes()[..], &amount.to_le_bytes()].concat();
    let accounts = [
        CpiAccountMeta {
            pubkey: vault,
            is_signer: true,
            is_writable: true,
        },
        CpiAccountMeta {
            pubkey: recipient,
            is_signer: false,
            is_writable: true,
        },
    ];
    (
        compute_cpi_action_hash(amount, &[0; 32], &accounts, &cpi).unwrap(),
        cpi,
    )
}

fn execute(label: &str, auth: &DualWindowAuth, amount: u64, cpi: &[u8]) {
    let mut wire = [0; DW2_WIRE_ROLLOVER_LEN];
    let n = auth.write_wire_bytes(&mut wire).unwrap();
    emit(
        label,
        &[
            &[IX_DW2_AUTHORIZE_EXECUTE][..],
            &(n as u16).to_be_bytes(),
            &wire[..n],
            &auth.expiry_slot.to_be_bytes(),
            &amount.to_be_bytes(),
            &[0; 32],
            &[2, 3, 1],
            cpi,
        ]
        .concat(),
    );
}

fn main() {
    let mut stdin = io::stdin().lock();
    let mut key = || {
        let mut k = [0; 32];
        stdin.read_exact(&mut k).unwrap();
        k
    };
    let (state, vault, alice, bob, seed, cold_key) = (key(), key(), key(), key(), key(), key());
    let mut tail = [0; 13];
    stdin.read_exact(&mut tail).unwrap();
    let bump = tail[0];
    let network = u32::from_be_bytes(tail[1..5].try_into().unwrap());
    let expiry = u64::from_be_bytes(tail[5..].try_into().unwrap());
    let path = std::env::args_os().nth(1).unwrap();
    let mode = ChainMode::SolanaExpiry;
    let mut signer = DurableDualWindowSigner::open(mode, seed, network, state, 0, &path).unwrap();
    let w0 = signer.build_window(0);
    let w1 = signer.build_window(1);
    let w2 = signer.build_window(2);
    let w3 = signer.build_window(3);
    emit(
        "init",
        &[
            &[IX_DW2_INIT, 1, bump][..],
            &network.to_be_bytes(),
            &cold_key,
            &w0.root,
            &w1.root,
        ]
        .concat(),
    );
    let amount = 10_000_000;
    let (a, ca) = payment(amount, vault, alice);
    let (b, cb) = payment(amount, vault, bob);
    let (r, cr) = payment(amount + 1, vault, alice);
    // The loopback regression client runs this fixture twice with disposable keys.
    // On an independent journal, produce a valid control using leaf 0 for slot 1.
    if std::env::args_os().nth(2).as_deref() == Some(std::ffi::OsStr::new("--local-spent-leaf-control")) {
        let control = signer.replace_payment(&w0, 1, false, [0; 16], 0, expiry, a, [0; 16]).unwrap();
        assert_eq!((control.leaf_idx, control.payment_slot), (0, 1));
        execute("spent_leaf", &control, amount, &ca);
        return;
    }
    let orig = signer
        .sign_payment(&w0, false, [0; 16], 0, expiry, a, [0; 16])
        .unwrap();
    let repl = signer
        .replace_payment(&w0, 0, false, [0; 16], 0, expiry, r, [0; 16])
        .unwrap();
    let second = signer
        .sign_payment(&w0, false, [0; 16], 0, expiry, b, [0; 16])
        .unwrap();
    execute("bob", &second, amount, &cb);
    execute("normal", &orig, amount, &ca);
    execute("replacement", &repl, amount + 1, &cr);
    let roll = signer
        .sign_payment(&w1, true, w2.root, 0, expiry, a, [0; 16])
        .unwrap();
    execute("rollover", &roll, amount, &ca);
    let rotate = signer
        .sign_rotation_only(&w1, w3.root, expiry, [0; 16])
        .unwrap();
    let mut wire = [0; DW2_WIRE_ROLLOVER_LEN];
    rotate.write_wire_bytes(&mut wire).unwrap();
    emit(
        "rotation",
        &[&[IX_DW2_ROTATION_ONLY][..], &wire, &expiry.to_be_bytes()].concat(),
    );
}
