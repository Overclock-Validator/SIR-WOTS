//! Assemble disposable instructions for the loopback validator integration test.
use sirwots_solana_wallet::recovery::ColdXmssRecoverySigner;
use sirwots_solana_wallet::signer::SirWotsClientSigner;
use sirwots_solana_wallet::solana_program::{
    compute_cpi_action_hash, CpiAccountMeta, IX_AUTHORIZE_AND_EXECUTE, IX_INITIALIZE,
    IX_RECOVER_WALLET, IX_RENEW_EXPIRED_LANE,
};
use sirwots_solana_wallet::wallet::{compute_recovery_message, SirWotsWalletAccount, WalletAction};
use std::io::{self, Read};

fn emit(label: &str, bytes: &[u8]) {
    print!("{label} ");
    for byte in bytes {
        print!("{byte:02x}");
    }
    println!();
}

fn main() {
    // The driver supplies fresh secrets on stdin. No real wallet keys are required.
    let mut input = io::stdin().lock();
    let mut take32 = || {
        let mut bytes = [0; 32];
        input.read_exact(&mut bytes).unwrap();
        bytes
    };
    let state_key = take32();
    let vault = take32();
    let recipient = take32();
    let mut signer = SirWotsClientSigner::new(take32(), 1, state_key);
    let cold = ColdXmssRecoverySigner::generate(take32(), 1, state_key);
    let mut bump = [0];
    input.read_exact(&mut bump).unwrap();

    let roots = |epoch| {
        std::array::from_fn::<_, 4, _>(|lane| signer.derive_keypair(lane as u8, epoch, 0).1)
    };
    let initial = roots(0);
    let replacement = roots(1);
    let limit = 1_000_000_000u64;
    let mut wallet =
        SirWotsWalletAccount::init(1, state_key, cold.recovery_root(), limit, &initial).unwrap();
    emit(
        "initialize",
        &[
            &[IX_INITIALIZE, bump[0]][..],
            &1u32.to_be_bytes(),
            &cold.recovery_root(),
            &limit.to_be_bytes(),
            &[4],
            &initial.concat(),
        ]
        .concat(),
    );

    let amount = 10_000u64;
    let transfer = [&2u32.to_le_bytes()[..], &amount.to_le_bytes()].concat();
    let accounts = [
        CpiAccountMeta {
            pubkey: vault,
            is_writable: true,
            is_signer: true,
        },
        CpiAccountMeta {
            pubkey: recipient,
            is_writable: true,
            is_signer: false,
        },
    ];
    let action_hash = compute_cpi_action_hash(amount, &[0; 32], &accounts, &transfer).unwrap();
    for generation in 0..6 {
        let renew = generation == 5;
        let expiry_slot: u64 = if renew { 0 } else { u64::MAX };
        let action = WalletAction {
            expiry_slot,
            amount_lamports: amount,
            action_hash,
        };
        let auth = signer
            .sign_action(&wallet, 0, generation, [0; 16], &action)
            .unwrap();
        if renew {
            emit(
                "renew",
                &[
                    &[IX_RENEW_EXPIRED_LANE][..],
                    &auth,
                    &expiry_slot.to_be_bytes(),
                    &amount.to_be_bytes(),
                    &action_hash,
                ]
                .concat(),
            );
        } else {
            emit(
                "execute",
                &[
                    &[IX_AUTHORIZE_AND_EXECUTE][..],
                    &auth,
                    &expiry_slot.to_be_bytes(),
                    &amount.to_be_bytes(),
                    &[0; 32],
                    &[2, 3, 1],
                    &transfer,
                ]
                .concat(),
            );
            wallet.authorize_and_execute(&auth, &action, 0).unwrap();
        }
    }
    let message = compute_recovery_message(1, &state_key, 1, &replacement);
    let proof = cold.sign_recovery(0, [0; 16], &message);
    emit(
        "recover",
        &[
            &[IX_RECOVER_WALLET][..],
            &proof,
            &[4],
            &replacement.concat(),
        ]
        .concat(),
    );
}
