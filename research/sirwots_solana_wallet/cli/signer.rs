//! Host-side signing helper for the devnet CLI. Secrets are supplied on stdin.
use sirwots_solana_wallet::recovery::ColdXmssRecoverySigner;
use sirwots_solana_wallet::signer::{FileSigningJournal, SirWotsClientSigner};
use sirwots_solana_wallet::solana_program::{
    compute_cpi_action_hash, unpack_wallet_account, CpiAccountMeta, IX_INITIALIZE,
};
use sirwots_solana_wallet::wallet::WalletAction;
use std::io::{self, Read, Write};

fn take<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut out = [0; N];
    input.read_exact(&mut out)?;
    Ok(out)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or("missing operation")?;
    let mut input = io::stdin().lock();
    let seed = take(&mut input)?;
    let state = take(&mut input)?;
    let network = u32::from_be_bytes(take(&mut input)?);
    let mut output = io::stdout().lock();
    match mode.as_str() {
        "init" => {
            let cold_seed = take(&mut input)?;
            let bump: [u8; 1] = take(&mut input)?;
            let hot = SirWotsClientSigner::new(seed, network, state);
            let cold = ColdXmssRecoverySigner::generate(cold_seed, network, state);
            let root = hot.derive_keypair(0, 0, 0).1;
            output.write_all(
                &[
                    &[IX_INITIALIZE, bump[0]][..],
                    &network.to_be_bytes(),
                    &cold.recovery_root(),
                    &u64::MAX.to_be_bytes(),
                    &[1],
                    &root,
                ]
                .concat(),
            )?;
        }
        "sign" => {
            let journal = FileSigningJournal::open(args.next().ok_or("missing journal")?)?;
            let mut signer = SirWotsClientSigner::with_journal(seed, network, state, journal);
            let vault = take(&mut input)?;
            let recipient = take(&mut input)?;
            let flags: [u8; 1] = take(&mut input)?;
            let amount = u64::from_be_bytes(take(&mut input)?);
            let expiry_slot = u64::from_be_bytes(take(&mut input)?);
            let snapshot: [u8; 120] = take(&mut input)?;
            let (wallet, _) = unpack_wallet_account(&snapshot).map_err(|_| "invalid account")?;
            let generation = wallet.lanes[0].gen;
            if generation == u64::MAX || wallet.recovery_epoch != 0 {
                return Err("unsupported epoch or exhausted generation".into());
            }
            let metas = [
                CpiAccountMeta {
                    pubkey: vault,
                    is_writable: true,
                    is_signer: true,
                },
                CpiAccountMeta {
                    pubkey: recipient,
                    is_writable: true,
                    is_signer: flags[0] != 0,
                },
            ];
            let transfer = [&2u32.to_le_bytes()[..], &amount.to_le_bytes()].concat();
            let action_hash = compute_cpi_action_hash(amount, &[0; 32], &metas, &transfer)
                .map_err(|_| "invalid transfer accounts")?;
            let action = WalletAction {
                amount_lamports: amount,
                expiry_slot,
                action_hash,
            };
            let auth = signer.sign_action(&wallet, 0, generation, [0; 16], &action)?;
            output.write_all(&auth)?;
            output.write_all(&action_hash)?;
        }
        _ => return Err("unknown operation".into()),
    }
    Ok(())
}
