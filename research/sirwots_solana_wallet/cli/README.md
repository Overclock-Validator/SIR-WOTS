# Try the SIR-WOTS wallet

This single-device CLI sends test SOL on Solana devnet, testnet or a local validator. Each wallet has a stable receiving address, one signing lane and a separate fee payer. After a finalized transfer, the receiving address stays the same and the signing generation increases by one.

## Build the client

Use macOS or Linux with Rust, Python 3.9 or newer, the Solana CLI, and a fee-payer keypair funded on the selected cluster. Run these commands from the repository root.

```sh
cd research/sirwots_solana_wallet
cargo build --release --example sirwots-wallet-signer
python3 -m venv target/wallet-venv
target/wallet-venv/bin/pip install solders==0.26.0
```

## Create a wallet and send a payment

Set `PROGRAM_ID` to the deployed wallet program and `PAYER` to the path of a test fee-payer keypair. A deployment can serve multiple wallets. Until a shared devnet deployment is announced, use the deployment instructions below. To get test SOL for the payer, use the [Solana faucet](https://faucet.solana.com/).

```sh
wallet() { target/wallet-venv/bin/python cli/wallet.py --payer "$PAYER" "$@"; }
wallet create --program "$PROGRAM_ID"
wallet address
```

Copy the printed **receive address** into `RECEIVE_ADDRESS`. Fund it, then send 0.002 test SOL to the public key in `RECIPIENT`. The CLI takes amounts in lamports (1 SOL = 1,000,000,000 lamports). The payer covers transaction fees. A previously unfunded recipient needs enough lamports to meet the cluster's minimum balance.

```sh
solana transfer --url devnet --keypair "$PAYER" --allow-unfunded-recipient "$RECEIVE_ADDRESS" 0.01
wallet send "$RECIPIENT" 2000000
wallet status
```

A finalized payment prints a Solana Explorer link on the public test clusters. The demo stores local keys and a signing journal in a private directory, defaulting to `~/.sirwots-devnet`. These files contain unencrypted test keys. Keep one active copy on one device. Restoring an earlier directory snapshot can reuse a one-time key. The CLI supports a single lane and SOL transfers; the protocol's cold-recovery instruction is outside this CLI.

## Retry a pending payment

If the process closes after signing or confirmation times out, reopen the same wallet directory and run:

```sh
wallet status
wallet retry
```

The CLI persists the recipient, amount and expiry before signing and the signed authorization before broadcasting. Concurrent clients using the same directory share a lock. Retry submits the original authorization while it is valid. Once its slot has expired, retry advances to the authorized successor key without transferring funds. Status reconciles finalized account state and reports whether the payment landed or the key was renewed. The default validity window is 180 slots.

## Deploy a test instance

With an installed Solana SBF toolchain and a funded devnet payer, build and deploy from the wallet crate directory:

```sh
cargo build-sbf --no-default-features --features solana-sbf
solana program deploy --url devnet --keypair "$PAYER" --use-rpc \
  --program-id target/deploy/sirwots_solana_wallet-keypair.json \
  target/deploy/sirwots_solana_wallet.so
PROGRAM_ID=$(solana-keygen pubkey target/deploy/sirwots_solana_wallet-keypair.json)
solana program show --url devnet "$PROGRAM_ID"
```

For a local trial, preload that binary in a fresh `solana-test-validator` with `--bpf-program "$PROGRAM_ID" target/deploy/sirwots_solana_wallet.so`. Fund the payer using the local faucet. Pass `--local --url http://127.0.0.1:8899 --wallet ~/.sirwots-local` before the wallet subcommand, and use the same local URL for funding the receiving address. For testnet, deploy there and use `--url https://api.testnet.solana.com --wallet ~/.sirwots-testnet`. The client binds every wallet to its cluster genesis hash and program ID.
