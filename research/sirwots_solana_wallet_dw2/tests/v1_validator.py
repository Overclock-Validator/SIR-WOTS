"""Run the wallet lifecycle against a disposable loopback validator (solders 0.26)."""
import argparse
import base64
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.request import Request, urlopen

from solders.hash import Hash
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.pubkey import Pubkey
from solders.system_program import ID as SYSTEM, CreateAccountParams, TransferParams, create_account, transfer
from solders.transaction import Transaction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8899")
    parser.add_argument("--payer", required=True, type=Path, help="funded local test keypair")
    parser.add_argument("--program", required=True, type=Pubkey.from_string)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path, required=True, help="new private directory for test keys and finalized receipts")
    args = parser.parse_args()
    os.umask(0o077)
    args.run_dir.mkdir(mode=0o700)
    records = []
    endpoint = args.url
    payer = Keypair.from_json(args.payer.read_text())
    state = Keypair()
    vault, bump = Pubkey.find_program_address([b"sirwots_wallet", bytes(state.pubkey())], args.program)
    recipient_key = Keypair()
    recipient = recipient_key.pubkey()
    seed = os.urandom(64)
    (args.run_dir/"test-signer-seeds").write_bytes(seed)
    (args.run_dir/"state.json").write_text(state.to_json())
    (args.run_dir/"recipient.json").write_text(recipient_key.to_json())
    sample = subprocess.run(
        [args.fixture.resolve()], check=True, capture_output=True,
        input=bytes(state.pubkey()) + bytes(vault) + bytes(recipient) + seed + bytes([bump]),
    )

    def rpc(method, params):
        body = json.dumps(dict(jsonrpc="2.0", id=1, method=method, params=params)).encode()
        with urlopen(Request(endpoint, body, {"Content-Type": "application/json"}), timeout=10) as res:
            response = json.load(res)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["result"]

    def confirm(label, instructions, signers):
        block = rpc("getLatestBlockhash", [{"commitment": "confirmed"}])
        tx = Transaction.new_signed_with_payer(instructions, payer.pubkey(), signers,
                                               Hash.from_string(block["value"]["blockhash"]))
        wire = bytes(tx)
        sig = rpc("sendTransaction", [base64.b64encode(wire).decode(),
                                      {"encoding": "base64", "preflightCommitment": "confirmed"}])
        for _ in range(120):
            receipt = rpc("getTransaction", [sig, {"encoding": "json", "commitment": "confirmed"}])
            if receipt is None:
                time.sleep(0.25)
                continue
            meta = receipt["meta"]
            if meta["err"] is not None:
                raise RuntimeError((label, meta["err"], meta["logMessages"]))
            print(json.dumps(dict(operation=label, slot=receipt["slot"], signature=sig,
                                  transaction_bytes=len(wire), compute_units=meta["computeUnitsConsumed"],
                                  logs=meta["logMessages"])), flush=True)
            records.append(dict(operation=label, signature=sig))
            return meta
        raise RuntimeError(f"Timed out confirming {label}: {sig}")

    def balance(key):
        return rpc("getBalance", [str(key), {"commitment": "confirmed"}])["value"]

    def state_data():
        result = rpc("getAccountInfo", [str(state.pubkey()), {"commitment": "confirmed", "encoding": "base64"}])
        return base64.b64decode(result["value"]["data"][0])

    genesis = rpc("getGenesisHash", [])
    if not endpoint.startswith("http://127.0.0.1:") and genesis not in ("9mi4SxvrMwaErcAN9r8wAAsX8YTKedGNogzQCuhTZ7Nz", "4uhcVJyU9pJkvQyS88uRDiswHXSCkY3zQawwpjk2NsNY"):
        raise ValueError("unexpected cluster genesis")
    funding = 2_000_000
    confirm("fund", [transfer(TransferParams(from_pubkey=payer.pubkey(), to_pubkey=key, lamports=funding))
                     for key in [vault, recipient]], [payer])
    generation = 0
    for line in sample.stdout.decode().splitlines():
        label, raw = line.split()
        data = bytes.fromhex(raw)
        signers = [payer]
        instructions = []
        metas = [AccountMeta(state.pubkey(), label == "initialize", True)]
        if label == "initialize":
            rent = rpc("getMinimumBalanceForRentExemption", [192])
            instructions.append(create_account(CreateAccountParams(
                from_pubkey=payer.pubkey(), to_pubkey=state.pubkey(), lamports=rent,
                space=192, owner=args.program)))
            signers.append(state)
        if label == "execute":
            metas.extend([AccountMeta(vault, False, True), AccountMeta(recipient, False, True),
                          AccountMeta(SYSTEM, False, False)])
        instructions.append(Instruction(args.program, data, metas))
        meta = confirm(label, instructions, signers)
        wallet = state_data()
        assert len(wallet) == 192 and wallet[:4] == b"SRWT"
        if label == "execute":
            generation += 1
            inner = [ix for group in meta["innerInstructions"] for ix in group["instructions"]]
            assert len(inner) == 1 and f"Program {SYSTEM} invoke [2]" in meta["logMessages"]
            assert wallet[96:112] == data[3:19]
        elif label == "renew":
            generation += 1
            assert not meta["innerInstructions"] and wallet[96:112] == data[3:19]
        elif label == "recover":
            assert int.from_bytes(wallet[44:48], "big") == 1
            for lane in range(4):
                assert wallet[96+24*lane:120+24*lane] == data[772+16*lane:788+16*lane] + bytes(8)
            generation = 0
        assert int.from_bytes(wallet[112:120], "big") == generation
        paid = int.from_bytes(wallet[88:96], "big")
        transfers = 5 if label in ("renew", "recover") else generation
        assert paid == (0 if label == "recover" else transfers * 10_000)
        assert balance(vault) == funding - transfers * 10_000
        assert balance(recipient) == funding + transfers * 10_000


    for record in records:
        for _ in range(180):
            result = rpc("getTransaction", [record["signature"], {"encoding":"jsonParsed","commitment":"finalized","maxSupportedTransactionVersion":0}])
            if result:
                assert result["meta"]["err"] is None
                record["receipt"] = result
                break
            time.sleep(0.5)
        else:
            raise TimeoutError(record["signature"])
    (args.run_dir/"receipts.json").write_text(json.dumps(dict(genesis=genesis,program_id=str(args.program),records=records),indent=2))


if __name__ == "__main__":
    main()
