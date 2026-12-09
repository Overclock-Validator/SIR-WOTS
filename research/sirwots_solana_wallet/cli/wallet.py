"""Single-device SIR-WOTS test-SOL wallet. Requires Python 3.9+ and solders."""
import argparse
import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from solders.compute_budget import set_compute_unit_limit
from solders.hash import Hash
from solders.instruction import AccountMeta, Instruction
from solders.keypair import Keypair
from solders.pubkey import Pubkey
from solders.system_program import ID as SYSTEM, CreateAccountParams, create_account
from solders.transaction import Transaction

DEVNET = "EtWTRABZaYq6iMfeYKouRu166VU2xqa1wcaWoxPkrZBG"
TESTNET = "4uhcVJyU9pJkvQyS88uRDiswHXSCkY3zQawwpjk2NsNY"
MAINNET = "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d"
CLUSTERS = {DEVNET: "devnet", TESTNET: "testnet"}
DEFAULT_SIGNER = Path(__file__).resolve().parents[1] / "target/release/examples/sirwots-wallet-signer"
FINAL = {"commitment": "finalized"}


class Rpc:
    def __init__(self, url):
        self.url = url

    def call(self, method, params=()):
        body = json.dumps(dict(jsonrpc="2.0", id=1, method=method, params=params)).encode()
        req = Request(self.url, body, {"Content-Type": "application/json"})
        with urlopen(req, timeout=25) as response:
            msg = json.load(response)
        if "error" in msg:
            raise ValueError(f"{method}: {msg['error']}")
        return msg["result"]

    def info(self, key):
        return self.call("getAccountInfo", [str(key), {**FINAL, "encoding": "base64"}])["value"]

    def submit(self, instructions, payer, extra=()):
        block = self.call("getLatestBlockhash", [FINAL])["value"]["blockhash"]
        tx = Transaction.new_signed_with_payer(instructions, payer.pubkey(), [payer, *extra],
                                               Hash.from_string(block))
        signature = str(tx.signatures[0])
        print(f"Transaction {signature}", flush=True)
        self.call("sendTransaction", [base64.b64encode(bytes(tx)).decode(),
                                     {"encoding": "base64", "preflightCommitment": "finalized"}])
        deadline = time.monotonic() + 100
        while time.monotonic() < deadline:
            result = self.call("getSignatureStatuses", [[signature], {"searchTransactionHistory": True}])
            status = result["value"][0]
            if status and status["confirmationStatus"] == "finalized":
                if status["err"] is not None:
                    raise ValueError(f"Transaction failed: {status['err']}")
                if self.genesis in CLUSTERS:
                    print(f"https://explorer.solana.com/tx/{signature}?cluster={CLUSTERS[self.genesis]}")
                return
            time.sleep(0.5)
        raise ValueError("Confirmation timed out. Check status before retrying.")


def save(path, data):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as out:
        json.dump(data, out)
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def run(args):
    rpc = Rpc(args.url)
    rpc.genesis = rpc.call("getGenesisHash")
    loopback = args.local and urlparse(args.url).hostname in ("localhost", "127.0.0.1", "::1")
    if rpc.genesis == MAINNET or (rpc.genesis not in CLUSTERS and not loopback):
        raise ValueError("Select Solana devnet or testnet, or use --local with a loopback validator.")
    network = hashlib.sha256(bytes(Hash.from_string(rpc.genesis))).digest()[:4]
    path = args.wallet / "wallet.json"
    if args.command == "create":
        args.wallet.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not args.wallet.is_dir() or (not path.exists() and args.command != "create"):
        raise ValueError("Create a wallet first.")
    with (args.wallet / "wallet.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        wallet = json.loads(path.read_text()) if path.exists() else None
        if wallet is None:
            state_key = Keypair()
            wallet = dict(genesis=rpc.genesis, program=str(args.program),
                          state_key=bytes(state_key).hex(), hot=os.urandom(32).hex(),
                          recovery=os.urandom(32).hex(), pending=None)
            save(path, wallet)
        if wallet["genesis"] != rpc.genesis:
            raise ValueError("This wallet belongs to a different cluster.")
        program = Pubkey.from_string(wallet["program"])
        if args.command == "create" and program != args.program:
            raise ValueError("The wallet directory is bound to another program.")
        state_key = Keypair.from_bytes(bytes.fromhex(wallet["state_key"]))
        state = state_key.pubkey()
        vault, bump = Pubkey.find_program_address([b"sirwots_wallet", bytes(state)], program)
        prefix = bytes.fromhex(wallet["hot"]) + bytes(state) + network

        def helper(command, payload, extra=()):
            return subprocess.run([args.signer, command, *extra], input=prefix + payload,
                                  stdout=subprocess.PIPE, check=True).stdout

        def payer():
            if args.payer is None:
                raise ValueError("Supply --payer with a funded test fee-payer keypair.")
            return Keypair.from_json(args.payer.read_text())

        info = rpc.info(state)
        if args.command == "create" and info is None:
            installed = rpc.info(program)
            if not installed or not installed["executable"]:
                raise ValueError("Program is not deployed at the supplied address.")
            key = payer()
            init = helper("init", bytes.fromhex(wallet["recovery"]) + bytes([bump]))
            rent = rpc.call("getMinimumBalanceForRentExemption", [120])
            allocate = create_account(CreateAccountParams(from_pubkey=key.pubkey(), to_pubkey=state,
                                      lamports=rent, space=120, owner=program))
            rpc.submit([allocate, Instruction(program, init, [AccountMeta(state, True, True)])],
                       key, [state_key])
            info = rpc.info(state)
        if not info or info["owner"] != str(program):
            raise ValueError("Wallet state unavailable. Retry create with the original program.")
        snap = base64.b64decode(info["data"][0])
        if (len(snap) != 120 or snap[:4] != b"SRWT" or snap[4:7] != bytes([1, 1, bump])
                or snap[8:12] != network or snap[12:44] != bytes(state) or any(snap[44:48])):
            raise ValueError("Unexpected wallet identity, signing lanes or recovery epoch.")
        generation = int.from_bytes(snap[112:120], "big")
        spent = int.from_bytes(snap[88:96], "big")
        pending = wallet["pending"]
        settled = False
        if pending and generation != pending["generation"]:
            if (generation != pending["generation"] + 1 or "auth" not in pending
                    or snap[96:112] != bytes.fromhex(pending["auth"])[2:18]):
                raise ValueError("Finalized state disagrees with the pending payment.")
            if spent == pending["spent"] + pending["amount"]:
                outcome = "Payment finalized"
            elif spent == pending["spent"]:
                outcome = "Key renewed without payment"
            else:
                raise ValueError("Unexpected spending-counter change.")
            print(outcome)
            wallet["pending"] = pending = None
            save(path, wallet)
            settled = True
        if args.command in ("status", "address", "create"):
            balance = rpc.call("getBalance", [str(vault), FINAL])["value"]
            print(f"Receive address: {vault}\nBalance: {balance} lamports\nGeneration: {generation}")
            if pending:
                print(f"Pending: {pending['amount']} lamports to {pending['recipient']}; "
                      f"expires at slot {pending['expiry']}. Use retry.")
            return
        if args.command == "retry" and pending is None:
            if not settled:
                print("No pending payment.")
            return

        key = payer()
        slot = rpc.call("getSlot", [FINAL])
        if args.command == "send":
            if pending:
                raise ValueError("An authorization is pending. Use retry for the original payment.")
            recipient = args.recipient
            if recipient in (vault, state, SYSTEM, program):
                raise ValueError("Enter an external recipient address.")
            if not 0 < args.lamports < 2**64 or not 0 < args.valid_slots <= 10_000:
                raise ValueError("Use a positive u64 amount and an expiry from 1 to 10000 slots.")
            pending = dict(generation=generation, spent=spent, amount=args.lamports,
                           recipient=str(recipient), expiry=slot+args.valid_slots,
                           recipient_signer=recipient == key.pubkey())
            wallet["pending"] = pending
            save(path, wallet)
        recipient = Pubkey.from_string(pending["recipient"])
        amount, expiry = pending["amount"], pending["expiry"]
        if "auth" not in pending:
            payload = (bytes(vault) + bytes(recipient) + bytes([pending["recipient_signer"]])
                       + struct.pack(">QQ", amount, expiry) + snap)
            result = helper("sign", payload, [args.wallet / "journal.bin"])
            if len(result) != 530:
                raise ValueError("Invalid signer response.")
            pending.update(auth=result[:498].hex(), action_hash=result[498:].hex())
            save(path, wallet)
        auth = bytes.fromhex(pending["auth"])
        fields = auth + struct.pack(">QQ", expiry, amount)
        accounts = [AccountMeta(state, False, True)]
        if slot > expiry:
            data = b"\x02" + fields + bytes.fromhex(pending["action_hash"])
            print("Renewing the expired signing key without executing the transfer.")
        else:
            if pending["recipient_signer"] != (recipient == key.pubkey()):
                raise ValueError("Retry with the original fee payer to preserve recipient privileges.")
            data = b"\x01" + fields + bytes(SYSTEM) + struct.pack("<IQ", 2, amount)
            accounts.extend([AccountMeta(vault, False, True), AccountMeta(recipient, False, True),
                             AccountMeta(SYSTEM, False, False)])
        rpc.submit([set_compute_unit_limit(400_000), Instruction(program, data, accounts)], key)


def main():
    os.umask(0o077)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wallet", type=Path, default=Path.home()/".sirwots-devnet")
    ap.add_argument("--payer", type=Path)
    ap.add_argument("--url", default="https://api.devnet.solana.com")
    ap.add_argument("--local", action="store_true", help="allow a disposable loopback validator")
    ap.add_argument("--signer", type=Path, default=DEFAULT_SIGNER)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("create").add_argument("--program", type=Pubkey.from_string, required=True)
    for name in ("address", "status", "retry"):
        sub.add_parser(name)
    send = sub.add_parser("send")
    send.add_argument("recipient", type=Pubkey.from_string)
    send.add_argument("lamports", type=int)
    send.add_argument("--valid-slots", type=int, default=180)
    run(ap.parse_args())


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
