"""Exercise the CLI on a running loopback validator with a funded local fee payer."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import Request, urlopen

from solders.keypair import Keypair


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--payer", required=True, type=Path)
    ap.add_argument("--program", required=True)
    ap.add_argument("--port", type=int, default=8899)
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}"

    def rpc(method, params):
        request = Request(url, json.dumps(dict(jsonrpc="2.0", id=1, method=method,
                                               params=params)).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=15) as response:
            return json.load(response)["result"]

    def balance(key):
        return rpc("getBalance", [key, {"commitment": "finalized"}])["value"]

    def wait_until(predicate):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.1)
        raise RuntimeError("Timed out waiting for local validator")

    with TemporaryDirectory() as folder:
        cli = [sys.executable, str(Path(__file__).resolve().parents[1]/"cli"/"wallet.py"),
               "--wallet", folder, "--local", "--url", url, "--payer", str(args.payer)]

        def run(*argv):
            return subprocess.check_output(cli + list(argv), text=True)

        init = run("create", "--program", args.program)
        vault = next(line.split()[-1] for line in init.splitlines() if line.startswith("Receive address:"))
        recipient = str(Keypair().pubkey())
        subprocess.run(["solana", "-u", url, "-k", str(args.payer), "--commitment", "finalized",
                        "transfer", "--allow-unfunded-recipient", vault, "0.01"], check=True)
        client = subprocess.Popen(cli + ["send", recipient, "2000000"], stdout=subprocess.PIPE, text=True)
        try:
            signature = client.stdout.readline().strip().split()[-1]
            wait_until(lambda: rpc("getSignatureStatuses", [[signature]])["value"][0] is not None)
        finally:
            client.terminate()
            client.wait()
        wait_until(lambda: balance(recipient) == 2_000_000)
        status = run("status")
        assert "Payment finalized" in status and "Generation: 1" in status
        failure = subprocess.run(cli + ["send", recipient, "50000000", "--valid-slots", "65"],
                                 capture_output=True, text=True)
        assert failure.returncode and "insufficient lamports" in failure.stderr, failure
        duplicate = subprocess.run(cli + ["send", recipient, "10000"], capture_output=True, text=True)
        assert duplicate.returncode and "pending" in duplicate.stderr.lower(), duplicate
        pending = json.loads((Path(folder)/"wallet.json").read_text())["pending"]
        wait_until(lambda: rpc("getSlot", [{"commitment": "finalized"}]) > pending["expiry"])
        run("retry")
        status = run("status")
        assert "Key renewed without payment" in status and "Generation: 2" in status
        assert balance(vault) == 8_000_000 and balance(recipient) == 2_000_000
        run("send", recipient, "10000")
        assert "Generation: 3" in run("status") and balance(recipient) == 2_010_000
        print("PASS: transfer, restart after broadcast, pending intent guard, expiry renewal, next payment")


if __name__ == "__main__":
    main()
