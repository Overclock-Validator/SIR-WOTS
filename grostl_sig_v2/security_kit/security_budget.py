"""Research bound for one fresh native A3 Mode B authorization in the model in the report."""
from decimal import Decimal as D, localcontext
from math import comb


def ledger(wallet_exponent, query_exponent):
    with localcontext() as ctx:
        ctx.prec = 80
        w, q = 2**wallet_exponent, 2**query_exponent
        slots = w * 2**15
        leaves_per_wallet = 2**22  # Number of HMAC chain starts, 128 per one-time slot.
        unary = slots * 128 * 15
        binary = slots * 127 + w * (2**15 - 1)
        s = unary + binary
        n = 2**512
        assert s == 2**26 * w - w
        q_p, q_a, q_r = q + 1024, q + 2, q + 2
        delta = D(1) / 2**200 + D(s) / 2**312
        predecessor = (
            (D(2)**-100 + 2 * q_p * delta.sqrt())**2
            + D(3 * s*s + s*s) / (n - 2*s)  # setup inputs + base permutation crossings
            + D(3 * s*s) / n
            + D(comb(unary, 2) * 2**200) / (n - 2*s)
        )
        remaining = n - 3*s
        degree = max(3*2**312, unary + binary*2**200)
        second = (
            D(3*s*s + 9*s*s*2**312) / remaining
            + comb(s, 4) * (D(2**400) / remaining)**3
            + D(8 * (16*q_p + 1)**2 * degree) / remaining
        )
        t = D(q_r + slots)
        rank = 8*(t+1)**2 / 2**164 + D('1.5')*slots * (t / 2**256).sqrt()
        account = D(4*q_a*q_a*w + 2*comb(w, 2)) / 2**256
        seed_duplicate = D(comb(w, 2)) / 2**192
        inner_duplicate = D(w * comb(leaves_per_wallet, 2)) / 2**256
        keys_and_states_duplicate = D(3 * comb(w, 2)) / 2**256
        # The signer may use raw C to set up the public account hashes. Secret HMAC
        # keygen uses the same local per-wallet tables in both comparison games.
        secret_slice_amplitude = 2 * (q + 2*w + 4) * (D(w) / 2**256).sqrt()
        base = min(D(1), rank + predecessor + second + account + seed_duplicate + inner_duplicate)
        total = min(D(1), (base.sqrt()+secret_slice_amplitude)**2 + keys_and_states_duplicate)
        return dict(rank=rank, predecessor=predecessor, second_preimage=second, account=account,
                    secret_slice_amplitude=secret_slice_amplitude, combined_draft=total)


if __name__ == '__main__':
    for w in (30, 32):
        for q in (48, 56, 64):
            print(f'wallets=2^{w} external queries per primitive=2^{q}')
            for name, value in ledger(w,q).items():
                print(f'  {name}: {value:.12e}')
