"""Evaluate the published and proposed A3 rank estimates. No signature forgery code."""
from decimal import Decimal, localcontext


def rank_terms(query_bits, wallet_bits=30, rank_bits=164, salt_bits=256):
    with localcontext() as ctx:
        ctx.prec = 66
        two = Decimal(2)
        q = two**query_bits
        signings = two**(wallet_bits + 15)
        qp = q + signings
        published = (8 * (qp + 1)**2 / two**rank_bits
                     + Decimal('1.5') * signings * (qp / two**salt_bits).sqrt())
        proposed = 4 * (q + 1)**2 * (two**(-Decimal(salt_bits) / 2) + two**(-Decimal(rank_bits) / 2))**2
        return min(1, published), min(1, proposed)


if __name__ == '__main__':
    for exponent in (40, 48, 56, 64, 72, 80):
        published, proposed = rank_terms(exponent)
        print(f'2^{exponent} queries: published {published:.8e}, draft {proposed:.8e}')
