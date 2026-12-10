"""Run the DW2 wallet lifecycle on loopback, Testnet or the verified AG community cluster.

Requires solders 0.26, OpenSSL 3.5+, and the release dw2_payment_fixture binary.
The run directory holds test-only keys and the journal. Share receipts.json only.
"""
import argparse
import base64
import hashlib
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

TESTNET = '4uhcVJyU9pJkvQyS88uRDiswHXSCkY3zQawwpjk2NsNY'
AG = '9mi4SxvrMwaErcAN9r8wAAsX8YTKedGNogzQCuhTZ7Nz'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('url', 'payer', 'program', 'fixture', 'run-dir'):
        p.add_argument('--' + name, required=True)
    a = p.parse_args()
    os.umask(0o077)
    run = Path(a.run_dir)
    run.mkdir(mode=0o700)
    program = Pubkey.from_string(a.program)
    payer = Keypair.from_json(Path(a.payer).read_text())

    def rpc(method, params):
        body = json.dumps(dict(jsonrpc='2.0', id=1, method=method, params=params)).encode()
        with urlopen(Request(a.url, body, {'Content-Type':'application/json'}), timeout=25) as res:
            obj = json.load(res)
        if 'error' in obj:
            raise RuntimeError(obj['error'])
        return obj['result']

    genesis = rpc('getGenesisHash', [])
    if not a.url.startswith('http://127.0.0.1:') and genesis not in (TESTNET, AG):
        raise ValueError('unexpected cluster genesis')
    records = []

    def receipt(sig, commitment):
        for _ in range(120):
            tx = rpc('getTransaction', [sig, dict(encoding='jsonParsed', commitment=commitment,
                                                  maxSupportedTransactionVersion=0)])
            if tx:
                return tx
            time.sleep(0.5)
        raise TimeoutError(sig)

    def send(label, ixs, extra=(), error=None):
        block = rpc('getLatestBlockhash', [dict(commitment='confirmed')])['value']['blockhash']
        tx = Transaction.new_signed_with_payer(ixs, payer.pubkey(), [payer, *extra], Hash.from_string(block))
        sig = rpc('sendTransaction', [base64.b64encode(bytes(tx)).decode(), dict(encoding='base64',
                  preflightCommitment='confirmed', skipPreflight=error is not None)])
        result = receipt(sig, 'confirmed')
        meta = result['meta']
        records.append(dict(operation=label, signature=sig, receipt=result))
        (run/'confirmed.json').write_text(json.dumps(records, indent=2))
        print(label, result['slot'], meta['computeUnitsConsumed'], meta['err'], flush=True)
        if meta['err'] != error:
            raise RuntimeError((label, meta['err'], meta['logMessages']))
        return result

    def create(key, size, owner):
        rent = rpc('getMinimumBalanceForRentExemption', [size])
        return create_account(CreateAccountParams(from_pubkey=payer.pubkey(), to_pubkey=key.pubkey(),
                              owner=owner, space=size, lamports=rent))

    def meta(k, signer=False, writable=False):
        return AccountMeta(k, signer, writable)

    def load_state():
        value = rpc('getAccountInfo', [str(state.pubkey()), dict(encoding='base64', commitment='confirmed')])['value']
        return base64.b64decode(value['data'][0])

    def check_payment(tx, dst, amount):
        m = tx['meta']
        (group,) = m['innerInstructions']
        (ix,) = group['instructions']
        assert ix['program']=='system' and ix['parsed']==dict(type='transfer',info=dict(
            source=str(vault), destination=str(dst), lamports=amount))
        keys = tx['transaction']['message']['accountKeys']
        for key, delta in [(vault, -amount), (dst, amount)]:
            i = next(i for i,k in enumerate(keys) if k['pubkey']==str(key))
            assert not keys[i]['signer'] and m['postBalances'][i]-m['preBalances'][i]==delta

    state, alice, bob = [Keypair() for _ in range(3)]
    for label, key in [('state',state),('alice',alice),('bob',bob)]:
        (run/(label+'.json')).write_text(key.to_json())
    vault, bump = Pubkey.find_program_address([b'sirwots_wallet',bytes(state.pubkey())],program)
    def openssl(*args, data=None):
        return subprocess.run(['openssl', *map(str,args)],input=data, check=True,capture_output=True).stdout

    openssl('genpkey','-algorithm','SLH-DSA-SHA2-128s','-out',run/'cold.pem')
    pk = openssl('pkey','-in',run/'cold.pem','-pubout','-outform','DER')[-32:]
    seed = os.urandom(32)
    (run/'hot.seed').write_bytes(seed)
    expiry = rpc('getSlot', [])+32_000
    network = hashlib.sha256(genesis.encode()).digest()[:4]
    fixture_input = (bytes(state.pubkey())+bytes(vault)+bytes(alice.pubkey())+bytes(bob.pubkey())+seed+pk+
        bytes([bump])+network+expiry.to_bytes(8,'big'))
    sample = subprocess.check_output([a.fixture, str(run/'dw2.journal')], input=fixture_input)
    loopback = a.url.startswith('http://127.0.0.1:')
    if loopback:
        sample += subprocess.check_output([a.fixture, str(run/'control.journal'), '--local-spent-leaf-control'],
                                          input=fixture_input)
    cmds = {k:bytes.fromhex(v) for k,v in (line.split() for line in sample.decode().splitlines())}
    def wallet_ix(label, accounts, signer=False):
        return Instruction(program,cmds[label],[meta(state.pubkey(),signer,True),*accounts])
    send('init',[create(state,136,program),wallet_ix('init',[],True)],[state])
    assert load_state()[48:112] == cmds['init'][7:71]
    send('fund',[transfer(TransferParams(from_pubkey=payer.pubkey(),to_pubkey=vault,lamports=50_000_000))])
    payments = [('bob', bob, 4, 0), ('normal', alice, 5, 0), ('replacement', alice, 5, 0)]
    if loopback:
        # Positive control: the very same authorization succeeds before leaf 0 lands.
        control = wallet_ix('spent_leaf', [meta(vault,False,True),meta(alice.pubkey(),False,True),meta(SYSTEM)])
        block = rpc('getLatestBlockhash', [dict(commitment='confirmed')])['value']['blockhash']
        tx = Transaction.new_signed_with_payer([control], payer.pubkey(), [payer], Hash.from_string(block))
        result = rpc('simulateTransaction', [base64.b64encode(bytes(tx)).decode(),
                     dict(encoding='base64', sigVerify=True, commitment='confirmed')])['value']
        assert result['err'] is None, result
        print('spent_leaf control accepted in simulation before leaf 0 landed', flush=True)
        payments.append(('spent_leaf', alice, 5, 0))
    payments.append(('rollover', alice, 1, 1))
    for label, dst, bits, win in payments:
        before = load_state()
        accounts = [meta(vault,False,True),meta(dst.pubkey(),False,True),meta(SYSTEM)]
        errors = {'replacement': 14, 'spent_leaf': 15}
        expected = {'InstructionError':[0,{'Custom':errors[label]}]} if label in errors else None
        if label == 'spent_leaf':
            slot, leaf = cmds[label][5:7]
            assert (slot, leaf) == (1, 0)
            assert (int.from_bytes(before[112:116], 'big') & (1 << slot)) == 0
            assert int.from_bytes(before[116:120], 'big') & (1 << leaf)
        tx = send(label,[wallet_ix(label,accounts)],error=expected)
        after = load_state()
        assert int.from_bytes(after[112:116],'big')==bits and int.from_bytes(after[120:128],'big')==win
        assert int.from_bytes(after[116:120], 'big') == bits
        if expected:
            keys = [k['pubkey'] for k in tx['transaction']['message']['accountKeys']]
            for key in (vault, dst.pubkey()):
                idx = keys.index(str(key))
                assert tx['meta']['preBalances'][idx] == tx['meta']['postBalances'][idx]
            assert before == after and not tx['meta']['innerInstructions']
        else:
            check_payment(tx,dst.pubkey(),10_000_000)
        if label=='rollover':
            assert after[80:112] == before[96:112]+cmds['rollover'][3+572:3+588]
    before = load_state()
    rot = send('rotation',[wallet_ix('rotation',[])])
    after = load_state()
    assert not rot['meta']['innerInstructions'] and after[80:112]==before[96:112]+cmds['rotation'][573:589]
    assert int.from_bytes(after[120:128],'big')==2 and after[112:120]==bytes(8)
    for rec in records:
        rec['receipt']=receipt(rec['signature'],'finalized')
    (run/'receipts.json').write_text(json.dumps(dict(genesis=genesis,program_id=str(program),records=records),indent=2))

if __name__=='__main__':
    main()
