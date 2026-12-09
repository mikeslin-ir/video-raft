"""Verify the published T2 inventory evidence without walking answer-bearing archives."""
from t2_common import ROOT, check, install, sha, verified

# The original snapshots include metadata for outcome tables. Check their
# immutable receipts instead of repeating those lookups before commitment.
RECEIPTS = {
    'proof/before.json': '1cb9146a7f4d2c543adc7d08acb6c8b1df111e6ed2b9736493bd3457c2b22ede',
    'proof/after.json': '35582f5e186e415ba4b0cf66cd6dfa762d38bc6368858108192026f3396ae770',
    'integrity.json': 'de45ba9b0c5deabd6a091a5c1ded80cbc3431fb9741c6985441007ca26b5e106',
}

def proof(phase):
    install('dry')
    check(phase in ('before','after'),'Invalid phase')
    def receipt(name):
        path = ROOT/name
        check(sha(path)==RECEIPTS[name],'Historical integrity receipt changed '+name)
        return verified(path)

    before = receipt('proof/before.json')
    if phase=='after':
        after = receipt('proof/after.json')
        result = receipt('integrity.json')
        check(result['original_files_unchanged'] and
              before['sha256']==result['original_sha256']==result['recomputed_original_sha256'] and
              after['sha256']==result['full_after_sha256'] and
              before['files']==result['original_files'] and after['files']==result['full_after_files'] and
              before['roots']==after['roots']==result['roots'],'Historical inventory binding mismatch')
    print('Verified historical inventory receipt',phase,flush=True)

if __name__=='__main__':
    import sys
    proof(sys.argv[1])
