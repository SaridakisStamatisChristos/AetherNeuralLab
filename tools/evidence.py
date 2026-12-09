"""Verify, extract or explicitly publish the immutable A–K evidence asset."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

REPO = 'SaridakisStamatisChristos/AetherNeuralLab'
TAG = 'evidence-a-k-v1'
TARGET = '41242b0aabf694c7d05b8686f4d47d38973e8bf6'
NAME = 'AetherNeuralLab_Campaigns_ABCDEFGHIJK.zip'
DIGEST = '5242000aed3b3522d6ce15f449ef5d9a09fb1156f4e66796b2b62bc4e1bf6d2d'
SIZE = 29940553
B = dict(zip([f'AetherNeuralLab_B{i}.zip' for i in range(1,5)], [
    'e9cd78819e9bf4367b7ff8a83f861d9aa500795dc1a80c2052e34d0947ff36be',
    '875bbe330e719ac970e1abc8d290f965800d784b351490a262147de24862b5a3',
    'dbab89ddfa222e5da147efc29e1817a1b0f1a20e6019d3e97b9d349015e72422',
    '884664bb85571f43342d0fa7dc3414e54fbf61a01abb310031c36c0ea7ffff9b']))

def sha(data):
    return hashlib.sha256(data).hexdigest()

def verify(path):
    data = path.read_bytes()
    if len(data) != SIZE or sha(data) != DIGEST:
        raise ValueError('A–K archive size or SHA-256 mismatch')
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        manifest = json.loads(z.read('manifest_ABCDEFGHIJK.json'))
        if len(manifest) != 121 or z.testzip() is not None:
            raise ValueError('Top-level manifest count or CRC mismatch')
        for name, digest in manifest.items():
            if sha(z.read(name)) != digest:
                raise ValueError(f'Manifest mismatch: {name}')
    print(f'Verified {path}: {DIGEST}; 121 top-level manifest entries')
    return data

def extract_b(path, output):
    found = {}
    def walk(data, depth=0):
        if depth > 16:
            raise ValueError('Nested depth exceeded')
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in z.namelist():
                if not name.endswith('.zip'):
                    continue
                blob = z.read(name)
                base = Path(name).name
                if base in B and blob:
                    if sha(blob) != B[base]:
                        raise ValueError(f'Incorrect historical archive: {name}')
                    if base in found and found[base] != blob:
                        raise ValueError(f'Conflicting copies: {name}')
                    found[base] = blob
                if blob:
                    walk(blob, depth+1)
                elif base != 'AetherNeuralLab_B2.zip':
                    raise ValueError(f'Unexpected empty nested ZIP: {name}')
    walk(verify(path))
    if set(found) != set(B):
        raise ValueError('B1–B4 historical inputs missing')
    output.mkdir(parents=True, exist_ok=True)
    for name, blob in found.items():
        p = output/name
        if p.exists() and p.read_bytes() != blob:
            raise FileExistsError(p)
        p.write_bytes(blob)
        print(name, sha(blob))

def gh(*args):
    return subprocess.run(['gh', *args], check=True, text=True, capture_output=True).stdout

def verify_tag():
    info = json.loads(gh('api', f'repos/{REPO}/git/ref/tags/{TAG}'))
    obj = info['object']
    if obj['type'] == 'tag':
        obj = json.loads(gh('api', f'repos/{REPO}/git/tags/{obj["sha"]}'))['object']
    if obj['type'] != 'commit' or obj['sha'] != TARGET:
        raise ValueError('Evidence release tag does not point to K5')

def fetch(output):
    verify_tag()
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory() as work:
        gh('release','download',TAG,'--repo',REPO,'--pattern',NAME,'--dir',work)
        data = verify(Path(work)/NAME)
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('xb') as handle:
            handle.write(data)
    print('Downloaded and verified:', output)

def publish(path):
    verify(path)
    if path.name != NAME:
        raise ValueError(f'Use exact asset filename {NAME}')
    # Existing tag/release is not overwritten or deleted. Explicit command only.
    gh('auth','status')
    existing = json.loads(gh('release','list','--repo',REPO,'--limit','100','--json','tagName'))
    if any(row['tagName'] == TAG for row in existing):
        raise FileExistsError('Release exists: use fetch to verify, never clobber')
    gh('release','create',TAG,str(path.resolve()),'--repo',REPO,'--target',TARGET,
       '--prerelease','--title','A–K immutable research evidence (not final qualification)',
       '--notes',f'Historical research asset. SHA-256 {DIGEST}. No final software release or main merge.')
    with tempfile.TemporaryDirectory() as work:
        fetch(Path(work)/NAME)
    print('Evidence-only release published and downloaded bytes verified')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for command in ('verify','extract-b','publish','fetch'):
        p=sub.add_parser(command)
        p.add_argument('archive',type=Path)
        if command=='extract-b':p.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.command=='verify':verify(args.archive)
    elif args.command=='extract-b':extract_b(args.archive,args.output)
    elif args.command=='publish':publish(args.archive)
    else:fetch(args.archive)

if __name__=='__main__':main()
