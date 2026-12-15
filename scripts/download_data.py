"""Download the two public OSF source files and check their recorded SHA-256 hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
parser.add_argument('--verify-only', action='store_true')
args = parser.parse_args()
args.data_dir.mkdir(parents=True, exist_ok=True)

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

for item in json.loads((ROOT / 'data/manifest.json').read_text()):
    target = args.data_dir / item['file']
    if not target.exists():
        if args.verify_only:
            raise FileNotFoundError(target)
        partial = target.with_suffix(target.suffix + '.part')
        request = urllib.request.Request(item['url'], headers={'User-Agent': 'lm-reader-differences-reproduction/1.0'})
        print('Downloading', item['file'], flush=True)
        with urllib.request.urlopen(request, timeout=90) as response, partial.open('wb') as out:
            for block in iter(lambda: response.read(1024 * 1024), b''):
                out.write(block)
        if partial.stat().st_size != item['bytes'] or digest(partial) != item['sha256']:
            raise ValueError(f'Source version mismatch for {partial}; do not use it for this snapshot')
        partial.replace(target)
    if target.stat().st_size != item['bytes'] or digest(target) != item['sha256']:
        raise ValueError(f'Checksum mismatch: {target}')
    print('Verified', item['file'])
