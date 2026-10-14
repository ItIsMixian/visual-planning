"""Verify immutable protocol bytes across the two existing manifest schemas."""
import hashlib,json
from pathlib import Path

def verify_protocol_file(path):
    path=Path(path);raw=path.read_bytes();actual=hashlib.sha256(raw).hexdigest()
    manifest=json.loads(path.with_name('freeze.json').read_text())
    expected=[manifest[k] for k in ['sha256','protocol_sha256'] if k in manifest]
    if not expected or any(h!=actual for h in expected):
        raise ValueError('Missing or inconsistent frozen protocol SHA256')
    return json.loads(raw)
