"""Preserve exact historical source bytes without freezing editable working files."""
import base64
import hashlib
import json
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_sources(destination, source_paths, expected_hashes):
    records = {}
    for relative, path in source_paths.items():
        data = Path(path).read_bytes()
        if digest(data) != expected_hashes[relative]:
            raise ValueError('Source does not match recorded run hash: ' + relative)
        records[relative] = {'sha256': expected_hashes[relative],
                             'encoding': 'base64',
                             'content': base64.b64encode(data).decode('ascii')}
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('Historical source snapshot already exists')
    destination.write_text(json.dumps({'schema_version': 1, 'sources': records}, indent=2) + '\n')


def verify_sources(snapshot, expected_hashes):
    records = json.loads(Path(snapshot).read_text())['sources']
    for relative, expected in expected_hashes.items():
        record = records[relative]
        data = base64.b64decode(record['content'], validate=True)
        if record['encoding'] != 'base64' or record['sha256'] != expected or digest(data) != expected:
            raise ValueError('Historical source snapshot mismatch: ' + relative)
    return records
