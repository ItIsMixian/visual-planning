"""Inspect a PyTorch ZIP pickle without importing torch or unpickling objects."""
import argparse
import hashlib
import json
import pickletools
import platform
import subprocess
import zipfile
from pathlib import Path


def inspect(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    with zipfile.ZipFile(path) as archive:
        members = [n for n in archive.namelist() if n.endswith('/data.pkl') or n == 'data.pkl']
        if len(members) != 1:
            raise ValueError('Expected exactly one data.pkl')
        globals_found, stack_globals = set(), 0
        for op, arg, _ in pickletools.genops(archive.read(members[0])):
            if op.name == 'GLOBAL':
                globals_found.add(arg.replace(' ', '.', 1))
            elif op.name == 'STACK_GLOBAL':
                stack_globals += 1
    return {
        'filename': path.name, 'bytes': path.stat().st_size,
        'sha256': digest.hexdigest(), 'global_references': sorted(globals_found),
        'unresolved_stack_global_count': stack_globals,
        'scope': 'Static opcode inventory only; no deserialization or forward execution. '
                 'Not a security certification or complete dependency/version inference.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[1]
    def git(*arguments):
        return subprocess.check_output(['git', '-C', str(repo), *arguments], text=True).strip()
    metadata = {'revision': git('rev-parse', 'HEAD'), 'dirty': bool(git('status', '--porcelain')),
                'python': platform.python_version(),
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output / 'code.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    (args.output / 'config.json').write_text(json.dumps({'checkpoint': str(args.checkpoint.resolve())}, indent=2), encoding='utf-8')
    try:
        result = inspect(args.checkpoint)
        (args.output / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result, indent=2))
    except Exception as error:
        (args.output / 'failure.json').write_text(json.dumps({'error': repr(error)}), encoding='utf-8')
        raise


if __name__ == '__main__':
    main()
