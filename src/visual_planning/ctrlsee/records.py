"""Checksums and run metadata for CPU audits and archive extraction."""

import hashlib
import json
import platform
import subprocess
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from .statistics import DRAWS, SEED, require


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def check_hashes(root, expected):
    for name, digest in expected.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root.resolve()), "Invalid manifest path")
        require(sha(path) == digest, f"SHA-256 mismatch for {name}")


def revision():
    # A portable copy may be unpacked inside an unrelated Git repository.
    root = Path(__file__).resolve().parents[3]
    packaged = Path(__file__).resolve().parents[2] / "SOURCE.json"
    if packaged.is_file():
        return read(packaged)
    if not (root / ".git").exists() or not (root / "src/visual_planning/ctrlsee").is_dir():
        return {"source": "archive"}

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"source": "unavailable"}


@contextmanager
def run(out, command):
    out.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parent
    info = dict(
        command=command,
        status="running",
        seed=SEED,
        draws=DRAWS,
        python=platform.python_version(),
        revision=revision(),
        packages={k: version(k) for k in ("numpy", "pandas", "scipy", "matplotlib")},
        code={f.name: sha(f) for f in sorted(here.glob("*.py"))},
        inputs={},
    )
    path = out / "run.json"
    save(path, info)
    try:
        yield info
    except BaseException as exc:
        info.update(status="failed", error=type(exc).__name__, detail=str(exc))
        raise
    else:
        info["status"] = "success"
    finally:
        save(path, info)
