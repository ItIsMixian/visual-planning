"""Package reviewed code and approved score files only. Run from a research checkout."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/ctrlsee"
MODULE = ROOT / "src/visual_planning/ctrlsee"


def provenance():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if not (ROOT / ".git").exists():
        return {"source": "source snapshot"}
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "report_dirty": bool(
            git(
                "status",
                "--porcelain",
                "--",
                "docs/ctrlsee",
                "src/visual_planning/ctrlsee",
                "tests/test_ctrlsee.py",
                "scripts/package_ctrlsee.py",
            )
        ),
    }


def build(assets, output):
    approved = json.loads((DOCS / "inputs.json").read_text(encoding="utf-8"))
    contents = {}
    for name, digest in approved.items():
        path = (assets / name).resolve()
        if not path.is_relative_to(assets.resolve()):
            raise ValueError("Unexpected asset path")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Archive input mismatch for {name}")
        contents[name] = data
    for name in ("README.md", "SOURCE-MAP.md", "requirements.txt"):
        contents[name] = (DOCS / name).read_bytes()
    for path in [MODULE.parent / "__init__.py", *sorted(MODULE.glob("*.py"))]:
        contents[path.relative_to(ROOT / "src").as_posix()] = path.read_bytes()
    contents["tests/test_ctrlsee.py"] = (ROOT / "tests/test_ctrlsee.py").read_bytes()
    contents["SOURCE.json"] = json.dumps(provenance(), indent=2).encode()
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(contents.items())}
    contents["MANIFEST.json"] = json.dumps(manifest, indent=2).encode()

    with ZipFile(output, "x") as archive:
        for name, contents_bytes in sorted(contents.items()):
            archive.writestr(
                ZipInfo(name), contents_bytes, compress_type=ZIP_DEFLATED, compresslevel=7
            )
    with ZipFile(output) as archive:
        failed = archive.testzip()
        if failed is not None:
            raise ValueError(f"Archive CRC failure for {failed}")
    print(f"{output.name}  {hashlib.sha256(output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets", type=Path, required=True, help="Unpacked original or refreshed release"
    )
    parser.add_argument("--out", type=Path, required=True, help="New ZIP file")
    args = parser.parse_args()
    build(args.assets, args.out)
