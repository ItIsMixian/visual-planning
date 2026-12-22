"""Download a pinned private diagnostic release and verify every extracted file."""

import argparse
import hashlib
import json
import os
import tarfile
from pathlib import Path, PurePosixPath


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def safe_path(root, name):
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
        raise ValueError("Unsafe archive path: " + name)
    dest = root.joinpath(*p.parts)
    if not dest.resolve().is_relative_to(root.resolve()):
        raise ValueError("Archive path leaves output directory")
    return dest


def unpack(archive, output, expected):
    with tarfile.open(archive) as tar:
        names = tar.getnames()
        assert len(names) == len(set(names)) and set(names) == set(expected)
        for m in tar:
            assert m.isfile(), ("Non-regular archive entry", m.name)
            target = safe_path(output, m.name)
            record = expected[m.name]
            assert m.size == record["bytes"]
            if target.exists():
                assert sha(target) == record["sha256"], ("Existing output differs", target)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".download-partial")
            with tar.extractfile(m) as src, tmp.open("wb") as dst:
                for part in iter(lambda: src.read(8 * 1024 * 1024), b""):
                    dst.write(part)
            assert sha(tmp) == record["sha256"]
            os.replace(tmp, target)


def main():
    from huggingface_hub import hf_hub_download

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default="ctrl-see-lab/visual-planning-diagnostics")
    p.add_argument(
        "--revision", required=True, help="Immutable HF commit SHA; obtain from the published release manifest"
    )
    p.add_argument("--release", default="2026-10-14-v1")
    p.add_argument("--cohorts", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    assert len(a.revision) == 40 and all(x in "0123456789abcdef" for x in a.revision), "Use an immutable commit SHA"

    def get(name):
        return Path(hf_hub_download(a.repo, name, repo_type="dataset", revision=a.revision))

    catalog = json.loads(get(a.release + "/catalog.json").read_text())
    assert catalog["complete"]
    cohorts = {c["name"]: c for c in catalog["cohorts"]}
    assert set(a.cohorts) <= set(cohorts), ("Unknown cohorts", set(a.cohorts) - set(cohorts))
    a.output.mkdir(parents=True, exist_ok=True)
    for name in a.cohorts:
        c = cohorts[name]
        records = {s["scene"]: s for s in c["scenes"]}
        for shard in c["shards"]:
            archive = get(shard["path"])
            assert archive.stat().st_size == shard["bytes"] and sha(archive) == shard["sha256"]
            expected = {name + "/" + n: v for sid in shard["scene_ids"] for n, v in records[sid]["files"].items()}
            unpack(archive, a.output, expected)
        for filename in ["protocol.json", "manifest.json"] + (["selection.json"] if c["kind"] == "cube_v2" else []):
            source = get(a.release + "/" + name + "/" + filename)
            if filename == "protocol.json":
                assert sha(source) == c["protocol_sha256"]
            target = a.output / name / filename
            if target.exists():
                assert sha(source) == sha(target)
            else:
                target.write_bytes(source.read_bytes())
        print("VERIFIED", name, c["scene_count"], c["candidate_count"])
    receipt = {
        "repo": a.repo,
        "revision": a.revision,
        "release": a.release,
        "cohorts": a.cohorts,
        "all_files_sha256_verified": True,
    }
    (a.output / "download-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
