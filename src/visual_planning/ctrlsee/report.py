"""Compute the twelve result tables from archived choices and endpoint costs."""

import pandas as pd

from . import candidates, comparison, interventions
from .records import check_hashes, read, save, sha
from .statistics import require

TABLES = (
    "search",
    "decomposition",
    "ranks",
    "shortlist",
    "paired_models",
    "interventions",
    "random_controls",
    "colors",
    "exchange",
    "exchange_effect",
    "pairs",
    "velocity_effect",
)


def search_counts(row):
    """Reconcile the team slide totals. Individual outcomes are unavailable."""
    both = row.cem - row.broken
    neither = row.n - both - row.fixed - row.broken
    counts = [both, row.broken, row.fixed, neither]
    require(
        row.n > 0 and all(n >= 0 and int(n) == n for n in counts) and row.rm == both + row.fixed,
        f"Impossible paired counts for {row.model}",
    )
    return dict(
        model=row.model,
        both=both,
        cem_only=row.broken,
        rm_only=row.fixed,
        neither=neither,
        cem=row.cem,
        rm=row.rm,
        reported_low=row.reported_low,
        reported_high=row.reported_high,
    )


def verify_bundle(root):
    manifest = read(root / "MANIFEST.json")
    required = {
        "data-search.csv",
        "data/checksums.json",
        "terms/test-terms.npz",
        "terms/displacements.csv",
        "terms/term-inputs.json",
    }
    required.update(f"expected/{name}.csv" for name in TABLES)
    require(required <= manifest.keys(), "Incomplete release manifest")
    check_hashes(root, manifest)
    return manifest


def check_tables(results, expected):
    names = {p.stem for p in results.glob("*.csv")}
    require(names == set(TABLES), "Unexpected result tables")
    for name in TABLES:
        reference = pd.read_csv(expected / f"{name}.csv")
        actual = pd.read_csv(results / f"{name}.csv")
        pd.testing.assert_frame_equal(reference, actual, check_dtype=False, rtol=1e-7, atol=1e-8)


def reproduce(bundle, inputs, out, info):
    from .figures import render

    info["inputs"]["manifest"] = sha(bundle / "MANIFEST.json")
    info["inputs"]["release"] = verify_bundle(bundle)
    data, terms = inputs / "data", inputs / "terms"
    check_hashes(data, read(data / "checksums.json"))
    if inputs.resolve() != bundle.resolve():
        rebuilt = read(inputs / "run.json")
        require(
            rebuilt["command"] == "rebuild" and rebuilt["status"] == "success", "Rebuild incomplete"
        )
        check_hashes(inputs, rebuilt["outputs"])
        for inventory in ("data/input-sha256.json", "terms/term-inputs.json"):
            expected = set(read(bundle / inventory).values())
            actual = set(read(inputs / inventory).values())
            require(expected <= actual, f"Raw input digests differ in {inventory}")
        info["inputs"]["rebuilt"] = rebuilt["outputs"]
    search = pd.read_csv(bundle / "data-search.csv")
    bank, tables = candidates.analyze(data)
    sources, exchange = comparison.analyze(data)
    tables.update(exchange)
    tables.update(interventions.analyze(data, terms, bank, sources))
    tables["search"] = [search_counts(row) for row in search.itertuples()]
    results = out / "tables"
    results.mkdir()
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(results / f"{name}.csv", index=False)
    check_tables(results, bundle / "expected")
    render(results, data, out / "figures")
    info["outputs"] = {
        p.relative_to(out).as_posix(): sha(p)
        for folder in (results, out / "figures")
        for p in sorted(folder.iterdir())
    }
    save(
        results / "verified.json",
        {
            "ok": True,
            "tables": len(tables),
            "scope": "Score aggregation and frozen score checks. Search counts only.",
        },
    )
