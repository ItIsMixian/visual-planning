"""One entry point for the portable archive and the research checkout."""

import argparse
from pathlib import Path

from .records import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("reproduce", help="Check scores and regenerate tables and figures")
    report.add_argument("--bundle", type=Path, default=Path.cwd(), help="Unpacked release")
    report.add_argument("--inputs", type=Path, help="Optional output of rebuild")
    report.add_argument("--out", type=Path, required=True)
    extract = commands.add_parser("rebuild", help="Extract archived evidence from private files")
    for name in ("runs", "cube", "examples", "test", "out"):
        extract.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    with run(args.out, args.command) as info:
        if args.command == "reproduce":
            from .report import reproduce

            reproduce(args.bundle, args.inputs or args.bundle, args.out, info)
        else:
            from .sources import rebuild

            rebuild(args.runs, args.cube, args.examples, args.test, args.out, info)
    print(f"Verified {args.command} outputs in {args.out}")


if __name__ == "__main__":
    main()
