"""CLI entry point for validating quantum assembly programs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.assembler import assemble
from src.program import AssemblerError


def main(argv: list[str] | None = None) -> int:
    """Parse a quantum assembly file (or '-' for stdin) and print validation output."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Assemble and validate a Chapter 7 quantum assembly program.",
    )
    parser.add_argument("source", help="Path to assembly file, or '-' to read from stdin.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the assembled IR and warnings as JSON.",
    )
    args = parser.parse_args(argv)

    try:
        text = sys.stdin.read() if args.source == "-" else Path(args.source).read_text(encoding="utf-8")
        program = assemble(text)
    except OSError as exc:
        print(f"Error reading '{args.source}': {exc}", file=sys.stderr)
        return 1
    except AssemblerError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    for warning in program.warnings:
        print(warning, file=sys.stderr)

    if args.json:
        print(json.dumps(program.to_dict(), indent=2))
    else:
        print(program.format_summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
