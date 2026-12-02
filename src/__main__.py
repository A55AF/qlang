"""CLI entry point: validate (Phase 1) and optionally execute (Phase 2) quantum assembly."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.assembler import assemble
from src.emulator import Emulator, EmulatorError, QuantumRegister
from src.program import AssemblerError


def main(argv: list[str] | None = None) -> int:
    """Parse a quantum assembly file (or '-' for stdin), then validate or run it."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Assemble, validate, and emulate a Chapter 7 quantum assembly program.",
    )
    parser.add_argument("source", help="Path to assembly file, or '-' to read from stdin.")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the assembled IR and warnings as JSON (validation only).",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute the program on the state-vector emulator.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for measurements.")
    parser.add_argument(
        "--shots",
        type=int,
        default=1,
        help="Run the program this many times and print measurement counts (implies --run).",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="Print the state after every instruction (implies --run).",
    )
    parser.add_argument("--precision", type=int, default=4, help="Decimal places to display.")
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
        return 0

    if not (args.run or args.trace or args.shots != 1):
        print(program.format_summary())
        return 0

    if args.shots < 1:
        print("Error: --shots must be >= 1", file=sys.stderr)
        return 1

    emulator = Emulator(seed=args.seed)
    try:
        result = emulator.run(program, trace=args.trace)
        if args.trace:
            print("Execution trace:")
            for step in result.trace:
                print(f"  [{step.line_no}] {step.description}")
                for name, state in step.states.items():
                    reg = QuantumRegister(name=name, size=int(state.size).bit_length() - 1, state=state)
                    print(f"        {name} = {reg.format_state(args.precision)}")
        print(result.format_report(args.precision))

        if args.shots > 1:
            counts = emulator.run_shots(program, args.shots)
            print(f"Measurement counts over {args.shots} shots:")
            if not counts:
                print("  (program has no MEASURE instructions)")
            for name, counter in counts.items():
                for bits, n in sorted(counter.items()):
                    print(f"  {name} = {bits}: {n} ({n / args.shots:.{args.precision}f})")
    except EmulatorError as exc:
        print(f"Runtime error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
