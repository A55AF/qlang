import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.assembler import assemble
from src.emulator import Emulator, EmulatorError, QuantumRegister
from src.program import AssemblerError


def print_trace(result, p):
    print("Execution trace:")
    for step in result.trace:
        print(f"  [{step.line_no}] {step.description}")
        for name, state in step.states.items():
            reg = QuantumRegister(name, int(np.log2(len(state))), state)
            print(f"        {name} = {reg.format_state(p)}")


def print_counts(counts, shots, p):
    print(f"Measurement counts over {shots} shots:")
    if not counts:
        print("  (program has no MEASURE instructions)")
    for name, counter in counts.items():
        for bits, n in sorted(counter.items()):
            print(f"  {name} = {bits}: {n} ({n / shots:.{p}f})")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src")
    parser.add_argument("source", help="assembly file, or - for stdin")
    parser.add_argument("--json", action="store_true", help="print the assembled program as JSON")
    parser.add_argument("--run", action="store_true", help="run the program on the emulator")
    parser.add_argument("--seed", type=int, help="random seed for measurements")
    parser.add_argument("--shots", type=int, default=1, help="run N times and count results")
    parser.add_argument("--trace", action="store_true", help="show the state after each line")
    parser.add_argument("--precision", type=int, default=4)
    args = parser.parse_args(argv)

    try:
        if args.source == "-":
            text = sys.stdin.read()
        else:
            text = Path(args.source).read_text(encoding="utf-8")
        program = assemble(text)
    except OSError as e:
        print(f"Error reading '{args.source}': {e}", file=sys.stderr)
        return 1
    except AssemblerError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    for w in program.warnings:
        print(w, file=sys.stderr)

    if args.json:
        print(json.dumps(program.to_dict(), indent=2))
        return 0

    if not args.run and not args.trace and args.shots == 1:
        print(program.format_summary())
        return 0

    if args.shots < 1:
        print("Error: --shots must be >= 1", file=sys.stderr)
        return 1

    p = args.precision
    emu = Emulator(args.seed)
    try:
        result = emu.run(program, trace=args.trace)
        if args.trace:
            print_trace(result, p)
        print(result.format_report(p))
        if args.shots > 1:
            print_counts(emu.run_shots(program, args.shots), args.shots, p)
    except EmulatorError as e:
        print(f"Runtime error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
