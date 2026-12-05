# Quantum computer assembler and emulator (`qlang`)

`qlang` is a quantum assembly parser, validator, and state-vector emulator in Python, modeled on the QRAM language in Chapter 7 (*Programming Languages*) of *Quantum Computing for Computer Scientists* by Yanofsky and Mannucci.

Everything is implemented from scratch without Qiskit, Cirq, PennyLane, or any other quantum computing library. The assembler uses only the Python standard library at runtime, the emulator uses NumPy strictly for array and linear algebra operations (`kron`, matrix products, `einsum`), and the test suite uses `pytest` (48 tests).

## Project structure

```text
qlang/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py          # Public API exports
│   ├── __main__.py          # CLI entry point (python -m src)
│   ├── assembler.py         # Line tokenizer, symbol table, and validator
│   ├── gates.py             # Built-in gates, angle parser, and reserved names
│   ├── program.py           # Program IR, operations, errors, and warnings
│   ├── matrices.py          # Gate matrices and composite unitary builder
│   └── emulator.py          # State-vector registers, gate application, measurement
├── examples/                # Sample .ql programs; outputs/ holds recorded runs
└── tests/
    ├── __init__.py
    ├── test_assembler.py    # Assembler validation and redefinition tests
    └── test_emulator.py     # Gate, circuit, measurement, and CLI tests
```

## Setup and usage

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip ...
```

Run the test suite:

```bash
.venv/bin/pytest -v
```

### Validating assembly files

Pass a `.ql` file path, or `-` to read from `stdin`:

```bash
.venv/bin/python -m src path/to/program.ql
.venv/bin/python -m src path/to/program.ql --json
printf "INITIALIZE R 2\nU TENSOR H H\nAPPLY U R\nMEASURE R RES\n" | .venv/bin/python -m src -
```

Without `--run`, `--shots`, or `--trace`, the CLI only validates the program and prints a summary.

### Running on the emulator

```bash
.venv/bin/python -m src examples/bell.ql --run                # run once
.venv/bin/python -m src examples/bell.ql --run --seed 7       # reproducible measurement
.venv/bin/python -m src examples/bell.ql --shots 1000         # outcome counts over 1000 runs
.venv/bin/python -m src examples/bell.ql --trace              # state after every instruction
```

| Flag | Meaning |
| :--- | :--- |
| `--run` | Execute the program and print the final state, probabilities, and measurement results. |
| `--seed N` | Seed the random number generator used for measurement. |
| `--shots N` | Run the program `N` times and print how often each result occurred (implies `--run`). |
| `--trace` | Print the state of every register after each instruction (implies `--run`). |
| `--precision N` | Decimal places shown (default 4). |

### Python API

```python
from src import Emulator, assemble, run_program

program = assemble("INITIALIZE R 2\nU TENSOR H I\nAPPLY U R\nAPPLY CNOT R\nMEASURE R RES\n")
result = run_program(program, seed=1)
print(result.format_report())                      # final state, probabilities, results
print(result.registers["R"].state)                 # raw NumPy state vector
print(Emulator(seed=1).run_shots(program, 1000))   # {'RES': Counter({'00': ..., '11': ...})}
```

## Assembly language syntax

### Instructions and unitary macros

| Form | Syntax | Description |
| :--- | :--- | :--- |
| Register init | `INITIALIZE <R> <SIZE\|[BITS]>` | Allocate `R` with `<SIZE>` qubits in `\|0...0>`, or from a bitstring like `[01110001]`. |
| Subregister | `SELECT <S> <R> <OFFSET> <NUMQUBITS>` | Bind `S` to `NUMQUBITS` contiguous qubits starting at 0-based `OFFSET` in `R` (supports nested `SELECT`). |
| Apply gate | `APPLY <U> <R>` | Apply unitary `U` to register or subregister `R` (`U` and `R` qubit counts must match). |
| Measure | `MEASURE <R> <RES>` | Measure register or subregister `R` and store the classical bitstring in `RES`. |
| Composition | `<U> CONCAT <U1> <U2>` | Sequential product $U_1 \cdot U_2$ (`U1` and `U2` must have the same qubit count). |
| Tensor product | `<U> TENSOR <U1> <U2>` | Kronecker product $U_1 \otimes U_2$ (`qubits(U) = qubits(U1) + qubits(U2)`). |
| Inverse | `<U> INVERSE <U1>` | Conjugate transpose $U_1^\dagger$ (same qubit count as `U1`). |
| Controlled-$U$ | `<U> CONTROL <U1>` | Controlled gate $|0\rangle\langle 0| \otimes I + |1\rangle\langle 1| \otimes U_1$ (`1 + qubits(U1)` qubits, control on qubit 0). |

### Qubit ordering and built-in gates

Qubit 0 is the leftmost (most significant) bit. A register in state $|q_0 q_1 \dots q_{n-1}\rangle$ sits at index `int("q0q1...", 2)` of its state vector, so `INITIALIZE R [01]` sets $q_0 = 0$ and $q_1 = 1$, and `U1 TENSOR U2` applies `U1` to the leading qubits.

Built-in gates:
- Single-qubit (`1q`): `H`, `X`, `Y`, `Z`, `S`, `T`, `I` (alias for `I2`).
- Multi-qubit: `CNOT` (`2q`, control $q_0$, target $q_1$), `SWAP` (`2q`), `TOFFOLI` (`3q`, controls $q_0, q_1$, target $q_2$).
- Identity family: `I<n>` where $n = 2^k \ge 2$ (`I2` = `1q`, `I4` = `2q`, `I8` = `3q`, and so on).
- Phase shift (`1q`): $R_\theta = \begin{pmatrix}1 & 0\\ 0 & e^{i\theta}\end{pmatrix}$, written `R_(<theta>)` with numbers (`0`, `1.57`, `-0.5`) or `pi` expressions (`pi`, `-pi/2`, `pi/4`, `2*pi/3`).

### Naming and validation rules

`#` starts a comment anywhere on a line. Blank lines are ignored while keeping 1-based line numbers in errors and warnings. Instruction keywords and gate names are case-insensitive; user identifiers (`[A-Za-z_][A-Za-z0-9_]*`) keep their case.

Keywords and built-in gate names (`H`, `CNOT`, `I2`, `R_...`, and similar) are reserved and cannot name registers, subregisters, unitaries, or classical results. Names like `R`, `R1`, and `S1` are valid.

Redefining a name of the same kind (such as overwriting `U`, re-initializing `R`, re-selecting `S1`, or reusing `RES`) emits an `AssemblerWarning` citing both lines while keeping snapshots on earlier instructions. Re-initializing a register invalidates any subregisters previously sliced from it. Reusing a name across different kinds raises `AssemblerError`, as do unknown instructions, bad operand counts or types, invalid bitstrings, out-of-bounds `SELECT` slices, undefined names, malformed `I<n>` or `R_(...)` gates, and qubit-width mismatches in `APPLY` or `CONCAT`.

## Sample CLI output

### Valid program

Input:
```text
INITIALIZE R 2
U TENSOR H H
APPLY U R
MEASURE R RES
```
Output (`exit 0`):
```text
Assembled 4 instruction(s), 1 register(s), 0 subregister(s), 1 unitary variable(s), 0 warning(s).
  [1] INITIALIZE R size=2 state=|00>
  [2] U = TENSOR(H, H) [2q]
  [3] APPLY U (2q) -> R (R[0:2])
  [4] MEASURE R (R[0:2]) -> RES
```

### Variable redefinition warning

Input:
```text
INITIALIZE R 2
U TENSOR H H
APPLY U R
U TENSOR I2 I2
MEASURE R RES
```
Output (`stderr` then `stdout`, `exit 0`):
```text
Line 4: warning: Redefining unitary 'U' (previously defined on line 2)
Assembled 5 instruction(s), 1 register(s), 0 subregister(s), 1 unitary variable(s), 1 warning(s).
  [1] INITIALIZE R size=2 state=|00>
  [2] U = TENSOR(H, H) [2q]
  [3] APPLY U (2q) -> R (R[0:2])
  [4] U = TENSOR(I2, I2) [2q]
  [5] MEASURE R (R[0:2]) -> RES
```

### Validation error

Input:
```text
INITIALIZE R 2
APPLY H R
```
Output (`stderr`, `exit 1`):
```text
Error: Line 2: Dimension mismatch in APPLY: 'H' operates on 1 qubit(s), but 'R' has 2
```

## How the emulator works

Each $n$-qubit register ($n \ge 1$) holds its own $2^n$-element complex state vector.

1. `INITIALIZE R [bits]` allocates $2^n$ zeros with `1.0` at index `int(bits, 2)`.
2. `build_matrix` (`src/matrices.py`) builds and caches the $2^m \times 2^m$ unitary matrix for primitive and composite expressions (`CONCAT`, `TENSOR`, `INVERSE`, `CONTROL`).
3. `APPLY U S` on slice `[k, k+m)` of an $n$-qubit register computes $(I_{2^k} \otimes U \otimes I_{2^{n-k-m}})|\psi\rangle$ by reshaping the state to $(2^k, 2^m, 2^{n-k-m})$ and contracting $U$ against the middle axis. This matches `expand_operator` (checked in `test_reshape_apply_matches_identity_padding`) without allocating a $2^n \times 2^n$ matrix, so 20-qubit registers run in under a second (tested across 1 to 5 qubits in the unit suite).
4. `MEASURE S RES` sums $|c_k|^2$ over basis states matching each slice outcome $x$, samples $x$ according to $P(x)$, zeroes inconsistent amplitudes, divides the surviving slice by $\sqrt{P(x)}$, and records `x` in `RES`.
5. Every `APPLY` verifies that the state vector remains normalized.

## Example programs

Each program in `examples/` has a recorded run in `examples/outputs/` generated with `--run --trace --seed 7 --shots 1000`.

| Program | What it shows | Expected result |
| :--- | :--- | :--- |
| `bell.ql` | Entanglement with `H` + `CNOT` | `00` or `11`, ~50% each |
| `ghz.ql` | 4-qubit GHZ via `SELECT` + chained `CNOT` | `0000` or `1111`, ~50% each |
| `superposition.ql` | `H⊗H⊗H` on 3 qubits | all 8 outcomes, ~1/8 each |
| `interference.ql` | `H·R_(π)·H = X` | always `1` |
| `toffoli_inverse.ql` | `TOFFOLI` truth table and `INVERSE` undoing a circuit | `111`, then `01` |
| `partial_measure.ql` | Measuring one qubit of a Bell pair collapses the other | `FIRST == SECOND` every run |
| `deutsch.ql` | Deutsch's algorithm, balanced oracle `f(x)=x` | always `1` |
| `invalid_qubit_index.ql` | Assembler rejects an out-of-range `SELECT` | error, exit 1 |

Excerpt (`bell.ql`):
```text
Final quantum state:
  R (2q) = (1.0000)|11>
Measurement results:
  RES = 11
Measurement counts over 1000 shots:
  RES = 00: 502 (0.5020)
  RES = 11: 498 (0.4980)
```

## Limitations and open items

- `CONCAT A B` multiplies matrices as $A \cdot B$ (so `B` acts on the state first), qubit 0 is the most significant bit, and `CONTROL` places the control on qubit 0. If you want the opposite convention, `src/matrices.py` is the single place to change.
- `SELECT` slices a contiguous range of qubits. Gates between non-adjacent qubits (such as a `CNOT` between qubits 0 and 2) require `SWAP` gates first.
- `--shots` counts outcomes per classical variable independently, so joint correlations across two separate `MEASURE` variables (such as `FIRST == SECOND` in `partial_measure.ql`) do not show up in the shot summary; `test_partial_measurement_collapses_rest_of_register` checks them on individual runs.
- `tests/test_assembler.py` covers core validation and redefinition snapshots; additional Chapter 7 edge-case tests (Exercise 7.2.1, Example 7.2.3, Exercise 7.2.4, angle parsing edge cases, invalid `I<n>` sizes, and assembler CLI flags) are still open.
