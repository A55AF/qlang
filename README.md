# Quantum Computer Assembler and Emulator (`qlang`)

> **Status:** Phase 1 (Quantum Assembler) and Phase 2 (state-vector Quantum Computer Emulator) are implemented. Expanded Phase 1 edge-case tests are still in progress.

A from-scratch **Quantum Computer Assembler and Emulator** in Python modeled on Chapter 7 (*Programming Languages* / QRAM model) of *Quantum Computing for Computer Scientists* (Yanofsky & Mannucci).

**Project Constraints:**
- Built completely from scratch without Qiskit, Cirq, PennyLane, or any external quantum computing library.
- **Phase 1 (Assembler):** Uses the Python standard library only at runtime (`pytest` for testing).
- **Phase 2 (Emulator):** Uses `NumPy` only for general linear algebra (arrays, `kron`, matrix products). Every gate and operation is implemented in this repo.

---

## What Is Implemented (Phase 1)

- Line-oriented parser and semantic validator (`src/assembler.py`, `src/gates.py`, `src/program.py`).
- Chapter 7 QRAM instructions: `INITIALIZE`, `SELECT` (including nested subregisters), `APPLY`, and `MEASURE`.
- Unitary composition macros: `CONCAT`, `TENSOR`, `INVERSE`, and `CONTROL`.
- Built-in gates: `H`, `X`, `Y`, `Z`, `S`, `T`, `I` / `I<2^k>`, `CNOT`, `SWAP`, `TOFFOLI`, and parameterized `R_(<theta>)`.
- `#` comments (full-line and inline) and 1-based line diagnostics.
- Strict validation (`AssemblerError`) for unknown instructions, wrong operand counts/types, reserved gate/keyword names, out-of-bounds `SELECT` slices, stale subregisters, and qubit-width mismatches.
- Non-fatal redefinition warnings (`AssemblerWarning`) when overwriting an existing variable of the same kind while preserving snapshots on earlier instructions.
- CLI validator (`python -m src`) with human-readable summaries and `--json` IR output.
- Starter `pytest` smoke suite (`tests/test_assembler.py`).

---

## TODOs and Next Phase

### Phase 1 (Remaining)
- [ ] Expand `tests/test_assembler.py` with full Chapter 7 edge cases (Exercise 7.2.1, Example 7.2.3, Exercise 7.2.4, angle parsing edge cases, invalid `I<n>` sizes, and CLI tests).

### Phase 2 (Quantum Computer Emulator — Implemented)
- [x] $N$-qubit registers stored as $2^N$-element complex state vectors (any $N \ge 1$, one vector per register).
- [x] Unitary matrices for every built-in gate (`src/matrices.py`).
- [x] Composite unitaries: `CONCAT` → $U_1 U_2$, `TENSOR` → $U_1 \otimes U_2$, `INVERSE` → $U_1^\dagger$, `CONTROL` → $|0\rangle\langle 0| \otimes I + |1\rangle\langle 1| \otimes U_1$.
- [x] Applying gates to subregisters, equivalent to $I \otimes U \otimes I$ (see below).
- [x] Outcome probabilities $|c_x|^2$, full and partial measurement with collapse and renormalization, seeded randomness, multi-shot counts.
- [x] CLI display of the final state, probabilities, measurement results, and an optional per-instruction trace.
- [x] Correctness tests (`tests/test_emulator.py`) and example programs with recorded outputs (`examples/`).

---

## Project Structure

```text
qlang/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py          # Public Phase 1 API exports
│   ├── __main__.py          # CLI entry point (python -m src)
│   ├── assembler.py         # Line tokenizer, symbol table, and semantic validator
│   ├── gates.py             # Built-in gates, angle parser, and reserved-name checks
│   ├── program.py           # Program IR, operations, errors, and warnings
│   ├── matrices.py          # Phase 2: gate matrices and composite unitary builder
│   └── emulator.py          # Phase 2: state-vector registers, gate application, measurement
├── examples/                # Sample .ql programs; outputs/ holds their recorded runs
└── tests/
    ├── __init__.py
    ├── test_assembler.py    # Starter pytest tests for the assembler
    └── test_emulator.py     # Emulator correctness tests (gates, circuits, measurement, CLI)
```

---

## Setup, Running, and Testing

### 1. Environment Setup
```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip ...
```

### 2. Run Automated Tests
```bash
.venv/bin/pytest -v
```

### 3. Run the Assembler CLI
Assemble and validate a quantum assembly file (or `-` to read from `stdin`):
```bash
.venv/bin/python -m src path/to/program.ql
.venv/bin/python -m src path/to/program.ql --json
```

Quick check from `stdin`:
```bash
printf "INITIALIZE R 2\nU TENSOR H H\nAPPLY U R\nMEASURE R RES\n" | .venv/bin/python -m src -
```

### 4. Run Programs on the Emulator
```bash
.venv/bin/python -m src examples/bell.ql --run                          # run once
.venv/bin/python -m src examples/bell.ql --run --seed 7                 # reproducible measurement
.venv/bin/python -m src examples/bell.ql --shots 1000                   # outcome counts over 1000 runs
.venv/bin/python -m src examples/bell.ql --trace                        # state after every instruction
```

| Flag | Meaning |
| :--- | :--- |
| `--run` | Execute the program and print the final state, probabilities, and measurement results. |
| `--seed N` | Seed the random number generator used for measurement. |
| `--shots N` | Also run the program `N` times and print how often each result occurred. |
| `--trace` | Print the state of every register after each instruction. |
| `--precision N` | Decimal places shown (default 4). |

Without `--run`, `--shots`, or `--trace` the CLI only validates (Phase 1 behavior).

### 5. Python API
```python
from src import assemble, run_program, Emulator

program = assemble("INITIALIZE R 2\nU TENSOR H I\nAPPLY U R\nAPPLY CNOT R\nMEASURE R RES\n")
result = run_program(program, seed=1)
print(result.format_report())            # final state, probabilities, results
print(result.registers["R"].state)       # raw NumPy state vector
print(Emulator(seed=1).run_shots(program, 1000))   # {'RES': Counter({'00': ..., '11': ...})}
```

---

## Assembly Language Syntax

### Core Instructions & Gate Macros

| Form | Syntax | Description |
| :--- | :--- | :--- |
| Register Init | `INITIALIZE <R> <SIZE\|[BITS]>` | Allocate `R` with `<SIZE>` qubits in `\|0...0>`, or bitstring e.g. `[01110001]`. |
| Subregister | `SELECT <S> <R> <OFFSET> <NUMQUBITS>` | Bind `S` to `NUMQUBITS` contiguous qubits starting at 0-based `OFFSET` in `R` (supports nested `SELECT`). |
| Apply Gate | `APPLY <U> <R>` | Apply unitary `U` to register or subregister `R` (`U` and `R` qubit counts must match). |
| Measure | `MEASURE <R> <RES>` | Measure register or subregister `R` and store classical bits under `RES`. |
| Composition | `<U> CONCAT <U1> <U2>` | Sequential product $U_1 \cdot U_2$ (`U1` and `U2` must have the same qubit count). |
| Tensor Product | `<U> TENSOR <U1> <U2>` | Parallel Kronecker product $U_1 \otimes U_2$ (`qubits(U) = qubits(U1) + qubits(U2)`). |
| Inverse | `<U> INVERSE <U1>` | Adjoint $U_1^\dagger$ (same qubit count as `U1`). |
| Controlled-$U$ | `<U> CONTROL <U1>` | Controlled gate $C(U_1)$ (`1 + qubits(U1)` qubits: qubit 0 is control). |

### Qubit Ordering
Qubit 0 is the **leftmost** (most significant) bit. A register in state $|q_0 q_1 \dots q_{n-1}\rangle$ is stored at index `int("q0q1...", 2)` of its state vector, so `INITIALIZE R [01]` means $q_0 = 0$, $q_1 = 1$. `U1 TENSOR U2` puts `U1` on the first (leftmost) qubits.

### Built-in Gates
- **Single-qubit (`1q`):** `H`, `X`, `Y`, `Z`, `S`, `T`, `I` (alias for `I2`)
- **Multi-qubit:** `CNOT` (`2q`), `SWAP` (`2q`), `TOFFOLI` (`3q`)
- **Identity family:** `I<n>` where $n = 2^k \ge 2$ (`I2` = `1q`, `I4` = `2q`, `I8` = `3q`, ...)
- **Gate conventions:** `CNOT` = control q0, target q1. `TOFFOLI` = controls q0, q1, target q2. `CONTROL U` = control q0, `U` on the remaining qubits.
- **Phase shift (`1q`):** $R_\theta = \begin{pmatrix}1 & 0\\ 0 & e^{i\theta}\end{pmatrix}$, written `R_(<theta>)` accepting numbers (`0`, `1.57`, `-0.5`) or `pi` expressions (`pi`, `-pi/2`, `pi/4`, `2*pi/3`)

### Lexical, Naming, and Validation Rules
- **Comments & lines:** `#` starts a comment anywhere on a line; blank lines are ignored while preserving 1-based line numbers.
- **Case rules:** Instruction keywords and gate names are case-insensitive; user identifiers (`[A-Za-z_][A-Za-z0-9_]*`) preserve case.
- **Reserved names (Error):** Keywords and built-in gate names (`H`, `CNOT`, `I2`, `R_...`, etc.) cannot be used as register, subregister, unitary, or classical names. Plain register names such as `R`, `R1`, and `S1` are valid.
- **Redefinition behavior:**
  - **Same kind** (e.g., overwriting `U`, re-initializing `R`, re-selecting `S1`, or reusing `RES`): allowed, emits an `AssemblerWarning` citing both line numbers, and keeps snapshots on earlier instructions. Re-initializing `R` invalidates older subregisters tied to `R`.
  - **Cross kind** (e.g., naming a unitary `R` when register `R` exists): raises `AssemblerError`.
- **Errors (`AssemblerError`):** Unknown instructions (e.g., `INITIALIZER`), wrong operand count/type, invalid register size or bitstring, out-of-bounds `SELECT`, undefined identifier, invalid `I<n>` or `R_(...)`, and dimension mismatches in `APPLY` or `CONCAT`.

---

## Sample Inputs and CLI Outputs

### Valid Program (Equal Superposition)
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

### Variable Redefinition (Warning)
Input:
```text
INITIALIZE R 2
U TENSOR H H
APPLY U R
U TENSOR I2 I2
MEASURE R RES
```
Output (`warnings` on `stderr`, summary on `stdout`, `exit 0`):
```text
Line 4: warning: Redefining unitary 'U' (previously defined on line 2)
Assembled 5 instruction(s), 1 register(s), 0 subregister(s), 1 unitary variable(s), 1 warning(s).
  [1] INITIALIZE R size=2 state=|00>
  [2] U = TENSOR(H, H) [2q]
  [3] APPLY U (2q) -> R (R[0:2])
  [4] U = TENSOR(I2, I2) [2q]
  [5] MEASURE R (R[0:2]) -> RES
```

### Invalid Program (Error)
Input:
```text
INITIALIZE R 2
APPLY H R
```
Output (`stderr`, `exit 1`):
```text
Error: Line 2: Dimension mismatch in APPLY: 'H' operates on 1 qubit(s), but 'R' has 2
```

---

## How the Emulator Works (Phase 2)

1. **`INITIALIZE R [bits]`** creates a state vector of $2^n$ zeros with a single `1` at index `int(bits, 2)`.
2. **Unitary definitions** (`CONCAT`, `TENSOR`, `INVERSE`, `CONTROL`) are turned into matrices by `build_matrix` (`src/matrices.py`), recursively and cached.
3. **`APPLY U S`** where `S` covers qubits `[k, k+m)` of an `n`-qubit register computes
   $|\psi'\rangle = (I_{2^k} \otimes U \otimes I_{2^{n-k-m}})\,|\psi\rangle$.
   Instead of building the full $2^n \times 2^n$ matrix, the state is reshaped to shape $(2^k, 2^m, 2^{n-k-m})$ and $U$ is multiplied into the middle axis. This gives exactly the same result (checked in `test_reshape_apply_matches_identity_padding` against `expand_operator`) while using far less memory, so registers of 20+ qubits stay practical.
4. **`MEASURE S RES`** computes $P(x) = \sum |c_k|^2$ over all basis states `k` whose selected bits equal `x`, picks `x` at random with those probabilities, sets every inconsistent amplitude to 0, renormalizes by $\sqrt{P(x)}$, and stores the bitstring `x` in `RES`.
5. After every `APPLY` the emulator checks that the state is still normalized.

## Example Programs

Each file in `examples/` has a recorded run in `examples/outputs/` (produced with `--run --trace --seed 7 --shots 1000`).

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

---

## Requirements Checklist

How each item in the project document is covered.

**Phase 1: Quantum Assembler**

| Requirement | Where |
| :--- | :--- |
| Instruction set based on Chapter 7 | `INITIALIZE`, `SELECT`, `APPLY`, `MEASURE`, `CONCAT`, `TENSOR`, `INVERSE`, `CONTROL` (`src/assembler.py`, `src/gates.py`) |
| Initialize quantum registers | `INITIALIZE R <size>` or `INITIALIZE R [bits]` |
| Gates on single or multiple qubits | `APPLY U R`, with 1-, 2- and 3-qubit built-ins and `TENSOR` for wider gates |
| Controlled operations | `CONTROL`, `CNOT`, `TOFFOLI` |
| Select qubits from a register | `SELECT S R <offset> <count>` (nestable) |
| Measure qubits and store results | `MEASURE R RES` |
| Parse and validate instructions | `assemble()` raises `AssemblerError` with the line number |
| Detect invalid instructions, operands and qubit indices | Unknown instructions, wrong operand counts, undefined names, dimension mismatches, out-of-range `SELECT` (`tests/test_assembler.py`, `examples/invalid_qubit_index.ql`) |

**Phase 2: Quantum Computer Emulator**

| Requirement | Where |
| :--- | :--- |
| State-vector representation | `QuantumRegister.state` (`src/emulator.py`) |
| Configurable number of qubits | Any register size; tested with 1–5 qubits, runs 20 qubits in under a second |
| Gates implemented with matrix operations | `build_matrix` (`src/matrices.py`); `QuantumRegister.apply` |
| Single- and multi-qubit gates on the right qubits | Subregister offset handling, `test_reshape_apply_matches_identity_padding` |
| Controlled operations | `controlled()` in `src/matrices.py`; CNOT/Toffoli truth-table tests |
| Measurement probabilities from amplitudes | `QuantumRegister.probabilities` ($|c_x|^2$) |
| Simulated measurement | `QuantumRegister.measure` (random choice by probability, then collapse) |
| Display final state and results | `--run` / `--trace` / `--shots` CLI output |

**Constraints and deliverables**

| Item | Where |
| :--- | :--- |
| No Qiskit/Cirq or other quantum framework | Only `numpy` (allowed) and `pytest` in `requirements.txt` |
| All gates and operations implemented by us | `src/matrices.py`, `src/emulator.py` |
| Assembler and emulator work together | `python -m src program.ql --run` assembles, then executes |
| Correctness shown with circuits and test cases | `tests/` (48 tests) and `examples/` |
| Source code, language documentation, examples with results | `src/`, this README, `examples/` + `examples/outputs/` |

## Assumptions and Known Limitations

- **Conventions follow this README, not a re-check of the book.** `CONCAT A B` is the matrix product $A \cdot B$ (so `B` acts first), qubit 0 is the leftmost bit, and `CONTROL` uses qubit 0 as the control. If Chapter 7 defines any of these differently, `src/matrices.py` is the single place to change.
- **`SELECT` picks a contiguous range of qubits.** Gates between non-adjacent qubits (e.g. CNOT from qubit 0 to qubit 2) need `SWAP`s to bring them together first.
- **Gate application uses a reshape instead of the full $I \otimes U \otimes I$ matrix.** The result is identical (proved by a test against `expand_operator`), but the large matrix is never built, so memory stays small.
- **Phase 1 validation has only starter tests** (`tests/test_assembler.py`); expanded edge-case tests are still on the TODO list.
- **Measurement is random.** Use `--seed` for repeatable output. With `--shots`, each classical variable's outcomes are counted separately, so correlations between variables (e.g. `FIRST == SECOND`) are not visible in the counts; `test_partial_measurement_collapses_rest_of_register` checks them instead.
