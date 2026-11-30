# Quantum Computer Assembler and Emulator (`qlang`)

> **Status: Under Construction**
> Phase 1 (Quantum Assembler core + CLI) is implemented. Expanded Phase 1 unit tests and Phase 2 (Quantum Computer Emulator) are still in progress.

A from-scratch **Quantum Computer Assembler and Emulator** in Python modeled on Chapter 7 (*Programming Languages* / QRAM model) of *Quantum Computing for Computer Scientists* (Yanofsky & Mannucci).

**Project Constraints:**
- Built completely from scratch without Qiskit, Cirq, PennyLane, or any external quantum computing library.
- **Phase 1 (Assembler):** Uses the Python standard library only at runtime (`pytest` for testing).
- **Phase 2 (Emulator, planned):** Will use `NumPy` for linear algebra and state-vector matrix operations.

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

### Phase 2 (Quantum Computer Emulator — Planned)
- [ ] Represent $N$-qubit quantum registers as $2^N$-element complex state vectors using `NumPy` (configurable $N$).
- [ ] Build unitary matrices for primitive gates (`H`, `R_(theta)`, `I_n`, `CNOT`, `X`, `Y`, `Z`, `S`, `T`, `SWAP`, `TOFFOLI`).
- [ ] Evaluate composite unitary expressions (`CONCAT`, `TENSOR`, `INVERSE`, `CONTROL`) and identity-pad subregister operations ($I \otimes U \otimes I$).
- [ ] Compute outcome probabilities ($|c_x|^2$), simulate full and partial register measurements with state collapse, and print state evolution and classical results.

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
│   └── program.py           # Program IR, operations, errors, and warnings
└── tests/
    ├── __init__.py
    └── test_assembler.py    # Starter pytest tests for the assembler
```

---

## Setup, Running, and Testing

### 1. Environment Setup
```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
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

### 4. Python API
```python
from src import AssemblerError, assemble

program = assemble("INITIALIZE R 2\nU TENSOR H H\nAPPLY U R\nMEASURE R RES\n")
print(program.format_summary())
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

### Built-in Gates
- **Single-qubit (`1q`):** `H`, `X`, `Y`, `Z`, `S`, `T`, `I` (alias for `I2`)
- **Multi-qubit:** `CNOT` (`2q`), `SWAP` (`2q`), `TOFFOLI` (`3q`)
- **Identity family:** `I<n>` where $n = 2^k \ge 2$ (`I2` = `1q`, `I4` = `2q`, `I8` = `3q`, ...)
- **Phase shift (`1q`):** `R_(<theta>)` accepting numbers (`0`, `1.57`, `-0.5`) or `pi` expressions (`pi`, `-pi/2`, `pi/4`, `2*pi/3`)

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
