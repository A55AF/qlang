# Quantum computer assembler and emulator documentation

`qlang` implements a quantum assembly language and a state-vector quantum computer emulator in Python, modeled on the Quantum Random Access Memory (QRAM) architecture in Chapter 7 of *Quantum Computing for Computer Scientists* by Noson S. Yanofsky and Mirco A. Mannucci.

The project is split into two connected layers:

1. An assembler (`src/assembler.py`, `src/gates.py`, `src/program.py`) that parses quantum assembly source, validates register bounds, gate dimensions, and symbol usage, and produces a typed intermediate representation (`Program`). It uses only the Python standard library at runtime.
2. A state-vector emulator (`src/matrices.py`, `src/emulator.py`) that builds unitary matrices for primitive and composite gates, applies them to arbitrary registers and subregisters, computes outcome probabilities from state amplitudes, and simulates projective measurement with state collapse. It uses NumPy only for complex arrays and linear algebra (`kron`, matrix multiplication, `einsum`, random sampling). No quantum computing library (such as Qiskit, Cirq, or PennyLane) is used anywhere in the repository.

Both layers connect through the command-line interface in `src/__main__.py` (`python -m src`) and the Python API exported in `src/__init__.py`.

## Architecture and data flow

In the Chapter 7 QRAM model, a classical host sends instructions one at a time to a quantum processor holding addressable registers of qubits, and receives classical bitstrings back when qubits are measured. Quantum states obey the no-cloning theorem, so the language has no instruction to copy one quantum register into another. Measurements can appear anywhere in the instruction stream, collapsing the observed qubits (and any qubits entangled with them) while leaving other registers untouched.

```text
source (.ql / stdin)
  -> assemble()        [src/assembler.py, src/gates.py]
  -> Program IR        [src/program.py]
  -> Emulator.run()    [src/emulator.py, src/matrices.py]
  -> RunResult         (final state vectors, probabilities, classical bits, trace)
```

| Module | Responsibility |
| :--- | :--- |
| `src/program.py` | Dataclasses for `Program`, `RegisterInfo`, `SubregisterInfo`, `UnitaryExpr`, the five IR operations (`InitOp`, `SelectOp`, `DefineUnitaryOp`, `ApplyOp`, `MeasureOp`), `AssemblerError`, and `AssemblerWarning`. |
| `src/gates.py` | Keyword tables, fixed gate widths, `I<2^k>` dimension checks, safe `R_(<theta>)` angle parsing without `eval()`, and reserved-identifier rules. |
| `src/assembler.py` | Line tokenizer, symbol table, subregister root-offset resolution, dimension and bounds checks, and IR emission. |
| `src/matrices.py` | Explicit unitary matrices for primitive gates, recursive cached matrix construction (`build_matrix`), full-register Kronecker padding (`expand_operator`), and unitarity verification (`is_unitary`). |
| `src/emulator.py` | `QuantumRegister` state vector storage, tensor-axis gate application, Born-rule probabilities, projective measurement and collapse, trace capture, and multi-shot execution. |
| `src/__main__.py` | CLI driver for validation summaries, JSON IR inspection, single-run reports, per-instruction state traces, and multi-shot histograms. |

## Phase 1: Quantum assembly language specification

### Lexical structure and identifiers

Each line contains at most one instruction. `#` starts a comment that runs to the end of the line. Blank lines and comment-only lines are skipped while preserving 1-based line numbers for diagnostics. The tokenizer splits on whitespace outside parentheses so angle expressions with spaces such as `R_(pi / 4)` stay intact as a single token, and raises `AssemblerError` on unmatched `(` or `)`.

Instruction mnemonics and built-in gate names are case-insensitive (`initialize`, `Initialize`, and `INITIALIZE` are identical). User-defined identifiers must match `^[A-Za-z_][A-Za-z0-9_]*$` and keep their original case.

Four symbol kinds share the program namespace:

- Quantum registers (such as `R`, `R1`) hold $N \ge 1$ addressable qubits.
- Subregisters (such as `S1`, `Q0`) alias a contiguous slice of qubits inside a register or another subregister.
- Unitary variables (such as `U`, `HI`, `BINV`) store primitive or composite unitary expressions.
- Classical result variables (such as `RES`, `FIRST`) store measured bitstrings.

Keywords (`INITIALIZE`, `SELECT`, `APPLY`, `MEASURE`, `CONCAT`, `TENSOR`, `INVERSE`), fixed gate names (`H`, `X`, `Y`, `Z`, `S`, `T`, `I`, `CNOT`, `SWAP`, `TOFFOLI`), valid power-of-two identity names (`I2`, `I4`, `I8`, ...), and any name starting with `R_` are reserved and cannot be bound as user identifiers. Plain names such as `R`, `R1`, `S1`, or `I3` are not reserved (`I3` fails if used as a gate because 3 is not a power of two).

### Instruction set

#### Quantum machine commands

| Instruction | Syntax | Semantics |
| :--- | :--- | :--- |
| Initialize by size | `INITIALIZE <R> <SIZE>` | Allocates register `<R>` with `<SIZE>` qubits ($\text{SIZE} \ge 1$) in computational basis state $|0\dots 0\rangle$. |
| Initialize by bitstring | `INITIALIZE <R> [<BITS>]` | Allocates register `<R>` with `len(BITS)` qubits initialized to basis state $|\text{BITS}\rangle$, where `<BITS>` is a non-empty string of `0` and `1` characters (for example `[01110001]`). |
| Select subregister | `SELECT <S> <TARGET> <OFFSET> <NUMQUBITS>` | Binds `<S>` to `<NUMQUBITS>` ($\ge 1$) contiguous qubits starting at 0-based `<OFFSET>` ($\ge 0$) inside register or subregister `<TARGET>`. Nested selections resolve directly to the root register by adding offsets. |
| Apply unitary | `APPLY <U> <TARGET>` | Applies built-in gate or unitary variable `<U>` to register or subregister `<TARGET>`. The qubit width of `<U>` must equal the size of `<TARGET>`. |
| Measure qubits | `MEASURE <TARGET> <RES>` | Measures register or subregister `<TARGET>`, collapses the measured qubits (and any entangled partners in the same root register), and stores the observed bitstring in classical variable `<RES>`. |

#### Unitary composition macros

Unitary macros take a destination identifier first, followed by the operator keyword and one or two unitary operands (either built-in gates or previously defined unitary variables):

| Macro | Syntax | Width (qubits) | Matrix meaning |
| :--- | :--- | :--- | :--- |
| Concatenation | `<U> CONCAT <U1> <U2>` | $q(U_1)$ (requires $q(U_1) = q(U_2)$) | Matrix product $U_1 U_2$. Because state vectors are column vectors $U|\psi\rangle$, $U_2$ acts on the state first and $U_1$ acts second. |
| Tensor product | `<U> TENSOR <U1> <U2>` | $q(U_1) + q(U_2)$ | Kronecker product $U_1 \otimes U_2$, applying $U_1$ to the leading qubits and $U_2$ to the following qubits. |
| Inverse | `<U> INVERSE <U1>` | $q(U_1)$ | Conjugate transpose (adjoint) $U_1^\dagger = U_1^{-1}$, which undoes $U_1$. |

### Built-in gates and angle grammar

Chapter 7 defines the universal family $\{H, R_\theta, I_n, \text{CNOT}\}$. `qlang` provides that family together with standard Pauli, Clifford, $T$, `SWAP`, and `TOFFOLI` primitives:

| Gate token | Qubits | Matrix definition |
| :--- | :--- | :--- |
| `H` | 1 | $\frac{1}{\sqrt{2}}\begin{bmatrix}1 & 1 \\ 1 & -1\end{bmatrix}$ |
| `X` | 1 | $\begin{bmatrix}0 & 1 \\ 1 & 0\end{bmatrix}$ |
| `Y` | 1 | $\begin{bmatrix}0 & -i \\ i & 0\end{bmatrix}$ |
| `Z` | 1 | $\begin{bmatrix}1 & 0 \\ 0 & -1\end{bmatrix}$ |
| `S` | 1 | $\begin{bmatrix}1 & 0 \\ 0 & i\end{bmatrix}$ (equal to `R_(pi/2)`) |
| `T` | 1 | $\begin{bmatrix}1 & 0 \\ 0 & e^{i\pi/4}\end{bmatrix}$ (equal to `R_(pi/4)`) |
| `R_(<theta>)` | 1 | $\begin{bmatrix}1 & 0 \\ 0 & e^{i\theta}\end{bmatrix}$ |
| `I` or `I<2^k>` | $k$ ($2^k \ge 2$) | $2^k \times 2^k$ identity matrix $I_{2^k}$ (`I` aliases `I2`, `I4` is 2 qubits, `I8` is 3 qubits, and so on). |
| `CNOT` | 2 | $\begin{bmatrix}1&0&0&0\\0&1&0&0\\0&0&0&1\\0&0&1&0\end{bmatrix}$ (control on qubit 0, target on qubit 1). |
| `SWAP` | 2 | $\begin{bmatrix}1&0&0&0\\0&0&1&0\\0&1&0&0\\0&0&0&1\end{bmatrix}$ |
| `TOFFOLI` | 3 | $8 \times 8$ controlled-controlled-NOT (controls on qubits 0 and 1, target on qubit 2; swaps $\|110\rangle \leftrightarrow \|111\rangle$). |

Phase shift angles inside `R_(<theta>)` are parsed without `eval()` by `parse_angle` in `src/gates.py`. Accepted forms are:

- Finite decimal numbers: `0`, `1.5708`, `-0.5`.
- Multiples of $\pi$: `pi`, `+pi`, `-pi`, or `<float>*pi` (such as `2*pi`, `-1.5*pi`).
- Either of the above divided by a non-zero finite float: `pi/4`, `-pi/2`, `2*pi/3`, `1.0/3`.

Empty angles, multiple `/` operators, zero divisors, `nan`/`inf`, or malformed tokens such as `R_(abc)` raise `AssemblerError` with the source line number.

### Semantic validation, snapshots, and redefinition rules

The assembler validates every instruction in source order and raises `AssemblerError("Line <n>: <reason>")` on any of the following:

- Unknown instruction mnemonics (for example `INITIALIZER R 2`) or unitary macros missing their destination name (for example `TENSOR H H` instead of `U TENSOR H H`).
- Wrong operand counts on any command or macro.
- Non-integer or out-of-range numeric arguments (`SIZE < 1`, `OFFSET < 0`, `NUMQUBITS < 1`), or malformed bitstrings (`[]`, `[012]`, `[01`).
- Out-of-bounds subregister slices where `OFFSET + NUMQUBITS` exceeds the size of the parent register or subregister.
- Undefined registers, subregisters, gates, or unitary variables, or non-power-of-two identity gates such as `I3`.
- Reserved names used as identifiers, or reusing an existing identifier for a different symbol kind (for example naming a unitary `R` after `INITIALIZE R 2`).
- Qubit-width mismatches in `APPLY <U> <TARGET>` or `<U> CONCAT <U1> <U2>`.

Redefining a symbol of the *same* kind is permitted and produces a non-fatal `AssemblerWarning` citing both line numbers:

- Overwriting a unitary variable (`U`) leaves earlier `ApplyOp` instructions untouched because each `ApplyOp` stores a snapshot of the `UnitaryExpr` resolved at its own line. Operands are resolved before binding the destination, so self-updates such as `U CONCAT U H` extend the previous definition of `U`.
- Re-initializing an existing register (`INITIALIZE R ...`) resets `R` at that point in execution and invalidates all subregisters previously sliced from `R` (so an older subregister cannot index past a resized register). Using an invalidated subregister later raises `AssemblerError` pointing to the line where `R` was re-initialized.

## Phase 2: Quantum computer emulator design

### State-vector representation and qubit ordering

Each initialized register of $N$ qubits ($N \ge 1$) is stored in a `QuantumRegister` object holding a complex 1D NumPy array `state` of length $2^N$:

$$|\psi\rangle = \sum_{x=0}^{2^N - 1} c_x |x\rangle, \qquad \sum_{x=0}^{2^N - 1} |c_x|^2 = 1$$

Qubit 0 is the leftmost (most significant) bit of the binary index $x$. A basis state $|q_0 q_1 \dots q_{N-1}\rangle$ sits at array index `int("q0q1...q(N-1)", 2)`:

- `INITIALIZE R [101]` allocates an 8-element vector with `state[5] = 1.0 + 0.0j` ($5 = 101_2$).
- `U1 TENSOR U2` places $U_1$ on the lower-numbered (leftmost) qubits and $U_2$ on the higher-numbered qubits, matching `np.kron(U1, U2)`.
- Separate registers hold independent state vectors until replaced by another `INITIALIZE`.

### Unitary matrix construction and subregister gate application

`build_matrix(expr)` in `src/matrices.py` recursively builds the $2^m \times 2^m$ unitary matrix for any `UnitaryExpr` tree and caches the result with `@lru_cache(maxsize=None)` (marking cached arrays read-only so callers cannot mutate shared matrices).

When `APPLY U TARGET` targets a slice of $m$ contiguous qubits starting at `offset` within an $N$-qubit root register, the textbook operator on the full register is:

$$U_{\text{full}} = I_{2^{\text{offset}}} \otimes U \otimes I_{2^{N - \text{offset} - m}}$$

`expand_operator(u, offset, total_qubits)` constructs $U_{\text{full}}$ explicitly for testing. At runtime, `QuantumRegister.apply(u, offset)` computes the identical state update without allocating a $2^N \times 2^N$ matrix: it reshapes `self.state` into a 3-axis tensor of shape $(2^{\text{offset}}, 2^m, 2^{N - \text{offset} - m})$, contracts the $2^m \times 2^m$ matrix $U$ into axis 1 via `np.einsum("ij,ajb->aib", u, psi)`, and flattens back to length $2^N$. After every `APPLY`, the emulator checks that $\langle\psi|\psi\rangle = 1$ within $10^{-9}$. Because the full $2^N \times 2^N$ matrix is never materialized, registers of 20 qubits ($2^{20} = 1{,}048{,}576$ amplitudes) execute single- and two-qubit gates in under a second.

### Outcome probabilities and projective measurement

Given a target slice of `num_qubits` ($m$) starting at `offset` in an $N$-qubit register, `QuantumRegister.probabilities(offset, num_qubits)` reshapes the state vector to $(2^{\text{offset}}, 2^m, 2^{N - \text{offset} - m})$ and sums $|c_x|^2$ over axes 0 and 2:

$$P(y) = \sum_{a=0}^{2^{\text{offset}}-1} \sum_{b=0}^{2^{N-\text{offset}-m}-1} |\psi_{a, y, b}|^2, \qquad y \in \{0, \dots, 2^m - 1\}$$

For a full-register measurement ($\text{offset} = 0, m = N$), this reduces to $P(x) = |c_x|^2$ for each basis state.

`QuantumRegister.measure(rng, offset, num_qubits)` simulates measurement in four steps:

1. Compute $P(y)$ for all $2^m$ slice outcomes and verify $\sum_y P(y) \approx 1$ (within $10^{-6}$).
2. Draw an outcome $y^* \in \{0, \dots, 2^m - 1\}$ weighted by $P(y)$ using the emulator's `numpy.random.Generator` (`seed` makes runs reproducible).
3. Allocate a zero tensor of shape $(2^{\text{offset}}, 2^m, 2^{N - \text{offset} - m})$ and set slice `[:, y*, :]` to `amps[:, y*, :] / sqrt(P(y*))`. Non-matching basis states stay zero and the surviving slice has unit norm.
4. Flatten the tensor back into `self.state` and store the $m$-bit binary string of $y^*$ under `<RES>`.

## Running the assembler and emulator

### Command-line usage

Install dependencies (`numpy` and `pytest`) in a virtual environment and invoke `python -m src`:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt

# Validate only (prints instruction summary; exits 1 on syntax/semantic errors)
.venv/bin/python -m src examples/bell.ql
.venv/bin/python -m src examples/bell.ql --json

# Assemble and execute on the emulator
.venv/bin/python -m src examples/bell.ql --run --seed 7
.venv/bin/python -m src examples/bell.ql --run --trace --seed 7 --shots 1000
```

| CLI argument | Effect |
| :--- | :--- |
| `source` | Path to a `.ql` assembly file, or `-` to read source from `stdin`. |
| `--json` | Emit the validated `Program` IR and warnings as formatted JSON without running the emulator. |
| `--run` | Execute the assembled program once and print final register states, non-zero basis probabilities, and classical measurement results. |
| `--seed N` | Seed `numpy.random.default_rng(N)` for deterministic measurements. |
| `--shots N` | Execute the program `N` times ($\ge 1$) and print empirical outcome counts and frequencies per classical variable (implies `--run`). |
| `--trace` | Print the ket representation of every initialized register after each instruction (implies `--run`). |
| `--precision N` | Number of decimal places shown for amplitudes, probabilities, and shot frequencies (default `4`; amplitudes with $|c_x| < 10^{-(\text{precision}+1)}$ are omitted). |

### Python API

```python
from src import Emulator, assemble, build_matrix, expand_operator, run_program

program = assemble(
    """
    INITIALIZE R 2
    HI TENSOR H I
    APPLY HI R
    APPLY CNOT R
    MEASURE R RES
    """
)
result = run_program(program, seed=7, trace=True)
print(result.format_report())
counts = Emulator(seed=7).run_shots(program, shots=1000)
```

## Example programs and execution results

All eight sample programs live in `examples/`, with recorded CLI outputs in `examples/outputs/` generated via:

```bash
python -m src examples/<name>.ql --run --trace --seed 7 --shots 1000
```

### 1. Bell pair entanglement (`examples/bell.ql`)

`bell.ql` prepares $|\Phi^+\rangle = \frac{1}{\sqrt{2}}(|00\rangle + |11\rangle)$ with $H \otimes I$ followed by `CNOT`, then measures both qubits.

Program:
```text
# Bell state (|00> + |11>)/sqrt(2): H on qubit 0, then CNOT (control q0, target q1)
INITIALIZE R 2
HI TENSOR H I
APPLY HI R
APPLY CNOT R
MEASURE R RES        # always 00 or 11, each ~50%
```

Execution output (`examples/outputs/bell.txt`):
```text
Execution trace:
  [2] INITIALIZE R |00>
        R = (1.0000)|00>
  [3] DEFINE_UNITARY (no state change)
        R = (1.0000)|00>
  [4] APPLY HI -> R[0:2]
        R = (0.7071)|00> + (0.7071)|10>
  [5] APPLY CNOT -> R[0:2]
        R = (0.7071)|00> + (0.7071)|11>
  [6] MEASURE R[0:2] -> RES = 11
        R = (1.0000)|11>
Final quantum state:
  R (2q) = (1.0000)|11>
Probabilities:
  R |11>: 1.0000
Measurement results:
  RES = 11
Measurement counts over 1000 shots:
  RES = 00: 502 (0.5020)
  RES = 11: 498 (0.4980)
```

### 2. Four-qubit GHZ state via subregisters (`examples/ghz.ql`)

Chaining `CNOT` across adjacent 2-qubit `SELECT` slices `(0,1)`, `(1,2)`, and `(2,3)` after a Hadamard on qubit 0 produces $\frac{1}{\sqrt{2}}(|0000\rangle + |1111\rangle)$.

Program:
```text
# 4-qubit GHZ state (|0000> + |1111>)/sqrt(2) built with SELECT + CNOT chain
INITIALIZE R 4
SELECT Q0 R 0 1
APPLY H Q0
SELECT P01 R 0 2
SELECT P12 R 1 2
SELECT P23 R 2 2
APPLY CNOT P01
APPLY CNOT P12
APPLY CNOT P23
MEASURE R RES
```

Execution output excerpt (`examples/outputs/ghz.txt`):
```text
  [8] APPLY CNOT -> R[0:2]
        R = (0.7071)|0000> + (0.7071)|1100>
  [9] APPLY CNOT -> R[1:3]
        R = (0.7071)|0000> + (0.7071)|1110>
  [10] APPLY CNOT -> R[2:4]
        R = (0.7071)|0000> + (0.7071)|1111>
  [11] MEASURE R[0:4] -> RES = 1111
        R = (1.0000)|1111>
Measurement counts over 1000 shots:
  RES = 0000: 502 (0.5020)
  RES = 1111: 498 (0.4980)
```

### 3. Uniform 3-qubit superposition (`examples/superposition.ql`)

Nested `TENSOR` macros build $H \otimes H \otimes H$ on 3 qubits, giving each of the 8 basis states amplitude $\frac{1}{2\sqrt{2}} \approx 0.3536$ and probability $1/8 = 0.125$.

Program:
```text
# Uniform superposition over 3 qubits: every outcome has probability 1/8
INITIALIZE R 3
HH TENSOR H H
HHH TENSOR HH H
APPLY HHH R
MEASURE R RES
```

Execution output excerpt (`examples/outputs/superposition.txt`):
```text
  [5] APPLY HHH -> R[0:3]
        R = (0.3536)|000> + (0.3536)|001> + (0.3536)|010> + (0.3536)|011> + (0.3536)|100> + (0.3536)|101> + (0.3536)|110> + (0.3536)|111>
  [6] MEASURE R[0:3] -> RES = 101
        R = (1.0000)|101>
Measurement counts over 1000 shots:
  RES = 000: 124 (0.1240)
  RES = 001: 133 (0.1330)
  RES = 010: 122 (0.1220)
  RES = 011: 123 (0.1230)
  RES = 100: 126 (0.1260)
  RES = 101: 118 (0.1180)
  RES = 110: 133 (0.1330)
  RES = 111: 121 (0.1210)
```

### 4. Phase interference (`examples/interference.ql`)

Because $R_\pi = Z$ and $H Z H = X$, composing `H`, `R_(pi)`, and `H` with `CONCAT` cancels the $|0\rangle$ amplitude and sends $|0\rangle$ to $|1\rangle$ with probability `1.0`.

Program:
```text
# Phase interference: H R_(pi) H = H Z H = X, so |0> -> |1> with certainty
INITIALIZE R 1
A CONCAT R_(pi) H    # R_(pi) * H (H acts first)
U CONCAT H A
APPLY U R
MEASURE R RES        # always 1
```

Execution output excerpt (`examples/outputs/interference.txt`):
```text
  [5] APPLY U -> R[0:1]
        R = (1.0000)|1>
  [6] MEASURE R[0:1] -> RES = 1
        R = (1.0000)|1>
Measurement counts over 1000 shots:
  RES = 1: 1000 (1.0000)
```

### 5. Toffoli gate and circuit inversion (`examples/toffoli_inverse.ql`)

Two independent registers run in one program: `TOFFOLI` flips the target of `R` from $|110\rangle$ to $|111\rangle$, and `R2` applies an entangling gate `B` (built with `R_(pi/3)` and `CNOT`) followed by `INVERSE B` to return to $|01\rangle$.

Program:
```text
# Toffoli flips the target only when both controls are 1; INVERSE undoes a circuit
INITIALIZE R [110]
APPLY TOFFOLI R      # |110> -> |111>
MEASURE R AFTER_TOFFOLI
INITIALIZE R2 [01]
C TENSOR H R_(pi/3)
B CONCAT CNOT C
BINV INVERSE B
APPLY B R2
APPLY BINV R2        # back to |01>
MEASURE R2 ROUND_TRIP
```

Execution output excerpt (`examples/outputs/toffoli_inverse.txt`):
```text
  [3] APPLY TOFFOLI -> R[0:3]
        R = (1.0000)|111>
  [9] APPLY B -> R2[0:2]
        R = (1.0000)|111>
        R2 = (0.3536+0.6124i)|01> + (0.3536+0.6124i)|10>
  [10] APPLY BINV -> R2[0:2]
        R = (1.0000)|111>
        R2 = (1.0000)|01>
Measurement counts over 1000 shots:
  AFTER_TOFFOLI = 111: 1000 (1.0000)
  ROUND_TRIP = 01: 1000 (1.0000)
```

### 6. Partial measurement and entanglement collapse (`examples/partial_measure.ql`)

Measuring qubit 0 of a Bell pair collapses qubit 1 at the same time, so the second `MEASURE` on qubit 1 always matches the first.

Program:
```text
# Measuring one half of a Bell pair collapses the other half
INITIALIZE R 2
HI TENSOR H I
APPLY HI R
APPLY CNOT R
SELECT Q0 R 0 1
SELECT Q1 R 1 1
MEASURE Q0 FIRST     # random 0 or 1
MEASURE Q1 SECOND    # always equal to FIRST
```

Execution output excerpt (`examples/outputs/partial_measure.txt`):
```text
  [5] APPLY CNOT -> R[0:2]
        R = (0.7071)|00> + (0.7071)|11>
  [8] MEASURE R[0:1] -> FIRST = 1
        R = (1.0000)|11>
  [9] MEASURE R[1:2] -> SECOND = 1
        R = (1.0000)|11>
Measurement counts over 1000 shots:
  FIRST = 0: 511 (0.5110)
  FIRST = 1: 489 (0.4890)
  SECOND = 0: 511 (0.5110)
  SECOND = 1: 489 (0.4890)
```

### 7. Deutsch's algorithm (`examples/deutsch.ql`)

Deutsch's algorithm decides whether $f: \{0,1\} \to \{0,1\}$ is constant or balanced using one call to the reversible oracle $U_f |x, y\rangle = |x, y \oplus f(x)\rangle$. With the balanced oracle $f(x) = x$ (`CNOT`), measuring qubit 0 always returns `1`.

Program:
```text
# Deutsch's algorithm with the balanced oracle f(x) = x (U_f = CNOT)
# Start in |01>, apply H (x) H, the oracle, then H on the top qubit.
# Measuring q0 gives 1 for a balanced f and 0 for a constant f.
INITIALIZE R [01]
HH TENSOR H H
APPLY HH R
APPLY CNOT R         # oracle U_f |x,y> = |x, y XOR f(x)>
SELECT TOP R 0 1
APPLY H TOP
MEASURE TOP IS_BALANCED   # always 1
```

Execution output excerpt (`examples/outputs/deutsch.txt`):
```text
  [6] APPLY HH -> R[0:2]
        R = (0.5000)|00> + (-0.5000)|01> + (0.5000)|10> + (-0.5000)|11>
  [7] APPLY CNOT -> R[0:2]
        R = (0.5000)|00> + (-0.5000)|01> + (-0.5000)|10> + (0.5000)|11>
  [9] APPLY H -> R[0:1]
        R = (0.7071)|10> + (-0.7071)|11>
  [10] MEASURE R[0:1] -> IS_BALANCED = 1
        R = (0.7071)|10> + (-0.7071)|11>
Measurement counts over 1000 shots:
  IS_BALANCED = 1: 1000 (1.0000)
```

### 8. Invalid qubit index rejection (`examples/invalid_qubit_index.ql`)

Selecting a 2-qubit slice starting at index 1 of a 2-qubit register fails during assembly before the emulator runs.

Program:
```text
# Error example: selecting qubits past the end of the register
INITIALIZE R 2
SELECT Q R 1 2
```

Execution output (`examples/outputs/invalid_qubit_index.txt`, exit code `1`):
```text
Error: Line 3: SELECT range [1:3] exceeds size 2 of 'R'
```

## Automated test coverage and requirements mapping

The `pytest` suite contains 194 tests across `tests/test_assembler.py`, `tests/test_assembler_edge_cases.py`, and `tests/test_emulator.py`:

- `tests/test_assembler.py` checks nested `SELECT` offset resolution (`R1 -> S1 -> S2 -> Q0`), composite gate declarations, snapshot preservation across `U` and `RES` redefinitions, warning line numbers, and `AssemblerError` diagnostics for unknown mnemonics, dimension mismatches in `APPLY` and `CONCAT`, out-of-bounds `SELECT` ranges, reserved names, and undefined unitaries.
- `tests/test_assembler_edge_cases.py` covers the tokenizer (comments, blank lines, tabs, CRLF, case rules, parentheses), every `INITIALIZE`/`SELECT`/`APPLY`/`MEASURE` operand error, nested `SELECT` offsets, composite gate widths and labels, `I<n>` sizes, valid and invalid `R_(<theta>)` angles, reserved and invalid identifiers, cross-kind name clashes, redefinition warnings, subregister invalidation on re-initialization, `format_summary` and `to_dict` output, `assemble_file`, and the validation-only CLI (summary, errors, missing file, warnings, `--json`, stdin).
- `tests/test_emulator.py` verifies unitarity ($U^\dagger U = I$) for every built-in gate, algebraic identities ($H^2 = I$, $T^2 = S$, $S^2 = Z$, $R_\pi = Z$, $R_{\pi/2} = S$, $R_{\pi/4} = T$, $XY = iZ$), equivalence of `CONCAT`/`TENSOR`/`INVERSE` against explicit NumPy linear algebra, equivalence of tensor-reshape `apply()` against `expand_operator()` ($I \otimes U \otimes I$) on random normalized 4-qubit states, `CNOT` and `TOFFOLI` truth tables, 5-qubit GHZ construction, `INVERSE` round-trips, `CNOT` on subregisters, partial-measurement collapse and repeatable re-measurement, RNG seed reproducibility, multi-register independence, register re-initialization, and CLI output modes.

| Project requirement (`.markdowns/.description.md`) | Implementation in `qlang` |
| :--- | :--- |
| Chapter 7 assembly instruction set | `INITIALIZE`, `SELECT`, `APPLY`, `MEASURE`, `CONCAT`, `TENSOR`, `INVERSE` (`src/assembler.py`, `src/gates.py`). |
| Initialize quantum registers | `INITIALIZE <R> <SIZE>` and `INITIALIZE <R> [<BITS>]` (`InitOp`, `QuantumRegister.from_bits`). |
| Single-qubit and multi-qubit gates | `H`, `X`, `Y`, `Z`, `S`, `T`, `R_(theta)`, `I<2^k>`, `CNOT`, `SWAP`, `TOFFOLI`, plus `TENSOR` and `CONCAT` (`src/matrices.py`). |
| Controlled operations | `CNOT` (2-qubit controlled-NOT) and `TOFFOLI` (3-qubit controlled-controlled-NOT). |
| Select qubits from a register | `SELECT <S> <TARGET> <OFFSET> <NUMQUBITS>` with arbitrary nesting resolved to root offsets. |
| Measure qubits and store results | `MEASURE <TARGET> <RES>` storing observed classical bitstrings in `RunResult.classical`. |
| Parse, validate, and catch invalid instructions/operands/indices | `_tokenize_line`, `_AssemblerState`, and `AssemblerError` with 1-based line diagnostics. |
| State-vector representation and configurable qubit count | `QuantumRegister.state` holds $2^N$ complex amplitudes for any $N \ge 1$. |
| Gate matrices and subregister targeting | `build_matrix` and `QuantumRegister.apply` (verified against `expand_operator`). |
| Probabilities from amplitudes and simulated measurement | `QuantumRegister.probabilities` ($|c_x|^2$) and `QuantumRegister.measure` (weighted sampling, collapse, renormalization). |
| Display final quantum state and measurement results | `RunResult.format_report`, `--run`, `--trace`, and `--shots` in `src/__main__.py`. |
| No Qiskit, Cirq, or external quantum frameworks | Standard library for Phase 1; NumPy only for arrays and linear algebra in Phase 2 (`requirements.txt`). |

## Design boundaries

- `SELECT` addresses contiguous qubit ranges. Applying a two-qubit gate across non-adjacent qubits (such as qubits 0 and 2 of a 3-qubit register) requires `SWAP` operations on adjacent pairs to bring the target qubits together first.
- Classical host control flow (`if`/`while` conditioned on measurement results) lives in Python callers using `Emulator.run` and `RunResult.classical`, matching the Chapter 7 split between the classical master and the QRAM instruction stream.
- `--shots` aggregates counts independently for each classical variable name; correlations across two separate `MEASURE` instructions in the same run are inspected via single-run `RunResult.classical` values or full-register measurements.
