"""Phase 2: state-vector quantum computer emulator for assembled programs.

Each quantum register is stored as its own complex state vector of length 2^n
(n = register size, any n >= 1). Qubit 0 is the most significant bit of a
basis-state index (see src/matrices.py for the full convention).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from src.matrices import build_matrix
from src.program import (
    ApplyOp,
    DefineUnitaryOp,
    InitOp,
    Instruction,
    MeasureOp,
    Program,
    SelectOp,
)

_NORM_TOLERANCE = 1e-9


class EmulatorError(RuntimeError):
    """Raised when a program cannot be executed (e.g. register not initialized)."""


@dataclass
class QuantumRegister:
    """A named register holding a normalized state vector of 2^size amplitudes."""

    name: str
    size: int
    state: np.ndarray

    @classmethod
    def from_bits(cls, name: str, bits: str) -> QuantumRegister:
        state = np.zeros(2 ** len(bits), dtype=complex)
        state[int(bits, 2)] = 1.0
        return cls(name=name, size=len(bits), state=state)

    def apply(self, u: np.ndarray, offset: int) -> None:
        """Apply unitary U to qubits [offset, offset + m) of this register.

        Mathematically this is |psi'> = (I_(2^offset) (x) U (x) I_(2^rest)) |psi>.
        We get the same result without building that big matrix: view the state
        as a 3-D array (left, target, right) and multiply U into the middle axis.
        """
        m = int(np.log2(u.shape[0]))
        rest = self.size - offset - m
        if offset < 0 or rest < 0:
            raise EmulatorError(
                f"Gate on qubits [{offset}:{offset + m}] does not fit in register '{self.name}' of size {self.size}"
            )
        psi = self.state.reshape(2**offset, 2**m, 2**rest)
        self.state = np.einsum("ij,ajb->aib", u, psi).reshape(-1)

    def probabilities(self, offset: int = 0, num_qubits: int | None = None) -> np.ndarray:
        """Probability of each outcome when measuring qubits [offset, offset+num_qubits).

        P(x) = sum of |c_k|^2 over every basis state k whose selected bits equal x.
        """
        if num_qubits is None:
            num_qubits = self.size - offset
        rest = self.size - offset - num_qubits
        amps = self.state.reshape(2**offset, 2**num_qubits, 2**rest)
        return (np.abs(amps) ** 2).sum(axis=(0, 2))

    def measure(self, rng: np.random.Generator, offset: int = 0, num_qubits: int | None = None) -> str:
        """Measure a slice, collapse the state, and return the observed bitstring."""
        if num_qubits is None:
            num_qubits = self.size - offset
        probs = self.probabilities(offset, num_qubits)
        total = probs.sum()
        if abs(total - 1.0) > 1e-6:
            raise EmulatorError(f"Register '{self.name}' is not normalized (norm^2 = {total})")
        outcome = int(rng.choice(len(probs), p=probs / total))

        # Collapse: keep only amplitudes consistent with the outcome, then renormalize.
        rest = self.size - offset - num_qubits
        amps = self.state.reshape(2**offset, 2**num_qubits, 2**rest).copy()
        mask = np.zeros(2**num_qubits, dtype=bool)
        mask[outcome] = True
        amps[:, ~mask, :] = 0.0
        amps /= np.sqrt(probs[outcome])
        self.state = amps.reshape(-1)
        return format(outcome, f"0{num_qubits}b")

    def format_state(self, precision: int = 4) -> str:
        """Render the state as a sum of basis kets, skipping zero amplitudes."""
        terms = []
        for index, amp in enumerate(self.state):
            if abs(amp) < 10 ** (-precision - 1):
                continue
            ket = format(index, f"0{self.size}b")
            terms.append(f"({_format_complex(amp, precision)})|{ket}>")
        return " + ".join(terms) if terms else "0"


def _format_complex(z: complex, precision: int) -> str:
    re_part = 0.0 if abs(z.real) < 10**-precision else z.real
    im_part = 0.0 if abs(z.imag) < 10**-precision else z.imag
    if im_part == 0.0:
        return f"{re_part:.{precision}f}"
    if re_part == 0.0:
        return f"{im_part:.{precision}f}i"
    sign = "+" if im_part >= 0 else "-"
    return f"{re_part:.{precision}f}{sign}{abs(im_part):.{precision}f}i"


@dataclass
class TraceStep:
    """Snapshot of the machine after one instruction (used with trace=True)."""

    line_no: int
    description: str
    states: dict[str, np.ndarray]


@dataclass
class RunResult:
    """Final machine state after executing a program once."""

    registers: dict[str, QuantumRegister]
    classical: dict[str, str]
    trace: list[TraceStep] = field(default_factory=list)

    def format_report(self, precision: int = 4) -> str:
        lines = ["Final quantum state:"]
        for reg in self.registers.values():
            lines.append(f"  {reg.name} ({reg.size}q) = {reg.format_state(precision)}")
        lines.append("Probabilities:")
        for reg in self.registers.values():
            for index, p in enumerate(reg.probabilities()):
                if p > 10 ** (-precision - 1):
                    lines.append(f"  {reg.name} |{format(index, f'0{reg.size}b')}>: {p:.{precision}f}")
        lines.append("Measurement results:")
        if self.classical:
            for name, bits in self.classical.items():
                lines.append(f"  {name} = {bits}")
        else:
            lines.append("  (none)")
        return "\n".join(lines)


class Emulator:
    """Executes an assembled Program instruction by instruction."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def run(self, program: Program, trace: bool = False) -> RunResult:
        registers: dict[str, QuantumRegister] = {}
        classical: dict[str, str] = {}
        steps: list[TraceStep] = []

        for op in program.instructions:
            description = self._execute(op, registers, classical)
            if trace:
                steps.append(
                    TraceStep(
                        line_no=op.line_no,
                        description=description,
                        states={name: reg.state.copy() for name, reg in registers.items()},
                    )
                )
        return RunResult(registers=registers, classical=classical, trace=steps)

    def run_shots(self, program: Program, shots: int) -> dict[str, Counter]:
        """Run the program `shots` times and count each classical variable's outcomes."""
        if shots < 1:
            raise ValueError("shots must be >= 1")
        counts: dict[str, Counter] = {}
        for _ in range(shots):
            result = self.run(program)
            for name, bits in result.classical.items():
                counts.setdefault(name, Counter())[bits] += 1
        return counts

    def _execute(
        self,
        op: Instruction,
        registers: dict[str, QuantumRegister],
        classical: dict[str, str],
    ) -> str:
        if isinstance(op, InitOp):
            reg = op.register
            registers[reg.name] = QuantumRegister.from_bits(reg.name, reg.initial_bits)
            return f"INITIALIZE {reg.name} |{reg.initial_bits}>"

        if isinstance(op, (SelectOp, DefineUnitaryOp)):
            # Pure bookkeeping: already resolved by the assembler.
            return f"{op.OP_NAME} (no state change)"

        if isinstance(op, ApplyOp):
            reg = self._register(registers, op.root_name, op.line_no)
            reg.apply(build_matrix(op.expr), op.offset)
            self._check_norm(reg, op.line_no)
            return f"APPLY {op.unitary_name} -> {op.root_name}[{op.offset}:{op.offset + op.num_qubits}]"

        if isinstance(op, MeasureOp):
            reg = self._register(registers, op.root_name, op.line_no)
            bits = reg.measure(self.rng, op.offset, op.num_qubits)
            classical[op.dest] = bits
            return f"MEASURE {op.root_name}[{op.offset}:{op.offset + op.num_qubits}] -> {op.dest} = {bits}"

        raise EmulatorError(f"Line {op.line_no}: unsupported instruction {op!r}")

    @staticmethod
    def _register(registers: dict[str, QuantumRegister], name: str, line_no: int) -> QuantumRegister:
        if name not in registers:
            raise EmulatorError(f"Line {line_no}: register '{name}' used before INITIALIZE")
        return registers[name]

    @staticmethod
    def _check_norm(reg: QuantumRegister, line_no: int) -> None:
        norm = float(np.vdot(reg.state, reg.state).real)
        if abs(norm - 1.0) > _NORM_TOLERANCE:
            raise EmulatorError(f"Line {line_no}: state of '{reg.name}' lost normalization ({norm})")


def run_program(program: Program, seed: int | None = None, trace: bool = False) -> RunResult:
    """Convenience wrapper: execute a Program once."""
    return Emulator(seed).run(program, trace=trace)
