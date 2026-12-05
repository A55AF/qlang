"""State-vector emulator for assembled quantum programs."""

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
    pass


@dataclass
class QuantumRegister:
    name: str
    size: int
    state: np.ndarray

    @classmethod
    def from_bits(cls, name: str, bits: str) -> QuantumRegister:
        state = np.zeros(2 ** len(bits), dtype=complex)
        state[int(bits, 2)] = 1.0
        return cls(name=name, size=len(bits), state=state)

    def apply(self, u: np.ndarray, offset: int) -> None:
        m = int(u.shape[0]).bit_length() - 1
        rest = self.size - offset - m
        if offset < 0 or rest < 0:
            raise EmulatorError(
                f"Gate on qubits [{offset}:{offset + m}] does not fit in register '{self.name}' of size {self.size}"
            )
        # Reshape into (left, target, right) axes to apply U without building I (x) U (x) I.
        psi = self.state.reshape(2**offset, 2**m, 2**rest)
        self.state = np.einsum("ij,ajb->aib", u, psi).reshape(-1)

    def probabilities(self, offset: int = 0, num_qubits: int | None = None) -> np.ndarray:
        if num_qubits is None:
            num_qubits = self.size - offset
        rest = self.size - offset - num_qubits
        amps = self.state.reshape(2**offset, 2**num_qubits, 2**rest)
        return (np.abs(amps) ** 2).sum(axis=(0, 2))

    def measure(self, rng: np.random.Generator, offset: int = 0, num_qubits: int | None = None) -> str:
        if num_qubits is None:
            num_qubits = self.size - offset
        probs = self.probabilities(offset, num_qubits)
        total = probs.sum()
        if abs(total - 1.0) > 1e-6:
            raise EmulatorError(f"Register '{self.name}' is not normalized (norm^2 = {total})")
        outcome = int(rng.choice(len(probs), p=probs / total))

        shape = (2**offset, 2**num_qubits, 2 ** (self.size - offset - num_qubits))
        collapsed = np.zeros(shape, dtype=complex)
        collapsed[:, outcome, :] = self.state.reshape(shape)[:, outcome, :] / np.sqrt(probs[outcome])
        self.state = collapsed.reshape(-1)
        return f"{outcome:0{num_qubits}b}"

    def format_state(self, precision: int = 4) -> str:
        cutoff = 10 ** (-precision - 1)
        terms = [
            f"({_format_complex(amp, precision)})|{index:0{self.size}b}>"
            for index, amp in enumerate(self.state)
            if abs(amp) >= cutoff
        ]
        return " + ".join(terms) or "0"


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
    line_no: int
    description: str
    states: dict[str, np.ndarray]


@dataclass
class RunResult:
    registers: dict[str, QuantumRegister]
    classical: dict[str, str]
    trace: list[TraceStep] = field(default_factory=list)

    def format_report(self, precision: int = 4) -> str:
        cutoff = 10 ** (-precision - 1)
        lines = ["Final quantum state:"]
        for reg in self.registers.values():
            lines.append(f"  {reg.name} ({reg.size}q) = {reg.format_state(precision)}")
        lines.append("Probabilities:")
        for reg in self.registers.values():
            for index, p in enumerate(reg.probabilities()):
                if p > cutoff:
                    lines.append(f"  {reg.name} |{index:0{reg.size}b}>: {p:.{precision}f}")
        lines.append("Measurement results:")
        if self.classical:
            for name, bits in self.classical.items():
                lines.append(f"  {name} = {bits}")
        else:
            lines.append("  (none)")
        return "\n".join(lines)


class Emulator:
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

    def run_shots(self, program: Program, shots: int) -> dict[str, Counter[str]]:
        if shots < 1:
            raise ValueError("shots must be >= 1")
        counts: dict[str, Counter[str]] = {}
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
            info = op.register
            registers[info.name] = QuantumRegister.from_bits(info.name, info.initial_bits)
            return f"INITIALIZE {info.name} |{info.initial_bits}>"

        if isinstance(op, (SelectOp, DefineUnitaryOp)):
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
    return Emulator(seed).run(program, trace=trace)
