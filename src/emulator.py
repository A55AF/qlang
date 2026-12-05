from collections import Counter

import numpy as np

from src.matrices import build_matrix
from src.program import ApplyOp, InitOp, MeasureOp


class EmulatorError(Exception):
    pass


def fmt_complex(z, p):
    re = z.real if abs(z.real) >= 10 ** -p else 0.0
    im = z.imag if abs(z.imag) >= 10 ** -p else 0.0
    if im == 0:
        return f"{re:.{p}f}"
    if re == 0:
        return f"{im:.{p}f}i"
    sign = "+" if im >= 0 else "-"
    return f"{re:.{p}f}{sign}{abs(im):.{p}f}i"


class QuantumRegister:
    def __init__(self, name, size, state):
        self.name = name
        self.size = size
        self.state = state

    @classmethod
    def from_bits(cls, name, bits):
        state = np.zeros(2 ** len(bits), dtype=complex)
        state[int(bits, 2)] = 1
        return cls(name, len(bits), state)

    def split(self, offset, num_qubits):
        rest = self.size - offset - num_qubits
        return self.state.reshape(2 ** offset, 2 ** num_qubits, 2 ** rest)

    def apply(self, u, offset):
        num_qubits = int(np.log2(len(u)))
        if offset + num_qubits > self.size:
            raise EmulatorError(f"gate does not fit in register {self.name}")
        psi = self.split(offset, num_qubits)
        self.state = np.einsum("ij,ajb->aib", u, psi).reshape(-1)

    def probabilities(self, offset=0, num_qubits=None):
        if num_qubits is None:
            num_qubits = self.size - offset
        return (np.abs(self.split(offset, num_qubits)) ** 2).sum(axis=(0, 2))

    def measure(self, rng, offset=0, num_qubits=None):
        if num_qubits is None:
            num_qubits = self.size - offset
        probs = self.probabilities(offset, num_qubits)
        total = probs.sum()
        if abs(total - 1) > 1e-6:
            raise EmulatorError(f"register {self.name} is not normalized")
        result = rng.choice(len(probs), p=probs / total)

        psi = self.split(offset, num_qubits)
        collapsed = np.zeros(psi.shape, dtype=complex)
        collapsed[:, result, :] = psi[:, result, :] / np.sqrt(probs[result])
        self.state = collapsed.reshape(-1)

        return format(result, f"0{num_qubits}b")

    def format_state(self, p=4):
        terms = []
        for i, amp in enumerate(self.state):
            if abs(amp) >= 10 ** (-p - 1):
                terms.append(f"({fmt_complex(amp, p)})|{i:0{self.size}b}>")
        return " + ".join(terms) or "0"


class TraceStep:
    def __init__(self, line_no, description, states):
        self.line_no = line_no
        self.description = description
        self.states = states


class RunResult:
    def __init__(self, registers, classical, trace):
        self.registers = registers
        self.classical = classical
        self.trace = trace

    def format_report(self, p=4):
        out = ["Final quantum state:"]
        for reg in self.registers.values():
            out.append(f"  {reg.name} ({reg.size}q) = {reg.format_state(p)}")

        out.append("Probabilities:")
        for reg in self.registers.values():
            for i, prob in enumerate(reg.probabilities()):
                if prob > 10 ** (-p - 1):
                    out.append(f"  {reg.name} |{i:0{reg.size}b}>: {prob:.{p}f}")

        out.append("Measurement results:")
        if not self.classical:
            out.append("  (none)")
        for name, bits in self.classical.items():
            out.append(f"  {name} = {bits}")

        return "\n".join(out)


class Emulator:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def run(self, program, trace=False):
        regs = {}
        bits = {}
        steps = []

        for op in program.instructions:
            desc = self.step(op, regs, bits)
            if trace:
                snapshot = {name: r.state.copy() for name, r in regs.items()}
                steps.append(TraceStep(op.line_no, desc, snapshot))

        return RunResult(regs, bits, steps)

    def run_shots(self, program, shots):
        counts = {}
        for _ in range(shots):
            for name, value in self.run(program).classical.items():
                counts.setdefault(name, Counter())[value] += 1
        return counts

    def step(self, op, regs, bits):
        if isinstance(op, InitOp):
            r = op.register
            regs[r.name] = QuantumRegister.from_bits(r.name, r.initial_bits)
            return f"INITIALIZE {r.name} |{r.initial_bits}>"

        if isinstance(op, ApplyOp):
            reg = regs[op.root_name]
            reg.apply(build_matrix(op.expr), op.offset)
            norm = np.vdot(reg.state, reg.state).real
            if abs(norm - 1) > 1e-9:
                raise EmulatorError(f"line {op.line_no}: state is no longer normalized")
            end = op.offset + op.num_qubits
            return f"APPLY {op.unitary_name} -> {op.root_name}[{op.offset}:{end}]"

        if isinstance(op, MeasureOp):
            reg = regs[op.root_name]
            bits[op.dest] = reg.measure(self.rng, op.offset, op.num_qubits)
            end = op.offset + op.num_qubits
            return f"MEASURE {op.root_name}[{op.offset}:{end}] -> {op.dest} = {bits[op.dest]}"

        return f"{op.OP_NAME} (no state change)"


def run_program(program, seed=None, trace=False):
    return Emulator(seed).run(program, trace)
