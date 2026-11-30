"""Program intermediate representation, errors, and warnings for Phase 1."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar


class AssemblerError(ValueError):
    """Raised when quantum assembly source fails syntax or semantic checks."""

    def __init__(self, line_no: int, message: str, line_text: str = "") -> None:
        self.line_no = line_no
        self.message = message
        self.line_text = line_text
        super().__init__(f"Line {line_no}: {message}")


@dataclass(frozen=True)
class AssemblerWarning:
    """Non-fatal warning recorded during assembly."""

    line_no: int
    message: str

    def __str__(self) -> str:
        return f"Line {self.line_no}: warning: {self.message}"


@dataclass(frozen=True)
class RegisterInfo:
    """Quantum register definition snapshot."""

    name: str
    size: int
    initial_bits: str
    defined_line: int


@dataclass(frozen=True)
class SubregisterInfo:
    """Contiguous qubit slice resolved to its root quantum register."""

    name: str
    parent_name: str
    root_name: str
    root_offset: int
    size: int
    defined_line: int


@dataclass(frozen=True)
class UnitaryExpr:
    """Immutable expression tree representing a primitive or composite unitary."""

    kind: str
    label: str
    num_qubits: int
    param: float | None = None
    children: tuple[UnitaryExpr, ...] = ()


@dataclass(frozen=True)
class InitOp:
    """Allocate or re-initialize a quantum register."""

    OP_NAME: ClassVar[str] = "INITIALIZE"
    line_no: int
    register: RegisterInfo


@dataclass(frozen=True)
class SelectOp:
    """Bind a subregister alias to a contiguous slice of qubits."""

    OP_NAME: ClassVar[str] = "SELECT"
    line_no: int
    subregister: SubregisterInfo


@dataclass(frozen=True)
class DefineUnitaryOp:
    """Bind a unitary macro variable from primitive or composite gates."""

    OP_NAME: ClassVar[str] = "DEFINE_UNITARY"
    line_no: int
    name: str
    expr: UnitaryExpr


@dataclass(frozen=True)
class ApplyOp:
    """Apply a resolved unitary snapshot to a register or subregister slice."""

    OP_NAME: ClassVar[str] = "APPLY"
    line_no: int
    unitary_name: str
    expr: UnitaryExpr
    target_name: str
    root_name: str
    offset: int
    num_qubits: int


@dataclass(frozen=True)
class MeasureOp:
    """Measure a register or subregister and store bits in a classical name."""

    OP_NAME: ClassVar[str] = "MEASURE"
    line_no: int
    target_name: str
    root_name: str
    offset: int
    num_qubits: int
    dest: str


Instruction = InitOp | SelectOp | DefineUnitaryOp | ApplyOp | MeasureOp


@dataclass
class Program:
    """Validated assembly program ready for CLI inspection or Phase 2 execution."""

    instructions: list[Instruction] = field(default_factory=list)
    warnings: list[AssemblerWarning] = field(default_factory=list)
    registers: dict[str, RegisterInfo] = field(default_factory=dict)
    subregisters: dict[str, SubregisterInfo] = field(default_factory=dict)
    unitaries: dict[str, UnitaryExpr] = field(default_factory=dict)
    classical_vars: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the assembled program and diagnostics to JSON-safe dicts."""
        return {
            "instructions": [{"op": op.OP_NAME, **asdict(op)} for op in self.instructions],
            "warnings": [asdict(w) for w in self.warnings],
            "registers": {k: asdict(v) for k, v in self.registers.items()},
            "subregisters": {k: asdict(v) for k, v in self.subregisters.items()},
            "unitaries": {k: asdict(v) for k, v in self.unitaries.items()},
            "classical_vars": dict(self.classical_vars),
        }

    def format_summary(self) -> str:
        """Format a compact human-readable overview of the assembled program."""
        lines = [
            (
                f"Assembled {len(self.instructions)} instruction(s), "
                f"{len(self.registers)} register(s), "
                f"{len(self.subregisters)} subregister(s), "
                f"{len(self.unitaries)} unitary variable(s), "
                f"{len(self.warnings)} warning(s)."
            )
        ]
        for op in self.instructions:
            lines.append(f"  [{op.line_no}] {_format_op(op)}")
        return "\n".join(lines)


def _format_op(op: Instruction) -> str:
    if isinstance(op, InitOp):
        reg = op.register
        return f"INITIALIZE {reg.name} size={reg.size} state=|{reg.initial_bits}>"
    if isinstance(op, SelectOp):
        sub = op.subregister
        return (
            f"SELECT {sub.name} -> {sub.root_name}"
            f"[{sub.root_offset}:{sub.root_offset + sub.size}] ({sub.size}q)"
        )
    if isinstance(op, DefineUnitaryOp):
        return f"{op.name} = {op.expr.label} [{op.expr.num_qubits}q]"
    if isinstance(op, ApplyOp):
        return (
            f"APPLY {op.unitary_name} ({op.expr.num_qubits}q) -> "
            f"{op.target_name} ({op.root_name}[{op.offset}:{op.offset + op.num_qubits}])"
        )
    return (
        f"MEASURE {op.target_name} "
        f"({op.root_name}[{op.offset}:{op.offset + op.num_qubits}]) -> {op.dest}"
    )
