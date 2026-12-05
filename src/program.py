"""Intermediate representation and diagnostics for quantum assembly programs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, ClassVar


class AssemblerError(ValueError):
    def __init__(self, line_no: int, message: str, line_text: str = "") -> None:
        self.line_no = line_no
        self.message = message
        self.line_text = line_text
        super().__init__(f"Line {line_no}: {message}")


@dataclass(frozen=True)
class AssemblerWarning:
    line_no: int
    message: str

    def __str__(self) -> str:
        return f"Line {self.line_no}: warning: {self.message}"


@dataclass(frozen=True)
class RegisterInfo:
    name: str
    size: int
    initial_bits: str
    defined_line: int


@dataclass(frozen=True)
class SubregisterInfo:
    name: str
    parent_name: str
    root_name: str
    root_offset: int
    size: int
    defined_line: int


@dataclass(frozen=True)
class UnitaryExpr:
    kind: str
    label: str
    num_qubits: int
    param: float | None = None
    children: tuple[UnitaryExpr, ...] = ()


@dataclass(frozen=True)
class InitOp:
    OP_NAME: ClassVar[str] = "INITIALIZE"
    line_no: int
    register: RegisterInfo


@dataclass(frozen=True)
class SelectOp:
    OP_NAME: ClassVar[str] = "SELECT"
    line_no: int
    subregister: SubregisterInfo


@dataclass(frozen=True)
class DefineUnitaryOp:
    OP_NAME: ClassVar[str] = "DEFINE_UNITARY"
    line_no: int
    name: str
    expr: UnitaryExpr


@dataclass(frozen=True)
class ApplyOp:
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
    instructions: list[Instruction] = field(default_factory=list)
    warnings: list[AssemblerWarning] = field(default_factory=list)
    registers: dict[str, RegisterInfo] = field(default_factory=dict)
    subregisters: dict[str, SubregisterInfo] = field(default_factory=dict)
    unitaries: dict[str, UnitaryExpr] = field(default_factory=dict)
    classical_vars: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "instructions": [{"op": op.OP_NAME, **asdict(op)} for op in self.instructions],
            "warnings": [asdict(w) for w in self.warnings],
            "registers": {k: asdict(v) for k, v in self.registers.items()},
            "subregisters": {k: asdict(v) for k, v in self.subregisters.items()},
            "unitaries": {k: asdict(v) for k, v in self.unitaries.items()},
            "classical_vars": dict(self.classical_vars),
        }

    def format_summary(self) -> str:
        header = (
            f"Assembled {len(self.instructions)} instruction(s), "
            f"{len(self.registers)} register(s), "
            f"{len(self.subregisters)} subregister(s), "
            f"{len(self.unitaries)} unitary variable(s), "
            f"{len(self.warnings)} warning(s)."
        )
        body = (f"  [{op.line_no}] {_format_op(op)}" for op in self.instructions)
        return "\n".join([header, *body])


def _format_op(op: Instruction) -> str:
    if isinstance(op, InitOp):
        reg = op.register
        return f"INITIALIZE {reg.name} size={reg.size} state=|{reg.initial_bits}>"
    if isinstance(op, SelectOp):
        sub = op.subregister
        end = sub.root_offset + sub.size
        return f"SELECT {sub.name} -> {sub.root_name}[{sub.root_offset}:{end}] ({sub.size}q)"
    if isinstance(op, DefineUnitaryOp):
        return f"{op.name} = {op.expr.label} [{op.expr.num_qubits}q]"
    if isinstance(op, ApplyOp):
        end = op.offset + op.num_qubits
        return f"APPLY {op.unitary_name} ({op.expr.num_qubits}q) -> {op.target_name} ({op.root_name}[{op.offset}:{end}])"
    end = op.offset + op.num_qubits
    return f"MEASURE {op.target_name} ({op.root_name}[{op.offset}:{end}]) -> {op.dest}"
