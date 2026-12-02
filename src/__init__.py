"""Public API for the Quantum Computer Assembler (Phase 1) and Emulator (Phase 2)."""

from src.assembler import assemble, assemble_file
from src.emulator import Emulator, EmulatorError, QuantumRegister, RunResult, run_program
from src.matrices import build_matrix, expand_operator
from src.program import (
    ApplyOp,
    AssemblerError,
    AssemblerWarning,
    DefineUnitaryOp,
    InitOp,
    Instruction,
    MeasureOp,
    Program,
    RegisterInfo,
    SelectOp,
    SubregisterInfo,
    UnitaryExpr,
)

__all__ = [
    "ApplyOp",
    "AssemblerError",
    "AssemblerWarning",
    "DefineUnitaryOp",
    "Emulator",
    "EmulatorError",
    "InitOp",
    "Instruction",
    "MeasureOp",
    "Program",
    "QuantumRegister",
    "RegisterInfo",
    "RunResult",
    "SelectOp",
    "SubregisterInfo",
    "UnitaryExpr",
    "assemble",
    "assemble_file",
    "build_matrix",
    "expand_operator",
    "run_program",
]
