"""Starter smoke tests for the Phase 1 quantum assembler."""

import pytest

from src import ApplyOp, AssemblerError, InitOp, MeasureOp, SelectOp, assemble


def test_valid_chapter7_program() -> None:
    source = """
    # Initialize registers and select nested subregisters
    INITIALIZE R 2
    INITIALIZE R1 [01110001]
    SELECT S1 R1 2 4
    SELECT S2 S1 0 2
    SELECT Q0 S2 0 1

    # Build composite gates and apply them
    U1 TENSOR H H
    U2 CONCAT R_(pi/4) R_(pi/2)
    CH CONTROL H
    U2_INV INVERSE U2

    APPLY U1 R         # 2 qubits on R
    APPLY CH S2        # 2 qubits on S2 -> R1[2:4]
    APPLY U2_INV Q0    # 1 qubit on Q0 -> R1[2:3]
    MEASURE R RES
    """
    program = assemble(source)

    assert program.warnings == []
    assert program.registers["R"].size == 2
    assert program.registers["R"].initial_bits == "00"
    assert program.registers["R1"].initial_bits == "01110001"
    assert program.subregisters["S2"].root_name == "R1"
    assert program.subregisters["S2"].root_offset == 2
    assert program.subregisters["S2"].size == 2
    assert program.classical_vars == {"RES": 2}

    apply_ops = [op for op in program.instructions if isinstance(op, ApplyOp)]
    assert [(op.unitary_name, op.root_name, op.offset, op.num_qubits) for op in apply_ops] == [
        ("U1", "R", 0, 2),
        ("CH", "R1", 2, 2),
        ("U2_INV", "R1", 2, 1),
    ]
    assert isinstance(program.instructions[0], InitOp)
    assert isinstance(program.instructions[2], SelectOp)
    assert isinstance(program.instructions[-1], MeasureOp)


@pytest.mark.parametrize(
    ("source", "expected_line", "expected_fragment"),
    [
        ("INITIALIZER R 2", 1, "Unknown or malformed instruction"),
        ("INITIALIZE R 2\nAPPLY H R", 2, "Dimension mismatch"),
        ("INITIALIZE R 3\nSELECT S R 2 2", 2, "exceeds size 3"),
        ("U CONCAT H CNOT", 1, "Dimension mismatch in CONCAT"),
        ("INITIALIZE H 2", 1, "reserved gate or keyword"),
        ("INITIALIZE R 2\nAPPLY MISSING R", 2, "Undefined gate or unitary"),
    ],
)
def test_invalid_instructions_and_bounds(
    source: str, expected_line: int, expected_fragment: str
) -> None:
    with pytest.raises(AssemblerError) as exc_info:
        assemble(source)

    assert exc_info.value.line_no == expected_line
    assert expected_fragment in exc_info.value.message


def test_redefinition_warns_and_preserves_prior_snapshot() -> None:
    source = """
    INITIALIZE R 2
    U TENSOR H H
    APPLY U R
    U TENSOR I2 I2
    APPLY U R
    SELECT S1 R 0 1
    MEASURE S1 RES
    MEASURE R RES
    """
    program = assemble(source)

    assert len(program.warnings) == 2
    assert program.warnings[0].line_no == 5
    assert "line 3" in program.warnings[0].message
    assert program.warnings[1].line_no == 9
    assert "line 8" in program.warnings[1].message

    apply_ops = [op for op in program.instructions if isinstance(op, ApplyOp)]
    assert apply_ops[0].expr.label == "TENSOR(H, H)"
    assert apply_ops[1].expr.label == "TENSOR(I2, I2)"
    assert program.classical_vars["RES"] == 2
