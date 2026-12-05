import io
import json
import math

import pytest

from src import ApplyOp, AssemblerError, DefineUnitaryOp, InitOp, MeasureOp, SelectOp, assemble, assemble_file
from src.__main__ import main


def error_of(source):
    with pytest.raises(AssemblerError) as info:
        assemble(source)
    return info.value


def unitary(token):
    return assemble(f"U INVERSE {token}").unitaries["U"].children[0]


def test_empty_program():
    program = assemble("")
    assert program.instructions == []
    assert program.warnings == []


def test_comments_and_blank_lines_are_skipped():
    program = assemble("# header\n\n   \nINITIALIZE R 1   # inline\n# end")
    assert len(program.instructions) == 1
    assert program.instructions[0].line_no == 4


def test_line_numbers_count_skipped_lines():
    err = error_of("\n# comment\n\nINITIALIZE R 1\nFOO R")
    assert err.line_no == 5


def test_tabs_and_windows_line_endings():
    program = assemble("INITIALIZE\tR\t2\r\nAPPLY\tCNOT\tR\r\n")
    assert len(program.instructions) == 2


def test_keywords_and_gates_are_case_insensitive():
    program = assemble("initialize R 2\nSelect Q R 0 1\napply h Q\nApply cnot R\nmeasure R RES")
    kinds = [type(op) for op in program.instructions]
    assert kinds == [InitOp, SelectOp, ApplyOp, ApplyOp, MeasureOp]


def test_user_names_are_case_sensitive():
    program = assemble("INITIALIZE R 1\nINITIALIZE r 2")
    assert program.registers["R"].size == 1
    assert program.registers["r"].size == 2
    assert program.warnings == []

    err = error_of("U TENSOR H H\nINITIALIZE R 2\nAPPLY u R")
    assert "Undefined gate or unitary 'u'" in err.message


def test_angle_with_spaces_is_one_token():
    program = assemble("INITIALIZE R 1\nAPPLY R_(pi / 4) R")
    op = program.instructions[1]
    assert op.expr.label == "R_(pi/4)"
    assert math.isclose(op.expr.param, math.pi / 4)


@pytest.mark.parametrize(
    ("source", "fragment"),
    [
        ("INITIALIZE R 1\nAPPLY R_(pi R", "Unclosed '('"),
        ("INITIALIZE R 1\nAPPLY R_(pi)) R", "Unexpected ')'"),
        ("INITIALIZE R 1 )", "Unexpected ')'"),
    ],
)
def test_unbalanced_parentheses(source, fragment):
    assert fragment in error_of(source).message


def test_initialize_with_size():
    reg = assemble("INITIALIZE R 5").registers["R"]
    assert (reg.size, reg.initial_bits, reg.defined_line) == (5, "00000", 1)


def test_initialize_with_bitstring():
    reg = assemble("INITIALIZE R [0110]").registers["R"]
    assert (reg.size, reg.initial_bits) == (4, "0110")


@pytest.mark.parametrize(
    ("source", "fragment"),
    [
        ("INITIALIZE R 0", "must be >= 1"),
        ("INITIALIZE R -3", "must be >= 1"),
        ("INITIALIZE R two", "expected an integer"),
        ("INITIALIZE R 1.5", "expected an integer"),
        ("INITIALIZE R []", "Invalid bitstring"),
        ("INITIALIZE R [012]", "Invalid bitstring"),
        ("INITIALIZE R [01", "Invalid bitstring"),
        ("INITIALIZE R 01]", "Invalid bitstring"),
        ("INITIALIZE R", "Expected 2 operand(s)"),
        ("INITIALIZE R 2 3", "Expected 2 operand(s)"),
        ("INITIALIZE", "Expected 2 operand(s)"),
    ],
)
def test_initialize_errors(source, fragment):
    assert fragment in error_of(source).message


def test_select_resolves_nested_offsets():
    program = assemble("INITIALIZE R 8\nSELECT A R 2 5\nSELECT B A 1 3\nSELECT C B 2 1")
    c = program.subregisters["C"]
    assert (c.parent_name, c.root_name, c.root_offset, c.size) == ("B", "R", 5, 1)


def test_select_whole_register_and_last_qubit():
    program = assemble("INITIALIZE R 3\nSELECT ALL R 0 3\nSELECT LAST R 2 1")
    assert program.subregisters["ALL"].size == 3
    assert program.subregisters["LAST"].root_offset == 2


@pytest.mark.parametrize(
    ("source", "fragment"),
    [
        ("INITIALIZE R 3\nSELECT Q R 3 1", "exceeds size 3"),
        ("INITIALIZE R 3\nSELECT Q R 0 4", "exceeds size 3"),
        ("INITIALIZE R 4\nSELECT A R 1 2\nSELECT B A 1 2", "exceeds size 2 of 'A'"),
        ("INITIALIZE R 3\nSELECT Q R -1 1", "must be >= 0"),
        ("INITIALIZE R 3\nSELECT Q R 0 0", "must be >= 1"),
        ("INITIALIZE R 3\nSELECT Q R x 1", "expected an integer"),
        ("SELECT Q R 0 1", "Undefined register or subregister 'R'"),
        ("INITIALIZE R 3\nSELECT Q R 0", "Expected 4 operand(s)"),
    ],
)
def test_select_errors(source, fragment):
    assert fragment in error_of(source).message


def test_apply_to_subregister_records_root_slice():
    program = assemble("INITIALIZE R 5\nSELECT P R 1 3\nSELECT Q P 1 2\nAPPLY SWAP Q")
    op = program.instructions[-1]
    assert (op.target_name, op.root_name, op.offset, op.num_qubits) == ("Q", "R", 2, 2)


@pytest.mark.parametrize(
    ("source", "fragment"),
    [
        ("INITIALIZE R 2\nAPPLY TOFFOLI R", "operates on 3 qubit(s), but 'R' has 2"),
        ("INITIALIZE R 3\nU TENSOR H H\nAPPLY U R", "operates on 2 qubit(s), but 'R' has 3"),
        ("APPLY H R", "Undefined register or subregister 'R'"),
        ("INITIALIZE R 1\nAPPLY NOPE R", "Undefined gate or unitary 'NOPE'"),
        ("INITIALIZE R 1\nAPPLY H", "Expected 2 operand(s)"),
        ("INITIALIZE R 1\nAPPLY H R R", "Expected 2 operand(s)"),
    ],
)
def test_apply_errors(source, fragment):
    assert fragment in error_of(source).message


def test_measure_records_classical_width():
    program = assemble("INITIALIZE R 4\nSELECT Q R 1 2\nMEASURE Q LOW\nMEASURE R ALL")
    assert program.classical_vars == {"LOW": 2, "ALL": 4}
    first = program.instructions[2]
    assert (first.root_name, first.offset, first.num_qubits, first.dest) == ("R", 1, 2, "LOW")


@pytest.mark.parametrize(
    ("source", "fragment"),
    [
        ("MEASURE R RES", "Undefined register or subregister 'R'"),
        ("INITIALIZE R 1\nMEASURE R", "Expected 2 operand(s)"),
        ("INITIALIZE R 1\nMEASURE R H", "reserved gate or keyword"),
        ("INITIALIZE R 1\nMEASURE R 9RES", "Invalid classical identifier"),
        ("INITIALIZE R 1\nMEASURE R R", "already used as a register"),
    ],
)
def test_measure_errors(source, fragment):
    assert fragment in error_of(source).message


def test_composite_widths_and_labels():
    program = assemble(
        "A TENSOR H CNOT\nB CONCAT A A\nC INVERSE B\nD TENSOR C TOFFOLI"
    )
    u = program.unitaries
    assert [u[k].num_qubits for k in "ABCD"] == [3, 3, 3, 6]
    assert u["A"].label == "TENSOR(H, CNOT)"
    assert u["C"].label == "INVERSE(CONCAT(TENSOR(H, CNOT), TENSOR(H, CNOT)))"
    assert u["D"].children[0] is u["C"]


def test_unitary_can_be_redefined_from_itself():
    program = assemble("U CONCAT H X\nU CONCAT U Z")
    assert program.unitaries["U"].label == "CONCAT(CONCAT(H, X), Z)"
    assert len(program.warnings) == 1
    assert program.warnings[0].line_no == 2


def test_apply_keeps_the_unitary_it_saw():
    program = assemble("INITIALIZE R 1\nU CONCAT H X\nAPPLY U R\nU INVERSE T\nAPPLY U R")
    applies = [op for op in program.instructions if isinstance(op, ApplyOp)]
    assert [op.expr.label for op in applies] == ["CONCAT(H, X)", "INVERSE(T)"]
    defines = [op for op in program.instructions if isinstance(op, DefineUnitaryOp)]
    assert len(defines) == 2


@pytest.mark.parametrize(
    ("source", "fragment"),
    [
        ("U CONCAT H CNOT", "Dimension mismatch in CONCAT"),
        ("U CONCAT TOFFOLI I4", "Dimension mismatch in CONCAT"),
        ("U TENSOR H", "Expected 3 operand(s)"),
        ("U CONCAT H H H", "Expected 3 operand(s)"),
        ("U INVERSE", "Expected 2 operand(s)"),
        ("U INVERSE H X", "Expected 2 operand(s)"),
        ("U TENSOR H MISSING", "Undefined gate or unitary 'MISSING'"),
        ("CONCAT H H", "requires a destination unitary name"),
        ("TENSOR H H", "requires a destination unitary name"),
        ("U CONTROL H", "Unknown or malformed instruction"),
        ("U FOO H", "Unknown or malformed instruction 'U'"),
        ("JUMP 3", "Unknown or malformed instruction 'JUMP'"),
    ],
)
def test_unitary_definition_errors(source, fragment):
    assert fragment in error_of(source).message


@pytest.mark.parametrize(
    ("token", "label", "qubits"),
    [
        ("H", "H", 1),
        ("x", "X", 1),
        ("I", "I2", 1),
        ("I2", "I2", 1),
        ("I4", "I4", 2),
        ("I8", "I8", 3),
        ("I1024", "I1024", 10),
        ("cnot", "CNOT", 2),
        ("Swap", "SWAP", 2),
        ("toffoli", "TOFFOLI", 3),
    ],
)
def test_builtin_gate_widths(token, label, qubits):
    expr = unitary(token)
    assert (expr.kind, expr.label, expr.num_qubits) == ("PRIMITIVE", label, qubits)


@pytest.mark.parametrize("token", ["I0", "I1", "I3", "I6", "I12"])
def test_identity_size_must_be_power_of_two(token):
    assert f"Invalid identity gate '{token}'" in error_of(f"U INVERSE {token}").message


@pytest.mark.parametrize(
    ("angle", "value"),
    [
        ("0", 0.0),
        ("1.5", 1.5),
        ("-0.5", -0.5),
        ("1e-3", 0.001),
        ("pi", math.pi),
        ("PI", math.pi),
        ("+pi", math.pi),
        ("-pi", -math.pi),
        ("pi/4", math.pi / 4),
        ("-pi/2", -math.pi / 2),
        ("2*pi/3", 2 * math.pi / 3),
        ("-2*pi", -2 * math.pi),
        ("0.5*pi", math.pi / 2),
        ("3/4", 0.75),
    ],
)
def test_phase_angles(angle, value):
    expr = unitary(f"R_({angle})")
    assert expr.num_qubits == 1
    assert math.isclose(expr.param, value)


@pytest.mark.parametrize(
    ("angle", "fragment"),
    [
        ("", "Empty angle"),
        ("pi/0", "Invalid divisor"),
        ("pi/2/2", "Malformed angle"),
        ("/2", "Malformed angle"),
        ("pi/", "Malformed angle"),
        ("2pi", "Invalid angle"),
        ("abc", "Invalid angle"),
        ("inf", "Invalid angle"),
        ("nan", "Invalid angle"),
        ("pi/inf", "Invalid divisor"),
    ],
)
def test_bad_phase_angles(angle, fragment):
    assert fragment in error_of(f"U INVERSE R_({angle})").message


def test_r_without_parentheses_is_not_a_gate():
    assert "Undefined gate or unitary 'R_x'" in error_of("U INVERSE R_x").message


@pytest.mark.parametrize(
    "name",
    ["H", "h", "CNOT", "Toffoli", "I", "I4", "I16", "R_", "R_x", "INITIALIZE", "select", "TENSOR", "Concat", "INVERSE"],
)
def test_reserved_names_are_rejected(name):
    assert "reserved gate or keyword" in error_of(f"INITIALIZE {name} 1").message


@pytest.mark.parametrize("name", ["R", "R1", "S1", "I3", "Hadamard", "_tmp", "q_0", "CONTROL"])
def test_ordinary_names_are_allowed(name):
    assert name in assemble(f"INITIALIZE {name} 1").registers


@pytest.mark.parametrize("name", ["1R", "R-1", "R.1", "$R"])
def test_invalid_identifiers(name):
    assert "Invalid register identifier" in error_of(f"INITIALIZE {name} 1").message


@pytest.mark.parametrize(
    ("source", "fragment"),
    [
        ("INITIALIZE R 2\nR TENSOR H H", "'R' is already used as a register (line 1)"),
        ("U TENSOR H H\nINITIALIZE U 2", "'U' is already used as a unitary (line 1)"),
        ("INITIALIZE R 2\nSELECT R R 0 1", "'R' is already used as a register (line 1)"),
        ("INITIALIZE R 1\nMEASURE R RES\nINITIALIZE RES 1", "'RES' is already used as a classical (line 2)"),
    ],
)
def test_names_cannot_change_kind(source, fragment):
    assert fragment in error_of(source).message


def test_same_kind_redefinitions_warn():
    program = assemble(
        "INITIALIZE R 1\nINITIALIZE R 2\nU INVERSE H\nU INVERSE X\nSELECT Q R 0 1\nSELECT Q R 1 1\nMEASURE Q RES\nMEASURE Q RES"
    )
    assert [w.line_no for w in program.warnings] == [2, 4, 6, 8]
    assert str(program.warnings[0]) == "Line 2: warning: Redefining register 'R' (previously defined on line 1)"
    assert program.subregisters["Q"].root_offset == 1


def test_reinitializing_register_invalidates_its_subregisters():
    err = error_of("INITIALIZE R 3\nSELECT Q R 1 2\nINITIALIZE R 1\nAPPLY H Q")
    assert err.line_no == 4
    assert "was invalidated when its register was re-initialized on line 3" in err.message


def test_subregister_can_be_selected_again_after_reinit():
    program = assemble("INITIALIZE R 3\nSELECT Q R 1 2\nINITIALIZE R 1\nSELECT Q R 0 1\nAPPLY H Q")
    assert program.subregisters["Q"].size == 1
    assert [w.line_no for w in program.warnings] == [3]


def test_reinit_keeps_other_registers_subregisters():
    program = assemble("INITIALIZE A 2\nINITIALIZE B 2\nSELECT QA A 0 1\nSELECT QB B 0 1\nINITIALIZE A 1")
    assert "QA" not in program.subregisters
    assert "QB" in program.subregisters


def test_init_ops_keep_their_own_snapshot():
    program = assemble("INITIALIZE R 3\nINITIALIZE R [1]")
    inits = [op for op in program.instructions if isinstance(op, InitOp)]
    assert [(op.register.size, op.register.initial_bits) for op in inits] == [(3, "000"), (1, "1")]


def test_error_carries_line_text():
    err = error_of("INITIALIZE R 1\n  APPLY X Y  # bad")
    assert err.line_text == "  APPLY X Y  # bad"
    assert str(err).startswith("Line 2: ")


def test_format_summary():
    program = assemble("INITIALIZE R 2\nU TENSOR H H\nAPPLY U R\nSELECT Q R 1 1\nMEASURE Q RES")
    assert program.format_summary().splitlines() == [
        "Assembled 5 instruction(s), 1 register(s), 1 subregister(s), 1 unitary variable(s), 0 warning(s).",
        "  [1] INITIALIZE R size=2 state=|00>",
        "  [2] U = TENSOR(H, H) [2q]",
        "  [3] APPLY U (2q) -> R (R[0:2])",
        "  [4] SELECT Q -> R[1:2] (1q)",
        "  [5] MEASURE Q (R[1:2]) -> RES",
    ]


def test_to_dict_is_json_ready():
    program = assemble("INITIALIZE R 1\nU INVERSE R_(pi/2)\nAPPLY U R\nMEASURE R RES\nMEASURE R RES")
    data = json.loads(json.dumps(program.to_dict()))
    assert [op["op"] for op in data["instructions"]] == ["INITIALIZE", "DEFINE_UNITARY", "APPLY", "MEASURE", "MEASURE"]
    assert data["unitaries"]["U"]["children"][0]["param"] == pytest.approx(math.pi / 2)
    assert data["classical_vars"] == {"RES": 1}
    assert data["warnings"][0]["line_no"] == 5


def test_assemble_file(tmp_path):
    path = tmp_path / "prog.ql"
    path.write_text("INITIALIZE R 2\nAPPLY CNOT R\n", encoding="utf-8")
    assert len(assemble_file(path).instructions) == 2
    assert len(assemble_file(str(path)).instructions) == 2


def write(tmp_path, text):
    path = tmp_path / "prog.ql"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_cli_prints_summary(tmp_path, capsys):
    assert main([write(tmp_path, "INITIALIZE R 1\nAPPLY H R\n")]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Assembled 2 instruction(s)")
    assert "[2] APPLY H (1q) -> R (R[0:1])" in out


def test_cli_reports_assembly_error(tmp_path, capsys):
    assert main([write(tmp_path, "INITIALIZE R 2\nAPPLY H R\n")]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == "Error: Line 2: Dimension mismatch in APPLY: 'H' operates on 1 qubit(s), but 'R' has 2"


def test_cli_reports_missing_file(tmp_path, capsys):
    assert main([str(tmp_path / "nope.ql")]) == 1
    assert "Error reading" in capsys.readouterr().err


def test_cli_warnings_go_to_stderr(tmp_path, capsys):
    assert main([write(tmp_path, "U INVERSE H\nU INVERSE X\n")]) == 0
    captured = capsys.readouterr()
    assert "Line 2: warning: Redefining unitary 'U'" in captured.err
    assert "warning" not in captured.out.splitlines()[1]


def test_cli_json(tmp_path, capsys):
    assert main([write(tmp_path, "INITIALIZE R 2\nMEASURE R RES\n"), "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["registers"]["R"]["size"] == 2
    assert data["classical_vars"] == {"RES": 2}


def test_cli_reads_stdin(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("INITIALIZE R 1\nAPPLY X R\n"))
    assert main(["-"]) == 0
    assert "Assembled 2 instruction(s)" in capsys.readouterr().out
