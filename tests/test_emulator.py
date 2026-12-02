"""Correctness tests for the Phase 2 state-vector emulator."""

from collections import Counter

import numpy as np
import pytest

from src import assemble, build_matrix, expand_operator, run_program
from src.__main__ import main
from src.emulator import Emulator, QuantumRegister
from src.matrices import is_unitary
from src.program import UnitaryExpr

S2 = 1 / np.sqrt(2)


def run(source: str, seed: int = 0):
    return run_program(assemble(source), seed=seed)


def state_of(source: str, reg: str = "R") -> np.ndarray:
    return run(source).registers[reg].state


# ---------------------------------------------------------------- gate matrices


@pytest.mark.parametrize(
    "gate", ["H", "X", "Y", "Z", "S", "T", "I", "I4", "I8", "CNOT", "SWAP", "TOFFOLI", "R_(pi/3)"]
)
def test_every_builtin_gate_is_unitary(gate: str) -> None:
    program = assemble(f"U INVERSE {gate}")
    u = build_matrix(program.unitaries["U"].children[0])
    assert is_unitary(u)


def test_gate_identities() -> None:
    def m(token: str) -> np.ndarray:
        return build_matrix(assemble(f"U INVERSE {token}").unitaries["U"].children[0])

    assert np.allclose(m("H") @ m("H"), np.eye(2))
    assert np.allclose(m("S"), m("T") @ m("T"))
    assert np.allclose(m("Z"), m("S") @ m("S"))
    assert np.allclose(m("R_(pi)"), m("Z"))
    assert np.allclose(m("R_(pi/2)"), m("S"))
    assert np.allclose(m("R_(pi/4)"), m("T"))
    assert np.allclose(m("X") @ m("Y"), 1j * m("Z"))


def test_composite_operations_match_linear_algebra() -> None:
    program = assemble(
        """
        A CONCAT X H
        B TENSOR H X
        C INVERSE S
        D CONTROL X
        """
    )
    H = np.array([[1, 1], [1, -1]]) * S2
    X = np.array([[0, 1], [1, 0]])
    S = np.diag([1, 1j])
    assert np.allclose(build_matrix(program.unitaries["A"]), X @ H)
    assert np.allclose(build_matrix(program.unitaries["B"]), np.kron(H, X))
    assert np.allclose(build_matrix(program.unitaries["C"]), np.diag([1, -1j]))
    # CONTROL X is exactly CNOT.
    cnot = build_matrix(UnitaryExpr(kind="PRIMITIVE", label="CNOT", num_qubits=2))
    assert np.allclose(build_matrix(program.unitaries["D"]), cnot)


def test_reshape_apply_matches_identity_padding() -> None:
    """Applying U to a slice equals multiplying by I (x) U (x) I."""
    rng = np.random.default_rng(1)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi /= np.linalg.norm(psi)
    u = build_matrix(assemble("U CONTROL H").unitaries["U"])  # 2-qubit gate
    for offset in range(3):
        reg = QuantumRegister(name="R", size=4, state=psi.copy())
        reg.apply(u, offset)
        assert np.allclose(reg.state, expand_operator(u, offset, 4) @ psi)


# ---------------------------------------------------------------- circuits


def test_initialize_bitstring_sets_basis_state() -> None:
    state = state_of("INITIALIZE R [101]")
    expected = np.zeros(8)
    expected[0b101] = 1
    assert np.allclose(state, expected)


def test_x_flips_qubit_and_qubit_zero_is_leftmost() -> None:
    state = state_of("INITIALIZE R 2\nSELECT Q0 R 0 1\nAPPLY X Q0")
    assert np.allclose(state, [0, 0, 1, 0])  # |10>


@pytest.mark.parametrize(
    ("bits", "expected"), [("00", "00"), ("01", "01"), ("10", "11"), ("11", "10")]
)
def test_cnot_truth_table(bits: str, expected: str) -> None:
    state = state_of(f"INITIALIZE R [{bits}]\nAPPLY CNOT R")
    assert np.isclose(abs(state[int(expected, 2)]), 1)


def test_toffoli_flips_only_when_both_controls_set() -> None:
    for bits in ["000", "001", "010", "011", "100", "101", "110", "111"]:
        state = state_of(f"INITIALIZE R [{bits}]\nAPPLY TOFFOLI R")
        out = bits if bits[:2] != "11" else bits[:2] + str(1 - int(bits[2]))
        assert np.isclose(abs(state[int(out, 2)]), 1), bits


def test_swap() -> None:
    state = state_of("INITIALIZE R [10]\nAPPLY SWAP R")
    assert np.isclose(abs(state[0b01]), 1)


def test_bell_state() -> None:
    state = state_of(
        """
        INITIALIZE R 2
        U TENSOR H I
        APPLY U R
        APPLY CNOT R
        """
    )
    assert np.allclose(state, [S2, 0, 0, S2])


def test_ghz_on_configurable_register_size() -> None:
    n = 5
    lines = [f"INITIALIZE R {n}", "SELECT Q0 R 0 1", "APPLY H Q0"]
    for i in range(n - 1):
        lines.append(f"SELECT P{i} R {i} 2")
        lines.append(f"APPLY CNOT P{i}")
    state = state_of("\n".join(lines))
    expected = np.zeros(2**n)
    expected[0] = expected[-1] = S2
    assert np.allclose(state, expected)


def test_equal_superposition_probabilities() -> None:
    result = run("INITIALIZE R 3\nU1 TENSOR H H\nU TENSOR U1 H\nAPPLY U R")
    assert np.allclose(result.registers["R"].probabilities(), np.full(8, 1 / 8))


def test_inverse_undoes_a_circuit() -> None:
    state = state_of(
        """
        INITIALIZE R [01]
        A TENSOR H R_(pi/3)
        B CONCAT CNOT A
        BINV INVERSE B
        APPLY B R
        APPLY BINV R
        """
    )
    assert np.allclose(state, [0, 1, 0, 0])


def test_controlled_gate_on_subregister() -> None:
    # R = |110>; apply CONTROL X on qubits 1..2 -> control q1=1 flips q2 -> |111>
    state = state_of("INITIALIZE R [110]\nSELECT SUB R 1 2\nCX CONTROL X\nAPPLY CX SUB")
    assert np.isclose(abs(state[0b111]), 1)


def test_phase_kickback_interference() -> None:
    # H Z H = X, so |0> -> |1> deterministically.
    state = state_of("INITIALIZE R 1\nU CONCAT H Z\nV CONCAT U H\nAPPLY V R")
    assert np.isclose(abs(state[1]), 1)


# ---------------------------------------------------------------- measurement


def test_measurement_of_basis_state_is_deterministic() -> None:
    result = run("INITIALIZE R [1011]\nMEASURE R RES")
    assert result.classical == {"RES": "1011"}


def test_bell_measurements_are_correlated_and_balanced() -> None:
    program = assemble("INITIALIZE R 2\nU TENSOR H I\nAPPLY U R\nAPPLY CNOT R\nMEASURE R RES")
    counts = Emulator(seed=42).run_shots(program, 2000)["RES"]
    assert set(counts) == {"00", "11"}
    assert abs(counts["00"] / 2000 - 0.5) < 0.05


def test_partial_measurement_collapses_rest_of_register() -> None:
    program = assemble(
        """
        INITIALIZE R 2
        U TENSOR H I
        APPLY U R
        APPLY CNOT R
        SELECT Q0 R 0 1
        MEASURE Q0 FIRST
        """
    )
    for seed in range(10):
        result = run_program(program, seed=seed)
        bit = result.classical["FIRST"]
        expected = np.zeros(4)
        expected[int(bit * 2, 2)] = 1  # |00> or |11>
        assert np.allclose(np.abs(result.registers["R"].state), expected)


def test_measurement_then_remeasure_gives_same_result() -> None:
    program = assemble("INITIALIZE R 3\nU1 TENSOR H H\nU TENSOR U1 H\nAPPLY U R\nMEASURE R A\nMEASURE R B")
    for seed in range(10):
        result = run_program(program, seed=seed)
        assert result.classical["A"] == result.classical["B"]


def test_partial_measurement_probabilities() -> None:
    reg = QuantumRegister.from_bits("R", "000")
    reg.apply(build_matrix(assemble("U INVERSE H").unitaries["U"].children[0]), 1)
    # Only qubit 1 is in superposition.
    assert np.allclose(reg.probabilities(0, 1), [1, 0])
    assert np.allclose(reg.probabilities(1, 1), [0.5, 0.5])
    assert np.allclose(reg.probabilities(2, 1), [1, 0])


def test_seed_makes_runs_reproducible() -> None:
    program = assemble("INITIALIZE R 4\nU1 TENSOR H H\nU TENSOR U1 U1\nAPPLY U R\nMEASURE R RES")
    a = [run_program(program, seed=7).classical["RES"] for _ in range(3)]
    assert len(set(a)) == 1


def test_multiple_registers_are_independent() -> None:
    result = run("INITIALIZE A 1\nINITIALIZE B [1]\nAPPLY X A\nMEASURE A RA\nMEASURE B RB")
    assert result.classical == {"RA": "1", "RB": "1"}


def test_reinitialize_resets_state() -> None:
    state = state_of("INITIALIZE R 1\nAPPLY H R\nINITIALIZE R [1]")
    assert np.allclose(state, [0, 1])


# ---------------------------------------------------------------- CLI


def test_cli_run_prints_state_and_results(tmp_path, capsys) -> None:
    path = tmp_path / "bell.ql"
    path.write_text("INITIALIZE R 2\nU TENSOR H I\nAPPLY U R\nAPPLY CNOT R\nMEASURE R RES\n")
    assert main([str(path), "--run", "--seed", "1", "--shots", "100", "--trace"]) == 0
    out = capsys.readouterr().out
    assert "Execution trace:" in out
    assert "(0.7071)|00> + (0.7071)|11>" in out
    assert "Measurement results:" in out
    assert "Measurement counts over 100 shots:" in out


def test_cli_without_run_still_validates(tmp_path, capsys) -> None:
    path = tmp_path / "p.ql"
    path.write_text("INITIALIZE R 1\nAPPLY H R\n")
    assert main([str(path)]) == 0
    assert "Assembled 2 instruction(s)" in capsys.readouterr().out
