"""Unitary matrices for built-in gates and composite unitary expressions.

Qubit ordering convention (used everywhere in the emulator):
    Qubit 0 is the *leftmost* (most significant) bit of a basis state, so the
    basis state |q0 q1 ... q(n-1)> has index int("q0q1...q(n-1)", 2). This
    matches the bitstring syntax of INITIALIZE (e.g. [01] means q0=0, q1=1)
    and the book's convention that U1 TENSOR U2 = U1 (x) U2 acts with U1 on
    the first qubits and U2 on the following ones.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from src.program import UnitaryExpr

_SQRT1_2 = 1.0 / np.sqrt(2.0)

# Fixed single- and multi-qubit gates, written out explicitly.
_FIXED: dict[str, np.ndarray] = {
    "H": np.array([[1, 1], [1, -1]], dtype=complex) * _SQRT1_2,
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    "S": np.array([[1, 0], [0, 1j]], dtype=complex),
    "T": np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex),
    # Control = qubit 0, target = qubit 1: |00>->|00>, |01>->|01>, |10>->|11>, |11>->|10>
    "CNOT": np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex
    ),
    "SWAP": np.array(
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex
    ),
}

# Toffoli: controls = qubits 0 and 1, target = qubit 2 (swap |110> and |111>).
_TOFFOLI = np.eye(8, dtype=complex)
_TOFFOLI[[6, 7]] = _TOFFOLI[[7, 6]]
_FIXED["TOFFOLI"] = _TOFFOLI

for _matrix in _FIXED.values():
    _matrix.setflags(write=False)


def phase_shift(theta: float) -> np.ndarray:
    """Phase shift gate R_theta = [[1, 0], [0, e^(i*theta)]]."""
    return np.array([[1, 0], [0, np.exp(1j * theta)]], dtype=complex)


def controlled(u: np.ndarray) -> np.ndarray:
    """Controlled-U with qubit 0 as control: |0><0| (x) I + |1><1| (x) U."""
    dim = u.shape[0]
    out = np.zeros((2 * dim, 2 * dim), dtype=complex)
    out[:dim, :dim] = np.eye(dim)
    out[dim:, dim:] = u
    return out


def _primitive_matrix(expr: UnitaryExpr) -> np.ndarray:
    label = expr.label
    if label in _FIXED:
        return _FIXED[label]
    if label.startswith("I"):
        return np.eye(2**expr.num_qubits, dtype=complex)
    if label.startswith("R_(") and expr.param is not None:
        return phase_shift(expr.param)
    raise ValueError(f"No matrix defined for primitive gate '{label}'")


@lru_cache(maxsize=None)
def build_matrix(expr: UnitaryExpr) -> np.ndarray:
    """Recursively build the 2^n x 2^n unitary matrix for a UnitaryExpr tree.

    - CONCAT U1 U2  -> U1 @ U2   (matrix product; U2 acts on the state first)
    - TENSOR U1 U2  -> U1 (x) U2 (Kronecker product)
    - INVERSE U1    -> U1^dagger (conjugate transpose)
    - CONTROL U1    -> controlled-U1, qubit 0 is the control
    """
    if expr.kind == "PRIMITIVE":
        matrix = _primitive_matrix(expr)
    elif expr.kind == "CONCAT":
        matrix = build_matrix(expr.children[0]) @ build_matrix(expr.children[1])
    elif expr.kind == "TENSOR":
        matrix = np.kron(build_matrix(expr.children[0]), build_matrix(expr.children[1]))
    elif expr.kind == "INVERSE":
        matrix = build_matrix(expr.children[0]).conj().T
    elif expr.kind == "CONTROL":
        matrix = controlled(build_matrix(expr.children[0]))
    else:
        raise ValueError(f"Unknown unitary expression kind '{expr.kind}'")

    expected = 2**expr.num_qubits
    if matrix.shape != (expected, expected):
        raise ValueError(
            f"Matrix for '{expr.label}' has shape {matrix.shape}, expected {(expected, expected)}"
        )
    matrix = np.array(matrix, dtype=complex)
    matrix.setflags(write=False)
    return matrix


def expand_operator(u: np.ndarray, offset: int, total_qubits: int) -> np.ndarray:
    """Return the full-register operator I_(2^offset) (x) U (x) I_(2^rest).

    This is the textbook way to apply U to a contiguous slice of a register.
    The emulator uses an equivalent reshape-based method that avoids building
    this 2^n x 2^n matrix; this helper exists for teaching and for tests.
    """
    m = int(np.log2(u.shape[0]))
    rest = total_qubits - offset - m
    if offset < 0 or rest < 0:
        raise ValueError("Operator slice does not fit inside the register")
    return np.kron(np.kron(np.eye(2**offset), u), np.eye(2**rest))


def is_unitary(u: np.ndarray, atol: float = 1e-10) -> bool:
    """Check U^dagger U = I."""
    return np.allclose(u.conj().T @ u, np.eye(u.shape[0]), atol=atol)
