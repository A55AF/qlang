"""Unitary matrices for built-in gates and composite unitary expressions.

Qubit 0 is the most significant bit of a basis-state index: |q0 q1 ... q(n-1)>
sits at index int("q0q1...", 2), and U1 TENSOR U2 applies U1 to the leading qubits.
"""

from functools import lru_cache

import numpy as np

from src.program import UnitaryExpr

_SQRT1_2 = 1.0 / np.sqrt(2.0)

_FIXED: dict[str, np.ndarray] = {
    "H": np.array([[1, 1], [1, -1]], dtype=complex) * _SQRT1_2,
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    "S": np.array([[1, 0], [0, 1j]], dtype=complex),
    "T": np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex),
    # q0 controls q1
    "CNOT": np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex
    ),
    "SWAP": np.array(
        [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex
    ),
}

# q0 and q1 control q2 (swaps |110> and |111>)
_TOFFOLI = np.eye(8, dtype=complex)
_TOFFOLI[[6, 7]] = _TOFFOLI[[7, 6]]
_FIXED["TOFFOLI"] = _TOFFOLI

for _matrix in _FIXED.values():
    _matrix.setflags(write=False)


def phase_shift(theta: float) -> np.ndarray:
    return np.array([[1, 0], [0, np.exp(1j * theta)]], dtype=complex)


def controlled(u: np.ndarray) -> np.ndarray:
    """Controlled-U with qubit 0 as the control."""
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
    """Build the unitary matrix for expr (CONCAT U1 U2 = U1 @ U2, so U2 acts first)."""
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
    """Expand U on [offset, offset + m) into I_(2^offset) (x) U (x) I_(2^rest)."""
    m = int(u.shape[0]).bit_length() - 1
    rest = total_qubits - offset - m
    if offset < 0 or rest < 0:
        raise ValueError("Operator slice does not fit inside the register")
    return np.kron(np.kron(np.eye(2**offset), u), np.eye(2**rest))


def is_unitary(u: np.ndarray, atol: float = 1e-10) -> bool:
    return bool(np.allclose(u.conj().T @ u, np.eye(u.shape[0]), atol=atol))
