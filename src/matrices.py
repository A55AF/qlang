from functools import lru_cache

import numpy as np

s = 1 / np.sqrt(2)

GATES = {
    "H": np.array([[s, s], [s, -s]], dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    "S": np.array([[1, 0], [0, 1j]], dtype=complex),
    "T": np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex),
    "CNOT": np.array([[1, 0, 0, 0],
                      [0, 1, 0, 0],
                      [0, 0, 0, 1],
                      [0, 0, 1, 0]], dtype=complex),
    "SWAP": np.array([[1, 0, 0, 0],
                      [0, 0, 1, 0],
                      [0, 1, 0, 0],
                      [0, 0, 0, 1]], dtype=complex),
}

toffoli = np.eye(8, dtype=complex)
toffoli[[6, 7]] = toffoli[[7, 6]]
GATES["TOFFOLI"] = toffoli


def phase_shift(theta):
    return np.array([[1, 0], [0, np.exp(1j * theta)]], dtype=complex)


def controlled(u):
    n = len(u)
    m = np.eye(2 * n, dtype=complex)
    m[n:, n:] = u
    return m


@lru_cache(maxsize=None)
def build_matrix(expr):
    m = np.array(make_matrix(expr), dtype=complex)
    m.setflags(write=False)
    return m


def make_matrix(expr):
    kind = expr.kind

    if kind == "PRIMITIVE":
        if expr.label in GATES:
            return GATES[expr.label]
        if expr.label.startswith("R_("):
            return phase_shift(expr.param)
        return np.eye(2 ** expr.num_qubits, dtype=complex)

    if kind == "CONCAT":
        a, b = expr.children
        return build_matrix(a) @ build_matrix(b)
    if kind == "TENSOR":
        a, b = expr.children
        return np.kron(build_matrix(a), build_matrix(b))
    if kind == "INVERSE":
        return build_matrix(expr.children[0]).conj().T
    if kind == "CONTROL":
        return controlled(build_matrix(expr.children[0]))

    raise ValueError("unknown unitary kind: " + kind)


def expand_operator(u, offset, total_qubits):
    m = int(np.log2(len(u)))
    left = np.eye(2 ** offset)
    right = np.eye(2 ** (total_qubits - offset - m))
    return np.kron(np.kron(left, u), right)


def is_unitary(u):
    return np.allclose(u.conj().T @ u, np.eye(len(u)))
