"""Primitive gate definitions, angle parsing, and reserved-name checks."""

from __future__ import annotations

import math
import re

from src.program import UnitaryExpr

COMMAND_OPS = frozenset({"INITIALIZE", "SELECT", "APPLY", "MEASURE"})
UNARY_UNITARY_OPS = frozenset({"INVERSE", "CONTROL"})
BINARY_UNITARY_OPS = frozenset({"CONCAT", "TENSOR"})
KEYWORDS = COMMAND_OPS | UNARY_UNITARY_OPS | BINARY_UNITARY_OPS

# Canonical gate name and qubit width for fixed built-in gates.
FIXED_GATES: dict[str, tuple[str, int]] = {
    "H": ("H", 1),
    "X": ("X", 1),
    "Y": ("Y", 1),
    "Z": ("Z", 1),
    "S": ("S", 1),
    "T": ("T", 1),
    "I": ("I2", 1),
    "CNOT": ("CNOT", 2),
    "SWAP": ("SWAP", 2),
    "TOFFOLI": ("TOFFOLI", 3),
}

_IDENTITY_RE = re.compile(r"^I([0-9]+)$", re.IGNORECASE)
_PHASE_RE = re.compile(r"^R_\((.*)\)$", re.IGNORECASE)


def _parse_pi_numerator(expr: str) -> float:
    """Parse a float or [+-][coeff*]pi expression without eval()."""
    lower = expr.lower()
    if lower.endswith("pi"):
        prefix = lower[:-2]
        if prefix in ("", "+"):
            coeff = 1.0
        elif prefix == "-":
            coeff = -1.0
        elif prefix.endswith("*"):
            coeff = float(prefix[:-1])
        else:
            raise ValueError(f"Invalid pi expression '{expr}'")
        value = coeff * math.pi
    else:
        value = float(expr)

    if not math.isfinite(value):
        raise ValueError(f"Non-finite angle '{expr}'")
    return value


def parse_angle(expr: str) -> tuple[float, str]:
    """Parse an angle literal such as 'pi/4', '-pi/2', '2*pi/3', or '1.5'."""
    compact = re.sub(r"\s+", "", expr)
    if not compact:
        raise ValueError("Empty angle expression in R_(...)")

    parts = compact.split("/")
    if len(parts) > 2 or any(not part for part in parts):
        raise ValueError(f"Malformed angle expression '{expr}'")

    try:
        numerator = _parse_pi_numerator(parts[0])
        if len(parts) == 1:
            return numerator, compact
        denom = float(parts[1])
    except ValueError as exc:
        raise ValueError(f"Invalid angle expression '{expr}'") from exc

    if not math.isfinite(denom) or denom == 0.0:
        raise ValueError(f"Invalid divisor in angle expression '{expr}'")
    return numerator / denom, compact


def parse_primitive_gate(token: str) -> UnitaryExpr | None:
    """Return a primitive UnitaryExpr if token is a built-in gate, else None.

    Raises ValueError for malformed built-in forms like 'I3' or 'R_(bad)'.
    """
    upper = token.upper()
    if upper in FIXED_GATES:
        label, num_qubits = FIXED_GATES[upper]
        return UnitaryExpr(kind="PRIMITIVE", label=label, num_qubits=num_qubits)

    id_match = _IDENTITY_RE.match(token)
    if id_match:
        dim = int(id_match.group(1))
        if dim < 2 or (dim & (dim - 1)) != 0:
            raise ValueError(
                f"Invalid identity gate '{token}': dimension must be a power of 2 >= 2"
            )
        return UnitaryExpr(
            kind="PRIMITIVE",
            label=f"I{dim}",
            num_qubits=dim.bit_length() - 1,
        )

    phase_match = _PHASE_RE.match(token)
    if phase_match:
        theta, normalized = parse_angle(phase_match.group(1))
        return UnitaryExpr(
            kind="PRIMITIVE",
            label=f"R_({normalized})",
            num_qubits=1,
            param=theta,
        )

    if upper.startswith("R_("):
        raise ValueError(f"Malformed phase gate '{token}'")

    return None


def is_reserved_name(name: str) -> bool:
    """Block keywords and built-in gate names while allowing names like 'R' or 'R1'."""
    upper = name.upper()
    if upper in KEYWORDS or upper in FIXED_GATES:
        return True
    if upper.startswith("R_"):
        return True
    id_match = _IDENTITY_RE.match(name)
    if id_match:
        dim = int(id_match.group(1))
        return dim >= 2 and (dim & (dim - 1)) == 0
    return False
