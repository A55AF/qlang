"""Built-in gate definitions, angle parsing, and reserved-name checks."""

import math
import re

from src.program import UnitaryExpr

COMMAND_OPS = frozenset({"INITIALIZE", "SELECT", "APPLY", "MEASURE"})
UNARY_UNITARY_OPS = frozenset({"INVERSE", "CONTROL"})
BINARY_UNITARY_OPS = frozenset({"CONCAT", "TENSOR"})
KEYWORDS = COMMAND_OPS | UNARY_UNITARY_OPS | BINARY_UNITARY_OPS

# Gate name -> (canonical label, qubit count)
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


def _is_identity_dim(dim: int) -> bool:
    return dim >= 2 and dim.bit_count() == 1


def _parse_pi_term(expr: str) -> float:
    lower = expr.lower()
    if not lower.endswith("pi"):
        value = float(expr)
    else:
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

    if not math.isfinite(value):
        raise ValueError(f"Non-finite angle '{expr}'")
    return value


def parse_angle(expr: str) -> tuple[float, str]:
    """Parse an angle literal like 'pi/4', '-pi/2', '2*pi/3', or '1.5'."""
    compact = "".join(expr.split())
    if not compact:
        raise ValueError("Empty angle expression in R_(...)")

    parts = compact.split("/")
    if len(parts) > 2 or not all(parts):
        raise ValueError(f"Malformed angle expression '{expr}'")

    try:
        numerator = _parse_pi_term(parts[0])
        if len(parts) == 1:
            return numerator, compact
        denom = float(parts[1])
    except ValueError as exc:
        raise ValueError(f"Invalid angle expression '{expr}'") from exc

    if not math.isfinite(denom) or denom == 0.0:
        raise ValueError(f"Invalid divisor in angle expression '{expr}'")
    return numerator / denom, compact


def parse_primitive_gate(token: str) -> UnitaryExpr | None:
    upper = token.upper()
    if upper in FIXED_GATES:
        label, num_qubits = FIXED_GATES[upper]
        return UnitaryExpr(kind="PRIMITIVE", label=label, num_qubits=num_qubits)

    if match := _IDENTITY_RE.match(token):
        dim = int(match.group(1))
        if not _is_identity_dim(dim):
            raise ValueError(
                f"Invalid identity gate '{token}': dimension must be a power of 2 >= 2"
            )
        return UnitaryExpr(kind="PRIMITIVE", label=f"I{dim}", num_qubits=dim.bit_length() - 1)

    if match := _PHASE_RE.match(token):
        theta, normalized = parse_angle(match.group(1))
        return UnitaryExpr(kind="PRIMITIVE", label=f"R_({normalized})", num_qubits=1, param=theta)

    if upper.startswith("R_("):
        raise ValueError(f"Malformed phase gate '{token}'")

    return None


def is_reserved_name(name: str) -> bool:
    # Blocks R_(...) while keeping register names like R or R1 legal.
    upper = name.upper()
    if upper in KEYWORDS or upper in FIXED_GATES or upper.startswith("R_"):
        return True
    if match := _IDENTITY_RE.match(name):
        return _is_identity_dim(int(match.group(1)))
    return False
