"""Line-oriented parser and semantic validator for Chapter 7 quantum assembly."""

from __future__ import annotations

import re
from pathlib import Path

from src.gates import (
    BINARY_UNITARY_OPS,
    COMMAND_OPS,
    UNARY_UNITARY_OPS,
    is_reserved_name,
    parse_primitive_gate,
)
from src.program import (
    ApplyOp,
    AssemblerError,
    AssemblerWarning,
    DefineUnitaryOp,
    InitOp,
    MeasureOp,
    Program,
    RegisterInfo,
    SelectOp,
    SubregisterInfo,
    UnitaryExpr,
)

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_BITSTRING_RE = re.compile(r"^\[([01]+)\]$")
_UNITARY_MACRO_OPS = UNARY_UNITARY_OPS | BINARY_UNITARY_OPS


def _tokenize_line(raw_line: str, line_no: int) -> list[str]:
    """Strip # comments and split tokens while preserving R_(...) parentheses."""
    code = raw_line.split("#", 1)[0]
    tokens: list[str] = []
    current: list[str] = []
    paren_depth = 0

    for ch in code:
        if ch == "(":
            paren_depth += 1
            current.append(ch)
        elif ch == ")":
            paren_depth -= 1
            if paren_depth < 0:
                raise AssemblerError(line_no, "Unexpected ')'", raw_line)
            current.append(ch)
        elif ch.isspace() and paren_depth == 0:
            if current:
                tokens.append("".join(current))
                current.clear()
        else:
            current.append(ch)

    if paren_depth != 0:
        raise AssemblerError(line_no, "Unclosed '(' in instruction", raw_line)
    if current:
        tokens.append("".join(current))
    return tokens


def _require_arity(
    tokens: list[str],
    expected: int,
    usage: str,
    line_no: int,
    raw_line: str,
) -> None:
    if len(tokens) != expected:
        raise AssemblerError(
            line_no,
            f"Expected {expected - 1} operand(s) for '{usage}', got {len(tokens) - 1}",
            raw_line,
        )


def _parse_int(
    token: str,
    label: str,
    minimum: int,
    line_no: int,
    raw_line: str,
) -> int:
    try:
        value = int(token)
    except ValueError as exc:
        raise AssemblerError(
            line_no, f"Invalid {label} '{token}': expected an integer", raw_line
        ) from exc

    if value < minimum:
        raise AssemblerError(
            line_no, f"Invalid {label} {value}: must be >= {minimum}", raw_line
        )
    return value


def _parse_init_spec(token: str, line_no: int, raw_line: str) -> tuple[int, str]:
    if token.startswith("[") or token.endswith("]"):
        match = _BITSTRING_RE.match(token)
        if not match:
            raise AssemblerError(
                line_no,
                f"Invalid bitstring '{token}': expected non-empty '[01...]' of 0s and 1s",
                raw_line,
            )
        bits = match.group(1)
        return len(bits), bits

    size = _parse_int(token, "register size", 1, line_no, raw_line)
    return size, "0" * size


class _AssemblerState:
    """Mutable symbol state tracked across a single assembly pass."""

    def __init__(self) -> None:
        self.program = Program()
        self.symbol_kinds: dict[str, tuple[str, int]] = {}
        self.invalidated_subregisters: dict[str, int] = {}

    def bind_symbol(self, name: str, kind: str, line_no: int, raw_line: str) -> None:
        if not _IDENTIFIER_RE.match(name):
            raise AssemblerError(
                line_no, f"Invalid {kind} identifier '{name}'", raw_line
            )
        if is_reserved_name(name):
            raise AssemblerError(
                line_no,
                f"Cannot use reserved gate or keyword '{name}' as {kind} name",
                raw_line,
            )

        existing = self.symbol_kinds.get(name)
        if existing is not None:
            prev_kind, prev_line = existing
            if prev_kind != kind:
                raise AssemblerError(
                    line_no,
                    f"Name '{name}' is already used as a {prev_kind} (line {prev_line})",
                    raw_line,
                )
            self.program.warnings.append(
                AssemblerWarning(
                    line_no,
                    f"Redefining {kind} '{name}' (previously defined on line {prev_line})",
                )
            )

        self.symbol_kinds[name] = (kind, line_no)
        if kind == "subregister":
            self.invalidated_subregisters.pop(name, None)

    def resolve_target(
        self, name: str, line_no: int, raw_line: str
    ) -> tuple[str, int, int]:
        if name in self.program.registers:
            reg = self.program.registers[name]
            return reg.name, 0, reg.size
        if name in self.program.subregisters:
            sub = self.program.subregisters[name]
            return sub.root_name, sub.root_offset, sub.size
        if name in self.invalidated_subregisters:
            reset_line = self.invalidated_subregisters[name]
            raise AssemblerError(
                line_no,
                f"Subregister '{name}' was invalidated when its register was re-initialized on line {reset_line}",
                raw_line,
            )
        raise AssemblerError(
            line_no, f"Undefined register or subregister '{name}'", raw_line
        )

    def resolve_unitary(
        self, token: str, line_no: int, raw_line: str
    ) -> UnitaryExpr:
        if token in self.program.unitaries:
            return self.program.unitaries[token]
        try:
            primitive = parse_primitive_gate(token)
        except ValueError as exc:
            raise AssemblerError(line_no, str(exc), raw_line) from exc
        if primitive is None:
            raise AssemblerError(
                line_no, f"Undefined gate or unitary '{token}'", raw_line
            )
        return primitive

    def process_line(self, raw_line: str, line_no: int) -> None:
        tokens = _tokenize_line(raw_line, line_no)
        if not tokens:
            return

        head = tokens[0].upper()
        if head in COMMAND_OPS:
            self._handle_command(head, tokens, line_no, raw_line)
        elif len(tokens) >= 2 and tokens[1].upper() in _UNITARY_MACRO_OPS:
            self._handle_unitary_macro(tokens, line_no, raw_line)
        elif head in _UNITARY_MACRO_OPS:
            raise AssemblerError(
                line_no,
                f"'{head}' requires a destination unitary name first (e.g. 'U {head} ...')",
                raw_line,
            )
        else:
            raise AssemblerError(
                line_no, f"Unknown or malformed instruction '{tokens[0]}'", raw_line
            )

    def _handle_command(
        self, op: str, tokens: list[str], line_no: int, raw_line: str
    ) -> None:
        if op == "INITIALIZE":
            _require_arity(tokens, 3, "INITIALIZE <R> <SIZE|[BITS]>", line_no, raw_line)
            name = tokens[1]
            size, bits = _parse_init_spec(tokens[2], line_no, raw_line)
            self.bind_symbol(name, "register", line_no, raw_line)
            # Detach old slices of R so Phase 2 cannot index past a re-sized register.
            stale = [
                sub_name
                for sub_name, sub in self.program.subregisters.items()
                if sub.root_name == name
            ]
            for sub_name in stale:
                del self.program.subregisters[sub_name]
                self.symbol_kinds.pop(sub_name, None)
                self.invalidated_subregisters[sub_name] = line_no
            reg = RegisterInfo(name=name, size=size, initial_bits=bits, defined_line=line_no)
            self.program.registers[name] = reg
            self.program.instructions.append(InitOp(line_no=line_no, register=reg))
            return

        if op == "SELECT":
            _require_arity(
                tokens, 5, "SELECT <S> <R> <OFFSET> <NUMQUBITS>", line_no, raw_line
            )
            sub_name, parent_name = tokens[1], tokens[2]
            root_name, parent_offset, parent_size = self.resolve_target(
                parent_name, line_no, raw_line
            )
            offset = _parse_int(tokens[3], "SELECT offset", 0, line_no, raw_line)
            num_qubits = _parse_int(tokens[4], "SELECT qubit count", 1, line_no, raw_line)
            if offset + num_qubits > parent_size:
                raise AssemblerError(
                    line_no,
                    f"SELECT range [{offset}:{offset + num_qubits}] exceeds size {parent_size} of '{parent_name}'",
                    raw_line,
                )
            self.bind_symbol(sub_name, "subregister", line_no, raw_line)
            sub = SubregisterInfo(
                name=sub_name,
                parent_name=parent_name,
                root_name=root_name,
                root_offset=parent_offset + offset,
                size=num_qubits,
                defined_line=line_no,
            )
            self.program.subregisters[sub_name] = sub
            self.program.instructions.append(SelectOp(line_no=line_no, subregister=sub))
            return

        if op == "APPLY":
            _require_arity(tokens, 3, "APPLY <U> <R>", line_no, raw_line)
            unitary_token, target_name = tokens[1], tokens[2]
            expr = self.resolve_unitary(unitary_token, line_no, raw_line)
            root_name, offset, target_size = self.resolve_target(
                target_name, line_no, raw_line
            )
            if expr.num_qubits != target_size:
                raise AssemblerError(
                    line_no,
                    f"Dimension mismatch in APPLY: '{unitary_token}' operates on {expr.num_qubits} qubit(s), but '{target_name}' has {target_size}",
                    raw_line,
                )
            self.program.instructions.append(
                ApplyOp(
                    line_no=line_no,
                    unitary_name=unitary_token,
                    expr=expr,
                    target_name=target_name,
                    root_name=root_name,
                    offset=offset,
                    num_qubits=target_size,
                )
            )
            return

        # op == "MEASURE"
        _require_arity(tokens, 3, "MEASURE <R> <RES>", line_no, raw_line)
        target_name, dest = tokens[1], tokens[2]
        root_name, offset, target_size = self.resolve_target(
            target_name, line_no, raw_line
        )
        self.bind_symbol(dest, "classical", line_no, raw_line)
        self.program.classical_vars[dest] = target_size
        self.program.instructions.append(
            MeasureOp(
                line_no=line_no,
                target_name=target_name,
                root_name=root_name,
                offset=offset,
                num_qubits=target_size,
                dest=dest,
            )
        )

    def _handle_unitary_macro(
        self, tokens: list[str], line_no: int, raw_line: str
    ) -> None:
        dest, op = tokens[0], tokens[1].upper()
        if op in UNARY_UNITARY_OPS:
            _require_arity(tokens, 3, f"<U> {op} <U1>", line_no, raw_line)
            u1 = self.resolve_unitary(tokens[2], line_no, raw_line)
            num_qubits = u1.num_qubits + (1 if op == "CONTROL" else 0)
            expr = UnitaryExpr(
                kind=op,
                label=f"{op}({u1.label})",
                num_qubits=num_qubits,
                children=(u1,),
            )
        else:
            _require_arity(tokens, 4, f"<U> {op} <U1> <U2>", line_no, raw_line)
            u1 = self.resolve_unitary(tokens[2], line_no, raw_line)
            u2 = self.resolve_unitary(tokens[3], line_no, raw_line)
            if op == "CONCAT" and u1.num_qubits != u2.num_qubits:
                raise AssemblerError(
                    line_no,
                    f"Dimension mismatch in CONCAT: '{tokens[2]}' uses {u1.num_qubits} qubit(s) while '{tokens[3]}' uses {u2.num_qubits}",
                    raw_line,
                )
            num_qubits = u1.num_qubits if op == "CONCAT" else u1.num_qubits + u2.num_qubits
            expr = UnitaryExpr(
                kind=op,
                label=f"{op}({u1.label}, {u2.label})",
                num_qubits=num_qubits,
                children=(u1, u2),
            )

        # Bind destination after resolving operands so patterns like 'U CONCAT U H' work.
        self.bind_symbol(dest, "unitary", line_no, raw_line)
        self.program.unitaries[dest] = expr
        self.program.instructions.append(
            DefineUnitaryOp(line_no=line_no, name=dest, expr=expr)
        )


def assemble(source: str) -> Program:
    """Parse and validate Chapter 7 quantum assembly source text."""
    state = _AssemblerState()
    for line_no, raw_line in enumerate(source.splitlines(), start=1):
        state.process_line(raw_line, line_no)
    return state.program


def assemble_file(path: str | Path) -> Program:
    """Read a quantum assembly file from disk and assemble it."""
    text = Path(path).read_text(encoding="utf-8")
    return assemble(text)
