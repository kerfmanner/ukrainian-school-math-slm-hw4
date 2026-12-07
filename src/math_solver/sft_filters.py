from __future__ import annotations

import ast
import re
from collections.abc import Iterable
from decimal import Decimal, InvalidOperation

from math_solver.tool_use import find_code_block

LITERAL_CALLS = frozenset({"Fraction", "Decimal", "int", "float", "str", "print"})
FRACTION_CALL = "Fraction"
FRACTION_ARGUMENTS = 2
COMPUTE_NODES: tuple[type[ast.AST], ...] = (
    ast.BinOp,
    ast.AugAssign,
    ast.For,
    ast.While,
    ast.comprehension,
    ast.Compare,
    ast.IfExp,
    ast.BoolOp,
)
TRUNCATING_CALLS = frozenset({"round", "floor", "ceil", "trunc"})
DECIMAL_ROUNDING_METHODS = frozenset({"quantize", "to_integral", "to_integral_value", "to_integral_exact"})
INTEGER_TRUNCATION_CALLS = frozenset({"int"})
HALF_UP_NAME = "ROUND_HALF_UP"
STATEMENT_NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)?")


def is_literal_answer(code: str, statement: str) -> bool:
    tree = ast.parse(code, mode="exec")
    nodes = list(ast.walk(tree))
    if any(isinstance(node, COMPUTE_NODES) for node in nodes):
        return False
    calls = [node for node in nodes if isinstance(node, ast.Call)]
    if any(_call_name(call) not in LITERAL_CALLS for call in calls):
        return False
    divisions = [call for call in calls if _call_name(call) == FRACTION_CALL and len(call.args) == FRACTION_ARGUMENTS]
    if not divisions:
        return True
    return not _code_numbers(nodes) <= statement_numbers(statement)


def half_up_violation(code: str) -> str | None:
    nodes = list(ast.walk(ast.parse(code, mode="exec")))
    calls = [node for node in nodes if isinstance(node, ast.Call)]
    for call in calls:
        name = _call_name(call)
        if name in TRUNCATING_CALLS:
            return f"uses {name}()"
        if name in DECIMAL_ROUNDING_METHODS and not _rounds_half_up(call):
            return f"uses {name}() without rounding=ROUND_HALF_UP"
    truncates = any(isinstance(node, ast.BinOp) and isinstance(node.op, ast.FloorDiv) for node in nodes) or any(
        _call_name(call) in INTEGER_TRUNCATION_CALLS for call in calls
    )
    adds_half = any(isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add) for node in nodes)
    compares = any(isinstance(node, (ast.Compare, ast.IfExp)) for node in nodes)
    uses_decimal_rounding = any(_call_name(call) in DECIMAL_ROUNDING_METHODS for call in calls)
    if truncates and not (adds_half or compares or uses_decimal_rounding):
        return "truncates without a half-up step"
    return None


def leaked_phrase(text: str, phrases: Iterable[str]) -> str | None:
    lowered = text.lower()
    return next((phrase for phrase in phrases if phrase.lower() in lowered), None)


def canonicalize_completion(completion: str, answer: str, marker: str) -> str | None:
    block = find_code_block(completion)
    if block is None:
        return None
    head = completion[: block.end()].rstrip()
    if marker in head:
        return None
    return f"{head}\n\n{marker} {answer}"


def code_key(code: str) -> str:
    return " ".join(code.split())


def statement_numbers(statement: str) -> set[str]:
    numbers = (_canonical_number(match.group(0)) for match in STATEMENT_NUMBER_PATTERN.finditer(statement))
    return {number for number in numbers if number is not None}


def _code_numbers(nodes: Iterable[ast.AST]) -> set[str]:
    numbers: set[str] = set()
    for node in nodes:
        if not isinstance(node, ast.Constant) or isinstance(node.value, bool):
            continue
        if isinstance(node.value, (int, float, str)):
            canonical = _canonical_number(str(node.value))
            numbers.add(canonical if canonical is not None else repr(node.value))
    return numbers


def _canonical_number(text: str) -> str | None:
    try:
        value = Decimal(text.strip().replace(",", "."))
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    return format(value.normalize(), "f")


def _call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def _rounds_half_up(call: ast.Call) -> bool:
    values = [*call.args, *(keyword.value for keyword in call.keywords)]
    return any(_expression_name(value) == HALF_UP_NAME for value in values)


def _expression_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""
