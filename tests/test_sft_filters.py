from __future__ import annotations

import pytest

from math_solver.sft_filters import (
    canonicalize_completion,
    code_key,
    half_up_violation,
    is_literal_answer,
    leaked_phrase,
    statement_numbers,
)

MARKER = "Відповідь:"


@pytest.mark.parametrize(
    ("code", "statement"),
    [
        ("answer = 16", "Периметр квадрата 64 м. Знайди сторону."),
        ("side = 16\nanswer = side", "Периметр квадрата 64 м. Знайди сторону."),
        ('answer = "7/9"', "Запиши 79/9 мішаним числом."),
        ("answer = Fraction(7, 9)", "Запиши неправильний дріб 79/9 мішаним числом. Яка дробова частина?"),
        ("answer = 12", "На яке найбільше число можна скоротити дріб 12/48?"),
        ("print(16)", "Периметр квадрата 64 м."),
    ],
)
def test_literal_answers_are_detected(code: str, statement: str) -> None:
    assert is_literal_answer(code, statement)


@pytest.mark.parametrize(
    ("code", "statement"),
    [
        ("answer = 64 / 4", "Периметр квадрата 64 м."),
        ("answer = Fraction(287, 10)", "Обчисли 287 : 10."),
        ("answer = Fraction(2870, 100)", "Обчисли 2870 : 100."),
        ("answer = math.gcd(30, 54)", "Знайди НСД чисел 30 і 54."),
        ("answer = Decimal('466.1') / 100", "Обчисли 466,1 : 100."),
        ("n = 79\nd = 9\nanswer = Fraction(n % d, d)", "Запиши 79/9 мішаним числом."),
    ],
)
def test_computed_answers_are_not_literal(code: str, statement: str) -> None:
    assert not is_literal_answer(code, statement)


def test_statement_numbers_accept_decimal_commas() -> None:
    assert statement_numbers("Обчисли 466,1 : 100 і 0.50") == {"466.1", "100", "0.5"}


@pytest.mark.parametrize(
    "code",
    [
        "answer = round(465501, -3)",
        "answer = math.floor(465501 / 1000) * 1000",
        "answer = math.ceil(465501 / 1000) * 1000",
        "from math import floor\nanswer = floor(465501 / 1000) * 1000",
        "answer = int(Decimal(465501).quantize(Decimal('1E3')))",
        "answer = 465501 // 1000 * 1000",
        "answer = int(465501 / 1000) * 1000",
    ],
)
def test_rounding_shortcuts_are_rejected(code: str) -> None:
    assert half_up_violation(code) is not None


@pytest.mark.parametrize(
    "code",
    [
        "n = 465501\np = 1000\nanswer = ((n + p // 2) // p) * p",
        "n = 465501\np = 1000\nanswer = int((Decimal(n) / p).quantize(Decimal(1), rounding=ROUND_HALF_UP)) * p",
        "n = 465501\np = 1000\nanswer = (n // p + (1 if n % p >= p // 2 else 0)) * p",
        "n = 465501\nanswer = n - n % 1000 + (1000 if n % 1000 >= 500 else 0)",
    ],
)
def test_half_up_rounding_is_accepted(code: str) -> None:
    assert half_up_violation(code) is None


def test_leaked_phrase_is_case_insensitive() -> None:
    assert leaked_phrase("За ПІДКАЗКОЮ ділимо", ["підказк"]) == "підказк"
    assert leaked_phrase("Ділимо 64 на 4", ["підказк"]) is None


def test_canonicalize_replaces_the_answer_line_and_drops_trailing_text() -> None:
    completion = "Ділимо.\n```python\nanswer = 64 / 4\n```\nОтже, сторона 15 м.\nВідповідь: 15"
    assert canonicalize_completion(completion, "16", MARKER) == "Ділимо.\n```python\nanswer = 64 / 4\n```\n\nВідповідь: 16"


def test_canonicalize_keeps_the_executed_python_block() -> None:
    completion = "Рахую.\n```python\nanswer = 2 + 2\n```\nВивід:\n```\n4\n```\nВідповідь: 4"
    assert canonicalize_completion(completion, "4", MARKER) == "Рахую.\n```python\nanswer = 2 + 2\n```\n\nВідповідь: 4"


def test_canonicalize_rejects_a_marker_before_the_code() -> None:
    completion = "Відповідь: 5\n```python\nanswer = 2 + 3\n```\nВідповідь: 5"
    assert canonicalize_completion(completion, "5", MARKER) is None


def test_canonicalize_needs_a_code_block() -> None:
    assert canonicalize_completion("Відповідь: 5", "5", MARKER) is None


def test_code_key_ignores_whitespace() -> None:
    assert code_key("answer = 1 +  2\n") == code_key("answer = 1 + 2")
