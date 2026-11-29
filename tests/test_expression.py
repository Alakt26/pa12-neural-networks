from fractions import Fraction

import pytest

from nn_assistant.expression import ExpressionError, evaluate, format_number, tokenize


def test_tokenize_numbers_and_aliases():
    assert tokenize("12 + 3*4/2") == [12, "+", 3, "×", 4, "÷", 2]


def test_tokenize_bad_symbol():
    with pytest.raises(ExpressionError, match="непонятный"):
        tokenize("2=3")


@pytest.mark.parametrize(
    ("expr", "value"),
    [
        ("7+3×2", 13),
        ("10-4-3", 3),
        ("8÷4÷2", 1),
        ("-3+5", 2),
        ("2×-3", -6),
        ("1÷3", Fraction(1, 3)),
    ],
)
def test_evaluate(expr, value):
    assert evaluate(expr) == value


@pytest.mark.parametrize(
    ("expr", "msg"),
    [("", "пустое"), ("5÷0", "ноль"), ("3+", "число"), ("×3", "число")],
)
def test_evaluate_errors(expr, msg):
    with pytest.raises(ExpressionError, match=msg):
        evaluate(expr)


def test_format_number():
    assert format_number(Fraction(6)) == "6"
    assert format_number(Fraction(1, 2)) == "0.5"
    assert format_number(Fraction(1, 3)) == "0.3333"
