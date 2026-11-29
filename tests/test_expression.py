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


def test_tokenize_rejects_superscript():
    # «²».isdigit() == True, но числом это не считаем
    with pytest.raises(ExpressionError, match="непонятный"):
        tokenize("2²")


def test_many_unary_minuses():
    assert evaluate("--5") == 5
    assert evaluate("3×--2") == 6
    # раньше это была рекурсия на каждый минус
    assert evaluate("-" * 5001 + "1") == -1


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (Fraction(-7, 2), "-3.5"),
        (Fraction(200001, 100000), "≈2"),
        (Fraction(1, 30000), "≈0"),
        (Fraction(-1, 30000), "≈0"),
    ],
)
def test_format_number_rounding(value, text):
    assert format_number(value) == text
