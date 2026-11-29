from fractions import Fraction

OPERATORS = {"+", "-", "×", "÷"}
ALIASES = {"*": "×", "x": "×", "/": "÷", ":": "÷"}


class ExpressionError(ValueError):
    pass


def tokenize(expr):
    tokens, number = [], ""
    for ch in expr.replace(" ", ""):
        ch = ALIASES.get(ch, ch)
        if ch.isdigit():
            number += ch
            continue
        if ch not in OPERATORS:
            raise ExpressionError(f"непонятный символ {ch!r}")
        if number:
            tokens.append(int(number))
            number = ""
        tokens.append(ch)
    if number:
        tokens.append(int(number))
    return tokens


def evaluate(expr):
    # обычный рекурсивный спуск: сначала × и ÷, потом + и -. eval не используем
    tokens = tokenize(expr)
    if not tokens:
        raise ExpressionError("пустое выражение")
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def take():
        nonlocal pos
        pos += 1
        return tokens[pos - 1]

    def factor():
        tok = peek()
        if tok == "-":
            take()
            return -factor()
        if isinstance(tok, int):
            return Fraction(take())
        raise ExpressionError("ждал число")

    def term():
        value = factor()
        while peek() in ("×", "÷"):
            op, right = take(), factor()
            if op == "×":
                value *= right
            elif right == 0:
                raise ExpressionError("деление на ноль")
            else:
                value /= right
        return value

    # числа в токенах всегда разделены операторами, так что после цикла хвоста не бывает
    value = term()
    while peek() in ("+", "-"):
        op, right = take(), term()
        value = value + right if op == "+" else value - right
    return value


def format_number(value):
    if value.denominator == 1:
        return str(value.numerator)
    return f"{float(value):.4f}".rstrip("0")
