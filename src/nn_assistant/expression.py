from fractions import Fraction

OPERATORS = {"+", "-", "×", "÷"}
DIGITS = "0123456789"
ALIASES = {"*": "×", "x": "×", "/": "÷", ":": "÷"}


class ExpressionError(ValueError):
    pass


def tokenize(expr):
    tokens, number = [], ""
    for ch in expr.replace(" ", ""):
        ch = ALIASES.get(ch, ch)
        # isdigit() пропускает «²», а int() на нём падает
        if ch in DIGITS:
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
        # унарные минусы считаем циклом: на «------5» рекурсия не нужна
        sign = 1
        while peek() == "-":
            take()
            sign = -sign
        if isinstance(peek(), int):
            return sign * Fraction(take())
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
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    if text == "-0":
        text = "0"
    # дробь, которая после округления выглядит целой (1÷30000 → 0), честно помечаем
    return text if "." in text else "≈" + text
