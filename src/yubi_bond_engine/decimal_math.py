"""Deterministic 50-digit decimal arithmetic primitives for institutional fixed income."""

from __future__ import annotations

from contextlib import contextmanager
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
from typing import Iterator

PRECISION_DIGITS = 50
ZERO = Decimal("0")
ONE = Decimal("1")
TWO = Decimal("2")
TEN = Decimal("10")
HUNDRED = Decimal("100")
BASIS_POINT = Decimal("0.0001")


@contextmanager
def high_precision(prec: int = PRECISION_DIGITS) -> Iterator[Context]:
    """Thread-safe local Decimal context with deterministic banker's rounding."""
    with localcontext() as ctx:
        ctx.prec = prec
        ctx.rounding = ROUND_HALF_EVEN
        yield ctx


def to_decimal(value: Decimal | int | float | str) -> Decimal:
    """Convert numeric inputs cleanly without inheriting binary float noise where avoidable."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, (int, str)):
        return Decimal(value)
    # Convert float via shortest round-trip repr to avoid 0.1 -> 0.10000000000000000555...
    return Decimal(repr(float(value)))


def d_exp(x: Decimal) -> Decimal:
    """High-precision exponential exp(x)."""
    with high_precision():
        return (+x).exp()


def d_ln(x: Decimal) -> Decimal:
    """High-precision natural logarithm ln(x) for x > 0."""
    if x <= ZERO:
        raise ValueError(f"ln domain error: expected x > 0, got {x}")
    with high_precision():
        return (+x).ln()


def d_pow(base: Decimal, exponent: Decimal) -> Decimal:
    """High-precision power base ** exponent for positive base."""
    if base <= ZERO:
        if exponent == ZERO:
            return ONE
        if base == ZERO and exponent > ZERO:
            return ZERO
        if exponent == int(exponent):
            with high_precision():
                return (+base) ** int(exponent)
        raise ValueError(f"pow domain error: non-positive base {base} with fractional exponent {exponent}")
    with high_precision():
        return ((+exponent) * (+base).ln()).exp()


def round_money(value: Decimal, places: int = 6) -> Decimal:
    """Round monetary output only at presentation boundaries."""
    quant = Decimal("1") if places <= 0 else Decimal(f"1e-{places}")
    return value.quantize(quant, rounding=ROUND_HALF_EVEN)
