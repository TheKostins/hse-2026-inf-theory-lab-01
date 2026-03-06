import math
from enum import StrEnum


class BinaryAlphabet(StrEnum):
    zero = "0"
    one = "1"


def code_length(prob: float) -> int:
    """
    Compute the Shannon-Fano-Elias code length for a symbol with given probability.

    Args:
        prob: Symbol probability p(x), must be in (0, 1].

    Returns:
        Code length l(x) = ⌈-log₂(p(x))⌉ + 1
    """
    return math.ceil(-math.log2(prob)) + 1


def float_to_base_repr(p: float, base: int, precision: int) -> list[BinaryAlphabet]:
    """
    Return the fixed-point base-`base` representation of a float p.

    Computes the first `precision` digits of p in the given base by scaling
    p by base**precision, then extracting digits via repeated modulo/division.

    Args:
        p: Float in [0, 1) to represent.
        base: Numeral base (e.g. 2 for binary).
        precision: Number of digits to produce.

    Returns:
        List of digit characters, most significant first.
    """
    scaled = int(p * base**precision)
    digits: list[BinaryAlphabet] = []
    for _ in range(precision):
        digits.append(BinaryAlphabet(str(scaled % base)))
        scaled //= base
    return list(reversed(digits))
