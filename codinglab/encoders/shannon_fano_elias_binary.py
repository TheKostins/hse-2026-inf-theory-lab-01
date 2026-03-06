"""
Shannon-Fano-Elias Coder for prefix binary codes implementation

This module implements the Shannon-Fano-Elias coding algorithm, which
constructs prefix codes based on the cumulative distribution function.
"""

from enum import StrEnum
from typing import override
import math

from .prefix_coder import PrefixEncoderDecoder
from ..types import SourceChar
from .prefix_code_tree import PrefixCodeTree


__author__ = "Konstantin Anisimov"
__licence__ = "BSD-3-Clause"
__version__ = "0.1.0"
__all__ = ["BinaryAlphabet", "ShannonFanoEliasBinaryCoder"]


class BinaryAlphabet(StrEnum):
    zero = "0"
    one = "1"


def _code_length(prob: float) -> int:
    """
    Compute the Shannon-Fano-Elias code length for a symbol with given probability.

    Args:
        prob: Symbol probability p(x), must be in (0, 1].

    Returns:
        Code length l(x) = ⌈-log₂(p(x))⌉ + 1
    """
    return math.ceil(-math.log2(prob)) + 1


def _float_to_base_repr(p: float, base: int, precision: int) -> list[BinaryAlphabet]:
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


class ShannonFanoEliasBinaryCoder(PrefixEncoderDecoder[SourceChar, BinaryAlphabet]):
    """
    Shannon-Fano-Elias Coder for binary prefix codes.

    This coder implements the Shannon-Fano-Elias coding algorithm, which
    constructs prefix codes based on the cumulative distribution function.
    For each symbol x with probability p(x), the code length is:
    l(x) = -⌈log₂(p(x))⌉ + 1
    The code is the binary representation of the modified cumulative
    probability F̄(x) = Σ_{a<x} p(a) + p(x)/2, truncated to l(x) bits.

    Attributes:
        _probabilities: Ordered dictionary mapping source symbols to their probabilities
        _cumulative_probs: Dictionary mapping symbols to their cumulative probabilities
        _modified_cumulative: Dictionary mapping symbols to their modified cumulative F̄(x)
    """

    def __init__(
        self,
        probabilities: dict[SourceChar, float],
    ) -> None:
        """
        Initialize the Shannon-Fano-Elias encoder with symbol probabilities.

        Args:
            probabilities: Ordered dictionary mapping source symbols to their
                           probabilities (must sum to 1.0). The order determines
                           the cumulative probability calculation.

        Raises:
            ValueError: If probabilities don't sum to approximately 1.0
                       or if any probability is non-positive
        """

        probabilities_error = self._check_probabilities(probabilities)
        if probabilities_error:
            raise ValueError(probabilities_error)

        self._probabilities = probabilities
        self._cumulative_probs = self._compute_cumulative_probs(probabilities)
        self._modified_cumulative = self._compute_modified_cumulative(
            cumulative_probs=self._cumulative_probs, probabilities=probabilities
        )

        super().__init__(list(probabilities.keys()), list(BinaryAlphabet))

    @classmethod
    def _compute_cumulative_probs(
        cls, probabilities: dict[SourceChar, float]
    ) -> dict[SourceChar, float]:
        """
        Compute the cumulative probability F(x) = Σ_{a < x} p(a) for each symbol.

        Symbols are sorted lexicographically before accumulation, so the ordering
        is deterministic regardless of insertion order in `probabilities`.

        Args:
            probabilities: Mapping of source symbols to their probabilities.

        Returns:
            Dict mapping each symbol to its cumulative probability F(x).
        """
        sorted_symbols = sorted(
            probabilities.items(),
            key=lambda x: (x[0], -x[1]),  # Sort by key, only then by prob
        )

        cumulative = 0.0
        cumulative_probs: dict[SourceChar, float] = {}

        for sym, prob in sorted_symbols:
            cumulative_probs[sym] = cumulative
            cumulative += prob

        return cumulative_probs

    @classmethod
    def _compute_modified_cumulative(
        cls,
        cumulative_probs: dict[SourceChar, float],
        probabilities: dict[SourceChar, float],
    ) -> dict[SourceChar, float]:
        """
        Compute the modified cumulative probability F̄(x) = F(x) + p(x)/2 for each symbol.

        This midpoint value is the basis of the Shannon-Fano-Elias codeword for x:
        its binary expansion, truncated to l(x) bits, is guaranteed to lie in
        the interval [F(x), F(x) + p(x)) and is therefore prefix-free.

        Args:
            cumulative_probs: Mapping of symbols to their cumulative probabilities F(x).
            probabilities: Mapping of symbols to their individual probabilities p(x).

        Returns:
            Dict mapping each symbol to its modified cumulative probability F̄(x).
        """
        modified_cumulative: dict[SourceChar, float] = {}

        for sym, prob in cumulative_probs.items():
            modified_cumulative[sym] = prob + probabilities[sym] / 2

        return modified_cumulative

    @classmethod
    def _check_probabilities(cls, probabilities: dict[SourceChar, float]) -> str | None:
        """
        Checks if valid probabilities given

        Args:
            probabilities: Ordered dictionary mapping source symbols to their
                           probabilities (must sum to 1.0). The order determines
                           the cumulative probability calculation.
        Returns:
            None: If probabilities are valid
            str error: Otherwise
        """
        prob_sum = 0.0
        for sym, prob in probabilities.items():
            if prob <= 0:
                return f"Probability of {sym} is {prob}, which is non-positive"
            prob_sum += prob

        if not math.isclose(prob_sum, 1.0):
            return "Probabilities must add up to 1"

        return None

    @override
    def _build_prefix_code_tree(self) -> None:
        """
        Build the prefix code tree from the modified cumulative probabilities.

        For each symbol, computes its codeword as the binary representation of
        F̄(x) truncated to l(x) = ⌈-log₂(p(x))⌉ + 1 bits, then inserts it into
        the prefix code tree. Finally builds the encode/decode lookup table.
        """
        self._tree = PrefixCodeTree()

        for sym, mod_prob in self._modified_cumulative.items():
            code_len = _code_length(self._probabilities[sym])
            code = _float_to_base_repr(mod_prob, 2, code_len)
            self._tree.insert_code(code=code, symbol=sym)

        self._build_table_from_tree()

    @property
    def expected_code_length(self) -> float:
        """
        Calculate the expected code length.

        Returns:
            Expected number of channel symbols per source symbol,
            weighted by symbol probabilities
        """
        if not self._code_table:
            return 0.0

        total = 0.0
        for sym, prob in self._probabilities.items():
            total += prob * len(self._code_table[sym])
        return total

    @property
    def entropy(self) -> float:
        """
        Calculate the Shannon entropy of the source.

        Returns:
            Shannon entropy in bits (for binary channel)
        """
        h = 0.0
        for prob in self._probabilities.values():
            h -= prob * math.log2(prob)
        return h

    @property
    def coding_efficiency(self) -> float:
        """
        Calculate the coding efficiency.

        Returns:
            Ratio of entropy to expected code length,
            representing how close the code is to optimal
        """
        expected_len = self.expected_code_length
        if expected_len == 0:
            return 0.0
        return self.entropy / expected_len
