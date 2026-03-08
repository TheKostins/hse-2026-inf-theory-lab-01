"""
Shannon-Fano-Elias Coder for prefix binary codes implementation

This module implements the Shannon-Fano-Elias coding algorithm, which
constructs prefix codes based on the cumulative distribution function.
"""

import math
from typing import Any, Mapping, override

from ..types import SourceChar
from .abstract_shannon_binary import AbstractShannonBinaryCoder

__author__ = "Konstantin Anisimov"
__licence__ = "BSD-3-Clause"
__version__ = "0.1.0"
__all__ = ["ShannonFanoEliasBinaryCoder"]


class ShannonFanoEliasBinaryCoder(AbstractShannonBinaryCoder):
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

        super().__init__(probabilities=probabilities)

    @classmethod
    @override
    def _sort_probability_key(cls, item: tuple[SourceChar, float]) -> Any:
        """
        Key function for sorting symbols by their cumulative probability."""
        return item[0], -item[1]

    @classmethod
    @override
    def _compute_modified_cumulative(
        cls,
        cumulative_probs: dict[SourceChar, float],
        probabilities: Mapping[SourceChar, float],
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
    @override
    def _code_length(cls, prob: float) -> int:
        return math.ceil(-math.log2(prob)) + 1
