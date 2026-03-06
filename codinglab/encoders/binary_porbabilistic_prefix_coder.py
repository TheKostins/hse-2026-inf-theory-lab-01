"""
Module containing the implementation of the Binary Probabilistic Prefix Coder.
"""

__author__ = "Konstantin Anisimov"
__licence__ = "BSD-3-Clause"
__version__ = "0.1.0"
__all__ = ["BinaryProbabilisticPrefixCoder"]

import math
from abc import ABC

from codinglab.types import SourceChar

from .binary_utils import BinaryAlphabet
from .prefix_coder import PrefixEncoderDecoder


class BinaryProbabilisticPrefixCoder(
    PrefixEncoderDecoder[SourceChar, BinaryAlphabet], ABC
):
    """
    A base class for binary probabilistic prefix coders, which generate prefix codes based on symbol probabilities.
    Implements common methods on top of the PrefixEncoderDecoder, such as probability validation
    and calculation of expected code length, entropy, and coding efficiency.
    IMPORTANT: All children must call _pre_init(probabilities) before super().__init__(...) to ensure probabilities are set up correctly.
    Attributes:
        _probabilities: Mapping of source symbols to their probabilities.
    Properties:
        expected_code_length: Expected number of channel symbols per source symbol, weighted by symbol probabilities.
        entropy: Shannon entropy of the source in bits (for binary channel).
        coding_efficiency: Ratio of entropy to expected code length, representing how close the code is to optimal.
    """

    def __init__(self, probabilities: dict[SourceChar, float]) -> None:
        """
        Initialize the binary probabilistic prefix coder with symbol probabilities.
        Args:
            probabilities: Ordered dictionary mapping source symbols to their
                           probabilities (must sum to 1.0).

        Raises:
            ValueError: If probabilities don't sum to approximately 1.0
                        and if any probability is non-positive
        """
        super().__init__(
            source_alphabet=list(probabilities.keys()),
            channel_alphabet=list(BinaryAlphabet),
        )

    def _pre_init(self, probabilities: dict[SourceChar, float]) -> None:
        """
        Pre-initialization hook for subclasses to perform setup before the base class initialization.

        Args:
            probabilities: Ordered dictionary mapping source symbols to their
                           probabilities (must sum to 1.0).
        """
        err = self._check_probabilities(probabilities)
        if err is not None:
            raise ValueError(err)
        self._probabilities = probabilities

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
