"""
Module defining the AbstractShannonBinaryCoder class,
which serves as a base for Shannon binary encoders.
"""

import math
from abc import ABC
from typing import Any, override

from ..types import SourceChar
from .binary_utils import BinaryAlphabet, code_length, float_to_base_repr
from .prefix_code_tree import PrefixCodeTree
from .prefix_coder import PrefixEncoderDecoder

__author__ = "Konstantin Anisimov"
__licence__ = "BSD-3-Clause"
__version__ = "0.1.0"
__all__ = ["AbstractShannonBinaryCoder"]


class AbstractShannonBinaryCoder(PrefixEncoderDecoder[SourceChar, BinaryAlphabet], ABC):
    """
    Abstract base class for Shannon binary encoders.

    This class defines the interface and common functionality for Shannon binary encoders.
    Concrete implementations must provide the method to build the prefix code tree
    based on the probabilities of the source symbols.
    Attributes:
        _probabilities: Mapping of source symbols to their probabilities.
        _cumulative_probs: Cumulative probabilities F(x) = Σ_{a < x} p(a) for each symbol.
        _modified_cumulative: Cumulative probabilities used for code generation, which may be modified by subclasses.
    """

    def __init__(
        self,
        probabilities: dict[SourceChar, float],
    ) -> None:
        """
        Initialize the encoder with symbol probabilities.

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
    def _sort_probability_key(cls, item: tuple[SourceChar, float]) -> Any:
        """
        Key function for sorting symbols by their cumulative probability.

        Sorts primarily by symbol (lexicographically) to ensure deterministic
        ordering, and secondarily by probability in descending order to break
        ties in a consistent way.

        Args:
            item: Tuple of (symbol, probability)

        Returns:
            Sorting key tuple
        """
        return -item[1], item[0]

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

    @classmethod
    def _compute_cumulative_probs(
        cls, probabilities: dict[SourceChar, float]
    ) -> dict[SourceChar, float]:
        """
        Compute the cumulative probability F(x) = Σ_{a < x} p(a) for each symbol.

        Symbols are sorted as defined by _sort_probability_key class function

        Args:
            probabilities: Mapping of source symbols to their probabilities.

        Returns:
            Dict mapping each symbol to its cumulative probability F(x).
        """
        sorted_symbols = sorted(
            probabilities.items(),
            key=cls._sort_probability_key,  # Sort by key, only then by prob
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
        probabilities: dict[SourceChar, float],  # pyright: ignore[reportUnusedParameter]
    ) -> dict[SourceChar, float]:
        """
        Abstract method to compute the cumulative probabilities for the source symbols.

        Returns:
            A dictionary mapping each source symbol to its cumulative probability,
            which is used to determine the code for that symbol in Shannon coding.
        """
        return cumulative_probs

    @override
    def _build_prefix_code_tree(self) -> None:
        """
        Build the prefix code tree from the modified cumulative probabilities.

        For each symbol, computes its codeword as the binary representation of
        modified cumulative probability  truncated to l(x) = ⌈-log₂(p(x))⌉ + 1 bits,
        then inserts it into the prefix code tree.
        Finally builds the encode/decode lookup table.
        """
        self._tree = PrefixCodeTree()

        for sym, mod_prob in self._modified_cumulative.items():
            code_len = code_length(self._probabilities[sym])
            code = float_to_base_repr(mod_prob, 2, code_len)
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
