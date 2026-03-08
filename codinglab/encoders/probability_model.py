"""
Probability model for source symbols used by probabilistic coders.
"""

__author__ = "Konstantin Anisimov"
__licence__ = "BSD-3-Clause"
__version__ = "0.1.0"
__all__ = ["ProbabilityModel"]

import math
from types import MappingProxyType
from typing import Generic, Mapping

from codinglab.types import Symbol


class ProbabilityModel(Generic[Symbol]):
    """
    Immutable probability model for a source alphabet.

    The model owns validation, alphabet extraction, and source entropy
    calculation so coders can focus on code construction.
    """

    def __init__(self, probabilities: Mapping[Symbol, float]) -> None:
        if not probabilities:
            raise ValueError("Probability mapping cannot be empty")

        normalized = dict(probabilities)
        err = self._check_probabilities(normalized)
        if err is not None:
            raise ValueError(err)

        self._probabilities = MappingProxyType(normalized)

    @staticmethod
    def _check_probabilities(probabilities: Mapping[Symbol, float]) -> str | None:
        prob_sum = 0.0
        for sym, prob in probabilities.items():
            if prob <= 0:
                return f"Probability of {sym} is {prob}, which is non-positive"
            prob_sum += prob

        if not math.isclose(prob_sum, 1.0):
            return "Probabilities must add up to 1"

        return None

    @property
    def probabilities(self) -> Mapping[Symbol, float]:
        """Validated source-symbol probabilities."""
        return self._probabilities

    @property
    def alphabet(self) -> tuple[Symbol, ...]:
        """Source alphabet in insertion order."""
        return tuple(self._probabilities.keys())

    @property
    def entropy(self) -> float:
        """Shannon entropy of the source in bits."""
        h = 0.0
        for prob in self._probabilities.values():
            h -= prob * math.log2(prob)
        return h
