"""
Shannon binary encoder-decoder implementation.
"""

# Module metadata
# This impl is taken from the seminar materials, so we keep the original author and license
# Also because of that no tests needed, since i trust the author

__author__ = "Mikhail Mikhailov"
__license__ = "MIT"
__version__ = "0.1.0"
__all__ = ["ShannonBinaryEncoder"]

from codinglab.encoders.shannon_binary_base_encoder import AbstractShannonBinaryCoder

from ..types import SourceChar


class ShannonBinaryEncoder(AbstractShannonBinaryCoder):
    """
    Shannon encoder-decoder for prefix codes.

    This encoder implements the Shannon coding algorithm, which
    constructs prefix codes based on cumulative probabilities of
    symbols sorted in decreasing order of probability. The code
    length for a symbol with probability p is ceil(-log2(p)).

    Args:
        probabilities: Ordered dictionary mapping source symbols to their
                        probabilities (must sum to 1.0). The order determines
                        the cumulative probability calculation.

    Raises:
        ValueError: If probabilities don't sum to approximately 1.0
                    or if any probability is non-positive
    """

    def __init__(
        self,
        probabilities: dict[SourceChar, float],
    ) -> None:
        """
        Initialize the Shannon encoder with symbol probabilities.

        Args:
            probabilities: Dictionary mapping source symbols to their
                           probabilities (must sum to 1.0)
            channel_alphabet: Sequence of channel symbols for encoding

        Raises:
            ValueError: If probabilities don't sum to approximately 1.0
        """
        super().__init__(probabilities=probabilities)
