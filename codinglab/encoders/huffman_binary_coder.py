"""
Huffman Binary Coder for optimal prefix binary codes.

This module implements the Huffman coding algorithm, which constructs a
minimum-redundancy prefix code from a symbol probability distribution.
"""

__author__ = "Konstantin Anisimov"
__licence__ = "BSD-3-Clause"
__version__ = "0.1.0"
__all__ = ["HuffmanBinaryCoder"]


from dataclasses import dataclass
import heapq
from typing import Mapping, override

from codinglab.encoders._probabilistic_metrics import (
    coding_efficiency,
    expected_code_length,
)
from codinglab.encoders.prefix_code_tree import PrefixCodeTree, TreeNode
from codinglab.types import ChannelChar, SourceChar

from .__binary_utils import BinaryAlphabet
from .prefix_coder import PrefixEncoderDecoder
from .probability_model import ProbabilityModel


@dataclass(kw_only=True)
class HuffmanNode(TreeNode[ChannelChar, SourceChar]):
    """Node in the Huffman tree during construction."""

    prob: float

    def __lt__(self, other: "HuffmanNode[ChannelChar, SourceChar]") -> bool:
        return self.prob < other.prob


class HuffmanBinaryCoder(PrefixEncoderDecoder[SourceChar, BinaryAlphabet]):
    """
    Huffman binary prefix coder.

    Builds an optimal prefix code by greedily merging the two least-probable
    symbols into a single node until a single root remains. The expected
    code length L satisfies H(X) <= L < H(X) + 1, where H(X) is the Shannon
    entropy of the source. For dyadic distributions (probabilities that are
    exact powers of two), the bound is tight: L = H(X).
    """

    def __init__(self, probabilities: Mapping[SourceChar, float]) -> None:
        """
        Initialize the Huffman binary coder with symbol probabilities.

        Args:
            probabilities: Ordered dictionary mapping source symbols to their
                           probabilities (must sum to 1.0).

        Raises:
            ValueError: If probabilities don't sum to approximately 1.0
                        and if any probability is non-positive
        """
        self._model = ProbabilityModel(probabilities)
        self._probabilities = self._model.probabilities
        super().__init__(
            source_alphabet=self._model.alphabet,
            channel_alphabet=list(BinaryAlphabet),
        )

    @override
    def _build_prefix_code_tree(self) -> None:
        """Build the Huffman tree based on the symbol probabilities."""
        heap: list[HuffmanNode] = []
        for symbol, prob in self._probabilities.items():
            heapq.heappush(heap, HuffmanNode(prob=prob, value=symbol))

        while len(heap) > 1:
            left = heapq.heappop(heap)
            right = heapq.heappop(heap)
            merged = HuffmanNode(
                prob=left.prob + right.prob,
                value=None,
                children={BinaryAlphabet.zero: left, BinaryAlphabet.one: right},
            )
            heapq.heappush(heap, merged)

        root_huffman_node = heap[0]
        self._tree = PrefixCodeTree(root=root_huffman_node)
        self._build_table_from_tree()

    @property
    def model(self) -> ProbabilityModel[SourceChar]:
        """Probability model used to build the code."""
        return self._model

    @property
    def entropy(self) -> float:
        """Shannon entropy of the source."""
        return self._model.entropy

    @property
    def expected_code_length(self) -> float:
        """Expected number of channel symbols per source symbol."""
        return expected_code_length(self._probabilities, self._code_table)

    @property
    def coding_efficiency(self) -> float:
        """Ratio of entropy to expected code length."""
        return coding_efficiency(self.entropy, self.expected_code_length)
