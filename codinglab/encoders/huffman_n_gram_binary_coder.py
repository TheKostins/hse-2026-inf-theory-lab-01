"""
Huffman n-gram binary coder for improved coding efficiency via symbol grouping.

This module implements Huffman coding over n-grams (blocks of n consecutive
source symbols) rather than individual symbols. By encoding symbol blocks,
the expected code length per source symbol converges faster to the entropy
rate H(X) than single-symbol Huffman coding, satisfying
H(X) <= L_n/n < H(X) + 1/n under i.i.d. source assumptions.
"""

__author__ = "Konstantin Anisimov"
__licence__ = "BSD-3-Clause"
__version__ = "0.1.0"
__all__ = ["HuffmanNGramBinaryCoder"]


from collections.abc import Mapping, Sequence
from itertools import product
from typing import Optional

from codinglab.interfaces import Decoder, Encoder

from .binary_symbols import BinaryAlphabet
from .huffman_binary_coder import HuffmanBinaryCoder
from .probability_model import ProbabilityModel
from ..types import SourceChar

_PAD_EPSILON = 1e-9
"""Probability assigned to padded n-grams in the Huffman tree.

Padded n-grams appear at most once per message (as the final n-gram when the
message length is not divisible by n), so they should receive long codewords.
A very small epsilon achieves this without excluding them from the tree.
"""


class HuffmanNGramBinaryCoder(
    Encoder[SourceChar, BinaryAlphabet],
    Decoder[SourceChar, BinaryAlphabet],
):
    """
    Huffman binary coder operating on n-grams of source symbols.

    Groups the source message into consecutive blocks of n symbols and applies
    Huffman coding to those blocks. Under an i.i.d. source with entropy H(X),
    the expected code length per source symbol L_n/n satisfies:

        H(X) <= L_n / n < H(X) + 1/n

    so the per-symbol redundancy shrinks as 1/n.

    N-gram probabilities are computed from the individual symbol probabilities
    under the independence assumption: P(s_1,...,s_n) = prod P(s_i).

    Messages whose length is not a multiple of n are supported via backpadding:
    the final incomplete n-gram is padded with ``None`` sentinels to length n
    before encoding. All possible padded n-grams are pre-included in the
    Huffman tree with probability :data:`_PAD_EPSILON`, giving them long
    codewords appropriate to their rarity. On decoding, trailing ``None``
    symbols are stripped to recover the original message.
    """

    def __init__(self, probabilities: Mapping[SourceChar, float], n: int) -> None:
        """
        Initialize the n-gram Huffman coder.

        Args:
            probabilities: Mapping from source symbols to their probabilities.
                           Must sum to approximately 1.0 with all values positive.
            n: Block (n-gram) size. Larger values improve coding efficiency but
               increase the alphabet size of the internal Huffman coder
               exponentially (O(|Σ|^n) n-grams).

        Raises:
            ValueError: If ``probabilities`` does not define a valid distribution.
        """
        ProbabilityModel(probabilities)  # validate input before computing n-grams
        self._ngram_size = n
        ngram_probabilities: dict[tuple, float] = {}

        for ngram in product(probabilities.keys(), repeat=n):
            ngram_prob = 1.0
            for symbol in ngram:
                ngram_prob *= probabilities[symbol]
            ngram_probabilities[ngram] = ngram_prob

        # Padded n-grams: all symbol prefixes of length 1..(n-1) with trailing None padding
        for num_pads in range(1, n):
            prefix_len = n - num_pads
            for prefix in product(probabilities.keys(), repeat=prefix_len):
                ngram_probabilities[prefix + (None,) * num_pads] = _PAD_EPSILON

        # Normalize so probabilities sum to exactly 1.0 (required by ProbabilityModel)
        total = sum(ngram_probabilities.values())
        ngram_probabilities = {k: v / total for k, v in ngram_probabilities.items()}

        self._huffman_coder: HuffmanBinaryCoder[tuple] = HuffmanBinaryCoder(
            ngram_probabilities
        )

    def encode(self, message: Sequence[SourceChar]) -> Sequence[BinaryAlphabet]:
        """
        Encode a source message into a binary sequence.

        The message is split into n-grams. If the final n-gram is shorter than
        n, it is backpadded with ``None`` sentinels before encoding.

        Args:
            message: Sequence of source symbols to encode.

        Returns:
            Flat sequence of :class:`BinaryAlphabet` symbols representing the
            concatenated Huffman codewords for all n-grams.
        """
        ngrams: list[tuple] = [
            tuple(message[i : i + self._ngram_size])
            for i in range(0, len(message), self._ngram_size)
        ]
        if ngrams and len(ngrams[-1]) < self._ngram_size:
            last = ngrams[-1]
            ngrams[-1] = last + (None,) * (self._ngram_size - len(last))
        encoded_ngrams = self._huffman_coder.encode(ngrams)
        return encoded_ngrams

    def decode(self, encoded: Sequence[BinaryAlphabet]) -> Sequence[SourceChar]:
        """
        Decode a binary sequence back into source symbols.

        Reconstructs n-gram tuples via the internal Huffman decoder, flattens
        them, and strips any trailing ``None`` pad sentinels introduced during
        encoding.

        Args:
            encoded: Binary sequence produced by :meth:`encode`.

        Returns:
            Recovered source symbol sequence (without padding).
        """
        ngrams = self._huffman_coder.decode(encoded)
        decoded_message: list[SourceChar] = []
        for ngram in ngrams:
            decoded_message.extend(ngram)
        while decoded_message and decoded_message[-1] is None:
            decoded_message.pop()
        return decoded_message

    @property
    def code_table(self) -> Optional[dict[SourceChar, Sequence[BinaryAlphabet]]]:
        """
        Not available for n-gram coders.

        Returns ``None`` because codewords are assigned to n-gram tuples, not
        to individual source symbols.
        """
        return None
