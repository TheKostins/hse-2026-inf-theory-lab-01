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


def _pad_ngram(ngram: tuple[SourceChar, ...], n: int) -> tuple[SourceChar | None, ...]:
    """Pad the given n-gram with None sentinels to length n."""
    return ngram + (None,) * (n - len(ngram))


def _strip_padding(message: Sequence[SourceChar | None]) -> Sequence[SourceChar]:
    """Strip trailing None sentinels from the decoded message."""
    return [symbol for symbol in message if symbol is not None]


def _calculate_full_ngram_probabilities(
    symbol_probs: Mapping[SourceChar, float], n: int
) -> dict[tuple[SourceChar | None, ...], float]:
    """Compute n-gram probabilities from individual symbol probabilities."""
    ngram_probs: dict[tuple[SourceChar | None, ...], float] = {}
    for ngram in product(symbol_probs.keys(), repeat=n):
        prob = 1.0
        for symbol in ngram:
            prob *= symbol_probs[symbol]
        ngram_probs[ngram] = prob
    return ngram_probs


def _calculate_backpadded_ngram_probabilities(
    symbol_probs: Mapping[SourceChar, float], n: int
) -> dict[tuple[SourceChar | None, ...], float]:
    """Compute probabilities for all padded n-grams."""
    ngram_probs: dict[tuple[SourceChar | None, ...], float] = {}
    for num_pads in range(1, n):
        prefix_len = n - num_pads
        for prefix in product(symbol_probs.keys(), repeat=prefix_len):
            ngram_probs[_pad_ngram(prefix, n)] = _PAD_EPSILON
    return ngram_probs


def _normalize_probabilities(
    probs: dict[tuple[SourceChar | None, ...], float],
) -> dict[tuple[SourceChar | None, ...], float]:
    """Normalize probabilities to sum to 1.0."""
    total = sum(probs.values())
    return {k: v / total for k, v in probs.items()}


def _calculate_ngram_alphabet(
    symbol_probs: Mapping[SourceChar, float], n: int
) -> dict[tuple[SourceChar | None, ...], float]:
    """Compute the full n-gram alphabet and their probabilities."""
    ngram_probs = _calculate_full_ngram_probabilities(symbol_probs, n)
    backpadded_probs = _calculate_backpadded_ngram_probabilities(symbol_probs, n)
    ngram_probs.update(backpadded_probs)
    return _normalize_probabilities(ngram_probs)


def _partition_message_into_ngrams(
    message: Sequence[SourceChar], n: int
) -> list[tuple[SourceChar, ...]]:
    """Partition the message into n-grams, padding the final one if necessary."""
    ngrams: list[tuple] = [tuple(message[i : i + n]) for i in range(0, len(message), n)]
    if ngrams and len(ngrams[-1]) < n:
        last = ngrams[-1]
        ngrams[-1] = _pad_ngram(last, n)
    return ngrams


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
        # Initialize the base probability model to validate the input distribution.
        ProbabilityModel(probabilities)
        self._ngram_size = n

        ngram_probabilities: dict[tuple[SourceChar | None, ...], float] = (
            _calculate_ngram_alphabet(probabilities, n)
        )
        self._huffman_coder: HuffmanBinaryCoder[tuple[SourceChar | None, ...]] = (
            HuffmanBinaryCoder(ngram_probabilities)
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
        ngrams: list[tuple[SourceChar | None, ...]] = _partition_message_into_ngrams(
            message, self._ngram_size
        )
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
        decoded_message: list[SourceChar | None] = []
        for ngram in ngrams:
            decoded_message.extend(ngram)
        return _strip_padding(decoded_message)

    @property
    def code_table(self) -> Optional[dict[SourceChar, Sequence[BinaryAlphabet]]]:
        """
        Not available for n-gram coders.

        Returns ``None`` because codewords are assigned to n-gram tuples, not
        to individual source symbols.
        """
        return None

    @property
    def ngram_entropy(self) -> float:
        """Shannon entropy of the n-gram source in bits per n-gram."""
        return self._huffman_coder.entropy

    @property
    def source_entropy_per_symbol(self) -> float:
        """Shannon entropy of the original source in bits per source symbol."""
        return self.ngram_entropy / self._ngram_size

    @property
    def expected_code_length_per_symbol(self) -> float:
        """Expected number of channel symbols per source symbol."""
        return self._huffman_coder.expected_code_length / self._ngram_size

    @property
    def coding_efficiency_per_symbol(self) -> float:
        """Ratio of per-symbol entropy to per-symbol expected code length."""
        return (
            self.source_entropy_per_symbol / self.expected_code_length_per_symbol
        )

    @property
    def codetable_entry_count(self) -> int:
        """Number of n-gram codewords in the internal Huffman codetable."""
        if self._huffman_coder._code_table is None:
            return 0
        return len(self._huffman_coder._code_table)

    
