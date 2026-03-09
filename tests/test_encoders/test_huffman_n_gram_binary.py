# tests/test_encoders/test_huffman_n_gram_binary.py
"""Tests for the Huffman n-gram binary coder module."""

from collections import OrderedDict
from math import log2

import pytest

from codinglab.encoders.binary_symbols import BinaryAlphabet
from codinglab.encoders.huffman_binary_coder import HuffmanBinaryCoder
from codinglab.encoders.huffman_n_gram_binary_coder import HuffmanNGramBinaryCoder
from codinglab.interfaces import Decoder, Encoder


def _entropy(probs: dict) -> float:
    return -sum(p * log2(p) for p in probs.values())


class TestHuffmanNGramBinaryCoder:
    """Tests for HuffmanNGramBinaryCoder."""

    @pytest.fixture
    def dyadic_coder_n2(self):
        """n=2 coder with dyadic probs — n-gram Huffman achieves entropy exactly."""
        probs = OrderedDict([("a", 0.5), ("b", 0.25), ("c", 0.125), ("d", 0.125)])
        return HuffmanNGramBinaryCoder(probs, n=2)

    @pytest.fixture
    def asymmetric_coder_n2(self):
        """n=2 coder with an asymmetric non-dyadic distribution."""
        probs = OrderedDict([("a", 0.7), ("b", 0.2), ("c", 0.1)])
        return HuffmanNGramBinaryCoder(probs, n=2)

    @pytest.fixture
    def two_symbol_coder_n3(self):
        """n=3 coder with a binary source."""
        probs = OrderedDict([("a", 0.6), ("b", 0.4)])
        return HuffmanNGramBinaryCoder(probs, n=3)

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def test_initialization_valid_n1(self):
        """n=1 construction works without error."""
        coder = HuffmanNGramBinaryCoder({"a": 0.5, "b": 0.5}, n=1)
        assert coder is not None

    def test_initialization_valid_n2(self, dyadic_coder_n2):
        """n=2 coder is created without error."""
        assert dyadic_coder_n2 is not None

    def test_initialization_valid_n3(self, two_symbol_coder_n3):
        """n=3 coder is created without error."""
        assert two_symbol_coder_n3 is not None

    def test_initialization_invalid_probabilities(self):
        """ValueError is propagated when input probabilities don't sum to 1."""
        with pytest.raises(ValueError):
            HuffmanNGramBinaryCoder({"a": 0.5, "b": 0.3}, n=2)

    def test_initialization_non_positive_probability(self):
        """ValueError is propagated for zero or negative probability."""
        with pytest.raises(ValueError):
            HuffmanNGramBinaryCoder({"a": 1.0, "b": 0.0}, n=2)

    def test_initialization_internal_code_table_size(self):
        """Internal Huffman coder has |Σ|^n regular + sum(|Σ|^k, k=1..n-1) padded entries."""
        probs = OrderedDict([("a", 0.6), ("b", 0.4)])
        n = 3
        coder = HuffmanNGramBinaryCoder(probs, n=n)
        alphabet_size = len(probs)
        regular = alphabet_size**n
        padded = sum(alphabet_size**k for k in range(1, n))
        assert len(coder._huffman_coder.code_table) == regular + padded

    # ------------------------------------------------------------------
    # Protocol compliance
    # ------------------------------------------------------------------

    def test_implements_encoder_protocol(self, dyadic_coder_n2):
        """Instance satisfies the Encoder protocol."""
        assert isinstance(dyadic_coder_n2, Encoder)

    def test_implements_decoder_protocol(self, dyadic_coder_n2):
        """Instance satisfies the Decoder protocol."""
        assert isinstance(dyadic_coder_n2, Decoder)

    # ------------------------------------------------------------------
    # code_table property
    # ------------------------------------------------------------------

    def test_code_table_returns_none(
        self, dyadic_coder_n2, asymmetric_coder_n2, two_symbol_coder_n3
    ):
        """code_table is always None — codewords are assigned to n-grams, not symbols."""
        assert dyadic_coder_n2.code_table is None
        assert asymmetric_coder_n2.code_table is None
        assert two_symbol_coder_n3.code_table is None

    def test_ngram_entropy_is_block_entropy(self, dyadic_coder_n2):
        """ngram_entropy reports entropy in bits per n-gram."""
        probs = {"a": 0.5, "b": 0.25, "c": 0.125, "d": 0.125}
        assert dyadic_coder_n2.ngram_entropy == pytest.approx(
            2 * _entropy(probs), abs=0.01
        )

    def test_source_entropy_per_symbol_matches_symbol_entropy(self, dyadic_coder_n2):
        """source_entropy_per_symbol matches the underlying source entropy."""
        probs = {"a": 0.5, "b": 0.25, "c": 0.125, "d": 0.125}
        assert dyadic_coder_n2.source_entropy_per_symbol == pytest.approx(
            _entropy(probs), abs=0.01
        )

    def test_coding_efficiency_per_symbol_is_bounded(self, dyadic_coder_n2):
        """Per-symbol coding efficiency stays within the usual bounds."""
        assert 0 < dyadic_coder_n2.coding_efficiency_per_symbol <= 1.0 + 1e-9

    def test_codebook_entry_count_matches_internal_table(self, two_symbol_coder_n3):
        """Public entry-count accessor matches the internal Huffman table size."""
        assert two_symbol_coder_n3.codebook_entry_count == len(
            two_symbol_coder_n3._huffman_coder.code_table
        )

    # ------------------------------------------------------------------
    # Encode / decode — divisible length
    # ------------------------------------------------------------------

    def test_encode_produces_binary_symbols(self, dyadic_coder_n2):
        """Encoding produces only BinaryAlphabet symbols."""
        result = dyadic_coder_n2.encode(["a", "b", "c", "d", "a", "b"])
        for sym in result:
            assert sym in (BinaryAlphabet.zero, BinaryAlphabet.one)

    def test_encode_decode_roundtrip_divisible(
        self, dyadic_coder_n2, asymmetric_coder_n2, two_symbol_coder_n3
    ):
        """Encode then decode returns the original sequence when length is divisible by n."""
        cases = [
            (dyadic_coder_n2, ["a", "b", "c", "d", "a", "b"]),
            (asymmetric_coder_n2, ["a", "b", "c", "a", "a", "b"]),
            (two_symbol_coder_n3, ["a", "b", "a", "b", "b", "a"]),
        ]
        for coder, message in cases:
            assert list(coder.decode(coder.encode(message))) == message

    def test_encode_empty_message(self, dyadic_coder_n2):
        """encode([]) returns an empty sequence."""
        assert list(dyadic_coder_n2.encode([])) == []

    def test_decode_empty_sequence(self, dyadic_coder_n2):
        """decode([]) returns an empty sequence."""
        assert list(dyadic_coder_n2.decode([])) == []

    def test_encode_unknown_symbol_raises(self, dyadic_coder_n2):
        """ValueError when encoding a symbol absent from the source alphabet."""
        with pytest.raises(ValueError):
            dyadic_coder_n2.encode(["z"])

    # ------------------------------------------------------------------
    # Encode / decode — backpadding (non-divisible length)
    # ------------------------------------------------------------------

    def test_roundtrip_single_symbol(self, dyadic_coder_n2, two_symbol_coder_n3):
        """Single-symbol message (always padded for n > 1) round-trips correctly."""
        assert list(dyadic_coder_n2.decode(dyadic_coder_n2.encode(["a"]))) == ["a"]
        assert list(two_symbol_coder_n3.decode(two_symbol_coder_n3.encode(["b"]))) == [
            "b"
        ]

    def test_roundtrip_length_one_mod_n(self, dyadic_coder_n2):
        """len ≡ 1 (mod n): last n-gram has n-1 padding symbols."""
        message = [
            "a",
            "b",
            "c",
        ]  # len=3, n=2 → last ngram ("c",) padded to ("c", None)
        assert list(dyadic_coder_n2.decode(dyadic_coder_n2.encode(message))) == message

    def test_roundtrip_length_n_minus_1_mod_n(self, two_symbol_coder_n3):
        """len ≡ n-1 (mod n): last n-gram has 1 padding symbol."""
        message = [
            "a",
            "b",
            "a",
            "b",
        ]  # len=4, n=3 → last ngram ("a","b") padded with 1 None
        assert (
            list(two_symbol_coder_n3.decode(two_symbol_coder_n3.encode(message)))
            == message
        )

    def test_roundtrip_various_lengths(self, asymmetric_coder_n2):
        """Roundtrip is correct for every message length from 1 to 7."""
        base = ["a", "b", "c", "a", "a", "b", "c"]
        for length in range(1, len(base) + 1):
            msg = base[:length]
            assert (
                list(asymmetric_coder_n2.decode(asymmetric_coder_n2.encode(msg))) == msg
            )

    def test_roundtrip_long_message_approximates_rate(self, dyadic_coder_n2):
        """Encoded bits per symbol of a long message matches expected code length."""
        message = ["a"] * 500 + ["b"] * 250 + ["c"] * 125 + ["d"] * 125
        encoded = dyadic_coder_n2.encode(message)
        actual_rate = len(encoded) / len(message)
        expected_rate = dyadic_coder_n2.expected_code_length_per_symbol
        assert actual_rate == pytest.approx(expected_rate, rel=0.05)

    # ------------------------------------------------------------------
    # Padding implementation details
    # ------------------------------------------------------------------

    def test_padded_ngrams_in_internal_code_table(self):
        """Internal Huffman code table contains n-gram keys with None padding."""
        coder = HuffmanNGramBinaryCoder({"a": 0.6, "b": 0.4}, n=2)
        padded_keys = [k for k in coder._huffman_coder.code_table if None in k]
        # For n=2, |Σ|=2: 2^1 = 2 padded n-grams: ("a", None) and ("b", None)
        assert len(padded_keys) == 2

    def test_padded_ngrams_have_only_trailing_nones(self):
        """Padding appears only as a suffix — never in the interior of an n-gram key."""
        coder = HuffmanNGramBinaryCoder({"a": 0.6, "b": 0.4}, n=3)
        for key in coder._huffman_coder.code_table:
            if None in key:
                first_none = key.index(None)
                assert all(
                    s is None for s in key[first_none:]
                ), f"Non-trailing None in n-gram key {key}"

    def test_different_length_messages_decode_independently(self, dyadic_coder_n2):
        """Messages with the same prefix but different lengths decode independently."""
        msg4 = ["a", "b", "c", "d"]
        msg3 = ["a", "b", "c"]
        assert list(dyadic_coder_n2.decode(dyadic_coder_n2.encode(msg4))) == msg4
        assert list(dyadic_coder_n2.decode(dyadic_coder_n2.encode(msg3))) == msg3

    # ------------------------------------------------------------------
    # Efficiency bounds (white-box via _huffman_coder)
    # ------------------------------------------------------------------

    def test_per_symbol_length_at_least_entropy(
        self, dyadic_coder_n2, asymmetric_coder_n2
    ):
        """Per-symbol expected code length >= source entropy (can't compress below H)."""
        cases = [
            (dyadic_coder_n2, {"a": 0.5, "b": 0.25, "c": 0.125, "d": 0.125}, 2),
            (asymmetric_coder_n2, {"a": 0.7, "b": 0.2, "c": 0.1}, 2),
        ]
        for coder, probs, n in cases:
            h = _entropy(probs)
            l_per_sym = coder.expected_code_length_per_symbol
            assert l_per_sym >= h - 1e-6, f"L_n/n={l_per_sym:.6f} < H(X)={h:.6f}"

    def test_per_symbol_length_below_entropy_plus_one_over_n(
        self, dyadic_coder_n2, asymmetric_coder_n2
    ):
        """Per-symbol expected code length < H(X) + 1/n (Huffman n-gram bound)."""
        cases = [
            (dyadic_coder_n2, {"a": 0.5, "b": 0.25, "c": 0.125, "d": 0.125}, 2),
            (asymmetric_coder_n2, {"a": 0.7, "b": 0.2, "c": 0.1}, 2),
        ]
        for coder, probs, n in cases:
            h = _entropy(probs)
            l_per_sym = coder.expected_code_length_per_symbol
            assert (
                l_per_sym < h + 1.0 / n + 1e-6
            ), f"L_n/n={l_per_sym:.6f} >= H(X)+1/n={h + 1 / n:.6f}"

    def test_ngram_more_efficient_than_single_symbol(self):
        """n-gram coding has lower or equal per-symbol redundancy than single-symbol coding."""
        probs = OrderedDict([("a", 0.7), ("b", 0.2), ("c", 0.1)])
        n = 2
        single = HuffmanBinaryCoder(probs)
        ngram = HuffmanNGramBinaryCoder(probs, n=n)
        l_single = single.expected_code_length
        l_ngram_per_sym = ngram.expected_code_length_per_symbol
        assert (
            l_ngram_per_sym <= l_single + 1e-6
        ), f"n-gram L/n={l_ngram_per_sym:.4f} > single-symbol L={l_single:.4f}"

    def test_dyadic_achieves_near_entropy_with_n2(self, dyadic_coder_n2):
        """For dyadic source, n=2 n-gram Huffman achieves per-symbol length very close to entropy.

        Exact equality is not guaranteed because padded n-grams slightly perturb
        the normalized probabilities. The per-symbol length should be within 0.01
        bits of H(X) — well within the theoretical 1/n = 0.5 bound.
        """
        probs = {"a": 0.5, "b": 0.25, "c": 0.125, "d": 0.125}
        h = _entropy(probs)
        l_per_sym = dyadic_coder_n2.expected_code_length_per_symbol
        assert l_per_sym == pytest.approx(h, abs=0.01)

    def test_per_symbol_redundancy_regression_uniform_binary_n6(self):
        """Per-symbol redundancy stays non-negative for a binary uniform source."""
        coder = HuffmanNGramBinaryCoder({"a": 0.5, "b": 0.5}, n=6)
        redundancy = (
            coder.expected_code_length_per_symbol - coder.source_entropy_per_symbol
        )
        assert redundancy >= -1e-9
