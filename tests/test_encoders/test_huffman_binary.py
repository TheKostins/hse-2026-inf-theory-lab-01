# tests/test_encoders/test_huffman_binary.py
"""Tests for the Huffman binary coder module."""

from collections import OrderedDict

import pytest

from codinglab.encoders.__binary_utils import BinaryAlphabet
from codinglab.encoders.huffman_binary_coder import HuffmanBinaryCoder
from codinglab.interfaces import Decoder, Encoder


class TestHuffmanBinaryCoder:
    """Tests for HuffmanBinaryCoder."""

    @pytest.fixture
    def simple_coder(self):
        """Coder with powers-of-two probabilities — Huffman achieves entropy exactly."""
        probs = OrderedDict([("a", 0.5), ("b", 0.25), ("c", 0.125), ("d", 0.125)])
        return HuffmanBinaryCoder(probs)

    @pytest.fixture
    def asymmetric_coder(self):
        """Coder with an asymmetric distribution."""
        probs = OrderedDict(
            [("a", 0.75), ("b", 0.025), ("c", 0.1), ("d", 0.05), ("e", 0.075)]
        )
        return HuffmanBinaryCoder(probs)

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def test_initialization_valid(self, simple_coder):
        """Object is created and code_table has an entry for each symbol."""
        assert simple_coder.code_table is not None
        assert set(simple_coder.code_table.keys()) == {"a", "b", "c", "d"}

    def test_initialization_probability_sum_not_one(self):
        """ValueError when probabilities don't sum to approximately 1.0."""
        probs = OrderedDict([("a", 0.5), ("b", 0.3)])
        with pytest.raises(ValueError):
            HuffmanBinaryCoder(probs)

    def test_initialization_non_positive_probability(self):
        """ValueError for zero or negative probability."""
        probs = OrderedDict([("a", 1.0), ("b", 0.0)])
        with pytest.raises(ValueError):
            HuffmanBinaryCoder(probs)

        probs_neg = OrderedDict([("a", 1.1), ("b", -0.1)])
        with pytest.raises(ValueError):
            HuffmanBinaryCoder(probs_neg)

    def test_initialization_single_symbol(self):
        """Single-symbol edge case works without error."""
        probs = OrderedDict([("a", 1.0)])
        coder = HuffmanBinaryCoder(probs)
        assert coder.code_table is not None
        assert "a" in coder.code_table

    def test_initialization_two_symbols(self):
        """Two-symbol case: each symbol gets a single-bit codeword."""
        probs = OrderedDict([("a", 0.7), ("b", 0.3)])
        coder = HuffmanBinaryCoder(probs)
        lengths = {sym: len(cw) for sym, cw in coder.code_table.items()}
        assert lengths["a"] == 1
        assert lengths["b"] == 1

    # ------------------------------------------------------------------
    # Protocol compliance
    # ------------------------------------------------------------------

    def test_implements_encoder_protocol(self, simple_coder):
        """Instance satisfies the Encoder protocol."""
        assert isinstance(simple_coder, Encoder)

    def test_implements_decoder_protocol(self, simple_coder):
        """Instance satisfies the Decoder protocol."""
        assert isinstance(simple_coder, Decoder)

    # ------------------------------------------------------------------
    # Code table structure
    # ------------------------------------------------------------------

    def test_code_table_uses_binary_alphabet(self, simple_coder, asymmetric_coder):
        """Every channel symbol in every codeword is a BinaryAlphabet member."""
        for coder in (simple_coder, asymmetric_coder):
            for codeword in coder.code_table.values():
                for symbol in codeword:
                    assert symbol in (BinaryAlphabet.zero, BinaryAlphabet.one)

    def test_code_table_covers_all_symbols(self, simple_coder, asymmetric_coder):
        """code_table has exactly one entry per source symbol."""
        assert set(simple_coder.code_table.keys()) == {"a", "b", "c", "d"}
        assert set(asymmetric_coder.code_table.keys()) == {"a", "b", "c", "d", "e"}

    def test_codewords_non_empty(self, simple_coder, asymmetric_coder):
        """Every codeword has at least one symbol."""
        for coder in (simple_coder, asymmetric_coder):
            for codeword in coder.code_table.values():
                assert len(codeword) >= 1

    # ------------------------------------------------------------------
    # Huffman correctness: prefix-free property
    # ------------------------------------------------------------------

    def test_prefix_free_property(self, simple_coder, asymmetric_coder):
        """No codeword is a prefix of another (the defining property of prefix codes)."""
        for coder in (simple_coder, asymmetric_coder):
            codewords = [tuple(cw) for cw in coder.code_table.values()]
            for i, cw_a in enumerate(codewords):
                for j, cw_b in enumerate(codewords):
                    if i == j:
                        continue
                    shorter, longer = (
                        (cw_a, cw_b) if len(cw_a) <= len(cw_b) else (cw_b, cw_a)
                    )
                    assert (
                        longer[: len(shorter)] != shorter
                    ), f"{shorter} is a prefix of {longer}"

    # ------------------------------------------------------------------
    # Huffman correctness: optimality
    # ------------------------------------------------------------------

    def test_expected_length_bounds(self, simple_coder, asymmetric_coder):
        """Expected code length satisfies H(X) <= L < H(X) + 1 (Huffman optimality bound)."""
        for coder in (simple_coder, asymmetric_coder):
            h = coder.entropy
            expected_len = coder.expected_code_length
            assert (
                expected_len >= h - 1e-9
            ), f"Expected length {expected_len} < entropy {h}"
            assert (
                expected_len < h + 1.0 + 1e-9
            ), f"Expected length {expected_len} >= entropy + 1 ({h + 1})"

    def test_achieves_entropy_for_dyadic_distribution(self, simple_coder):
        """For powers-of-two probabilities Huffman expected length equals entropy exactly."""
        assert simple_coder.expected_code_length == pytest.approx(
            simple_coder.entropy, abs=1e-9
        )

    def test_higher_probability_shorter_or_equal_codeword(
        self, simple_coder, asymmetric_coder
    ):
        """Symbols with higher probability never get strictly longer codewords."""
        for coder in (simple_coder, asymmetric_coder):
            items = list(coder._probabilities.items())
            table = coder.code_table
            for i, (sym_i, p_i) in enumerate(items):
                for sym_j, p_j in items[i + 1 :]:
                    len_i = len(table[sym_i])
                    len_j = len(table[sym_j])
                    if p_i > p_j:
                        assert len_i <= len_j, (
                            f"p({sym_i})={p_i} > p({sym_j})={p_j} "
                            f"but codeword length {len_i} > {len_j}"
                        )

    def test_code_lengths_for_simple_distribution(self, simple_coder):
        """For (0.5, 0.25, 0.125, 0.125) the optimal lengths are (1, 2, 3, 3)."""
        table = simple_coder.code_table
        expected_lengths = {"a": 1, "b": 2, "c": 3, "d": 3}
        for sym, expected_len in expected_lengths.items():
            assert (
                len(table[sym]) == expected_len
            ), f"symbol={sym!r}: expected length {expected_len}, got {len(table[sym])}"

    def test_huffman_at_least_as_good_as_sfe(self, simple_coder, asymmetric_coder):
        """Huffman expected code length is <= SFE expected code length (Huffman is optimal)."""
        from codinglab.encoders.shannon_fano_elias_binary import (
            ShannonFanoEliasBinaryCoder,
        )

        for probs in [
            OrderedDict([("a", 0.5), ("b", 0.25), ("c", 0.125), ("d", 0.125)]),
            OrderedDict(
                [("a", 0.75), ("b", 0.025), ("c", 0.1), ("d", 0.05), ("e", 0.075)]
            ),
        ]:
            huffman = HuffmanBinaryCoder(probs)
            sfe = ShannonFanoEliasBinaryCoder(probs)
            assert (
                huffman.expected_code_length <= sfe.expected_code_length + 1e-9
            ), f"Huffman L={huffman.expected_code_length} > SFE L={sfe.expected_code_length}"

    # ------------------------------------------------------------------
    # Computed properties
    # ------------------------------------------------------------------

    def test_entropy_simple(self, simple_coder):
        """Entropy for (0.5, 0.25, 0.125, 0.125) is 1.75 bits."""
        assert simple_coder.entropy == pytest.approx(1.75, abs=1e-9)

    def test_expected_code_length_simple(self, simple_coder):
        """Expected code length: 0.5*1 + 0.25*2 + 0.125*3 + 0.125*3 = 1.75."""
        assert simple_coder.expected_code_length == pytest.approx(1.75)

    def test_coding_efficiency_simple(self, simple_coder):
        """Coding efficiency for dyadic distribution is 1.0 (entropy == expected length)."""
        assert simple_coder.coding_efficiency == pytest.approx(1.0, abs=1e-9)

    def test_coding_efficiency_bounds(self, simple_coder, asymmetric_coder):
        """Coding efficiency is in (0, 1] for any valid coder."""
        for coder in (simple_coder, asymmetric_coder):
            assert 0 < coder.coding_efficiency <= 1.0 + 1e-9

    # ------------------------------------------------------------------
    # Encode / decode
    # ------------------------------------------------------------------

    def test_encode_produces_binary_symbols(self, simple_coder):
        """Encoding produces only BinaryAlphabet symbols."""
        result = simple_coder.encode(["a", "b", "c"])
        for sym in result:
            assert sym in (BinaryAlphabet.zero, BinaryAlphabet.one)

    def test_encode_decode_roundtrip(self, simple_coder, asymmetric_coder):
        """Encode then decode returns the original sequence."""
        for coder, message in [
            (simple_coder, ["a", "b", "c", "d", "a"]),
            (asymmetric_coder, ["a", "b", "c", "d", "e"]),
        ]:
            encoded = coder.encode(message)
            decoded = coder.decode(encoded)
            assert list(decoded) == message

    def test_encode_empty_message(self, simple_coder):
        """encode([]) returns an empty sequence."""
        assert list(simple_coder.encode([])) == []

    def test_decode_empty_sequence(self, simple_coder):
        """decode([]) returns an empty sequence."""
        assert list(simple_coder.decode([])) == []

    def test_encode_unknown_symbol(self, simple_coder):
        """ValueError is raised when encoding a symbol not in the alphabet."""
        with pytest.raises(ValueError):
            simple_coder.encode(["z"])

    def test_encode_length_matches_expected(self, simple_coder):
        """Encoded length of a long message approximates expected_code_length per symbol."""
        message = ["a"] * 500 + ["b"] * 250 + ["c"] * 125 + ["d"] * 125
        encoded = simple_coder.encode(message)
        actual_rate = len(encoded) / len(message)
        assert actual_rate == pytest.approx(simple_coder.expected_code_length, rel=0.05)
