# tests/test_encoders/test_shannon_binary.py
"""Tests for the Shannon binary encoder module."""

import math
from collections import OrderedDict

import pytest

from codinglab.encoders.binary_utils import BinaryAlphabet
from codinglab.encoders.shannon_binary import ShannonBinaryEncoder
from codinglab.interfaces import Decoder, Encoder


class TestShannonBinaryEncoder:
    """Tests for ShannonBinaryEncoder."""

    @pytest.fixture
    def simple_coder(self):
        """Coder with clean powers-of-two probabilities for exact assertions."""
        probs = OrderedDict([("a", 0.5), ("b", 0.25), ("c", 0.125), ("d", 0.125)])
        return ShannonBinaryEncoder(probs)

    @pytest.fixture
    def uniform_coder(self):
        """Coder with a second valid distribution for roundtrip tests."""
        probs = OrderedDict([("a", 0.4), ("b", 0.3), ("c", 0.2), ("d", 0.1)])
        return ShannonBinaryEncoder(probs)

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
            ShannonBinaryEncoder(probs)

    def test_initialization_non_positive_probability(self):
        """ValueError for zero or negative probability."""
        probs = OrderedDict([("a", 1.0), ("b", 0.0)])
        with pytest.raises(ValueError):
            ShannonBinaryEncoder(probs)

        probs_neg = OrderedDict([("a", 1.1), ("b", -0.1)])
        with pytest.raises(ValueError):
            ShannonBinaryEncoder(probs_neg)

    def test_initialization_single_symbol(self):
        """Single-symbol edge case works without error."""
        probs = OrderedDict([("a", 1.0)])
        coder = ShannonBinaryEncoder(probs)
        assert coder.code_table is not None
        assert "a" in coder.code_table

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
    # BinaryAlphabet / code table structure
    # ------------------------------------------------------------------

    def test_code_table_uses_binary_alphabet(self, simple_coder, uniform_coder):
        """Every channel symbol in every codeword is a BinaryAlphabet member."""
        for coder in (simple_coder, uniform_coder):
            for codeword in coder.code_table.values():
                for symbol in codeword:
                    assert symbol in (BinaryAlphabet.zero, BinaryAlphabet.one)

    def test_code_table_covers_all_symbols(self, simple_coder, uniform_coder):
        """code_table has exactly one entry per source symbol."""
        assert set(simple_coder.code_table.keys()) == {"a", "b", "c", "d"}
        assert set(uniform_coder.code_table.keys()) == {"a", "b", "c", "d"}

    # ------------------------------------------------------------------
    # Shannon algorithm correctness
    # ------------------------------------------------------------------

    def test_code_lengths_match_formula(self, simple_coder, uniform_coder):
        """For each symbol, len(codeword) == ceil(-log2(p)) + 1."""
        for coder, probs in [
            (
                simple_coder,
                OrderedDict([("a", 0.5), ("b", 0.25), ("c", 0.125), ("d", 0.125)]),
            ),
            (
                uniform_coder,
                OrderedDict([("a", 0.4), ("b", 0.3), ("c", 0.2), ("d", 0.1)]),
            ),
        ]:
            for symbol, p in probs.items():
                expected_len = math.ceil(-math.log2(p)) + 1
                actual_len = len(coder.code_table[symbol])
                assert actual_len == expected_len, (
                    f"symbol={symbol!r} p={p}: expected length {expected_len}, got {actual_len}"
                )

    def test_known_code_table_simple(self, simple_coder):
        """Exact codewords for the simple powers-of-two distribution.

        Shannon uses F(x) = cumulative probability (not shifted by p(x)/2 as in SFE).
        F(a)=0.0→'00', F(b)=0.5→'100', F(c)=0.75→'1100', F(d)=0.875→'1110'.
        """
        table = simple_coder.code_table
        assert list(table["a"]) == ["0", "0"]
        assert list(table["b"]) == ["1", "0", "0"]
        assert list(table["c"]) == ["1", "1", "0", "0"]
        assert list(table["d"]) == ["1", "1", "1", "0"]

    def test_codewords_differ_from_sfe(self, simple_coder):
        """Shannon codewords use plain cumulative F(x), not the SFE midpoint F̄(x)."""
        from codinglab.encoders.shannon_fano_elias_binary import (
            ShannonFanoEliasBinaryCoder,
        )

        probs = OrderedDict([("a", 0.5), ("b", 0.25), ("c", 0.125), ("d", 0.125)])
        sfe = ShannonFanoEliasBinaryCoder(probs)

        for sym in probs:
            assert list(simple_coder.code_table[sym]) != list(sfe.code_table[sym]), (
                f"Shannon and SFE codewords should differ for symbol {sym!r}"
            )

    def test_prefix_free_property(self, simple_coder, uniform_coder):
        """No codeword is a prefix of another."""
        for coder in (simple_coder, uniform_coder):
            codewords = [tuple(cw) for cw in coder.code_table.values()]
            for i, cw_a in enumerate(codewords):
                for j, cw_b in enumerate(codewords):
                    if i == j:
                        continue
                    shorter, longer = (
                        (cw_a, cw_b) if len(cw_a) <= len(cw_b) else (cw_b, cw_a)
                    )
                    assert longer[: len(shorter)] != shorter, (
                        f"{shorter} is a prefix of {longer}"
                    )

    # ------------------------------------------------------------------
    # Computed properties
    # ------------------------------------------------------------------

    def test_entropy(self, simple_coder):
        """Entropy for simple_coder is approximately 1.75 bits."""
        assert abs(simple_coder.entropy - 1.75) < 1e-9

    def test_expected_code_length(self, simple_coder):
        """Expected code length for simple_coder: 0.5*2 + 0.25*3 + 0.125*4 + 0.125*4 = 2.75."""
        assert simple_coder.expected_code_length == pytest.approx(2.75)

    def test_coding_efficiency(self, simple_coder):
        """Coding efficiency for simple_coder is entropy / expected_code_length."""
        expected = 1.75 / 2.75
        assert abs(simple_coder.coding_efficiency - expected) < 1e-9

    def test_coding_efficiency_bounds(self, simple_coder, uniform_coder):
        """Coding efficiency is in (0, 1] for any valid coder."""
        for coder in (simple_coder, uniform_coder):
            assert 0 < coder.coding_efficiency <= 1.0

    # ------------------------------------------------------------------
    # Encode / decode
    # ------------------------------------------------------------------

    def test_encode_basic(self, simple_coder):
        """Encoding a known sequence produces the expected BinaryAlphabet list."""
        # a → "00", b → "100"
        result = simple_coder.encode(["a", "b"])
        assert result == ["0", "0", "1", "0", "0"]
        for sym in result:
            assert sym in (BinaryAlphabet.zero, BinaryAlphabet.one)

    def test_decode_basic(self, simple_coder):
        """Decoding the encoded sequence from test_encode_basic returns original symbols."""
        decoded = simple_coder.decode(["0", "0", "1", "0", "0"])
        assert list(decoded) == ["a", "b"]

    def test_encode_decode_roundtrip(self, simple_coder, uniform_coder):
        """Encode then decode returns the original sequence for both fixtures."""
        for coder, message in [
            (simple_coder, ["a", "b", "c", "d", "a"]),
            (uniform_coder, ["a", "b", "c", "d"]),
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
