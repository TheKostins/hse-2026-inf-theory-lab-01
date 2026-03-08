"""Tests for ProbabilityModel."""

from collections import OrderedDict

import pytest

from codinglab.encoders.probability_model import ProbabilityModel


class TestProbabilityModel:
    """Tests for ProbabilityModel."""

    def test_accepts_valid_probabilities(self):
        probs = OrderedDict([("a", 0.5), ("b", 0.25), ("c", 0.25)])
        model = ProbabilityModel(probs)
        assert dict(model.probabilities) == probs

    def test_rejects_empty_mapping(self):
        with pytest.raises(ValueError):
            ProbabilityModel({})

    def test_rejects_zero_or_negative_probability(self):
        with pytest.raises(ValueError):
            ProbabilityModel(OrderedDict([("a", 1.0), ("b", 0.0)]))

        with pytest.raises(ValueError):
            ProbabilityModel(OrderedDict([("a", 1.1), ("b", -0.1)]))

    def test_rejects_invalid_sum(self):
        with pytest.raises(ValueError):
            ProbabilityModel(OrderedDict([("a", 0.5), ("b", 0.3)]))

    def test_entropy(self):
        model = ProbabilityModel(
            OrderedDict([("a", 0.5), ("b", 0.25), ("c", 0.125), ("d", 0.125)])
        )
        assert model.entropy == pytest.approx(1.75, abs=1e-9)

    def test_alphabet_preserves_order(self):
        model = ProbabilityModel(OrderedDict([("c", 0.2), ("a", 0.5), ("b", 0.3)]))
        assert model.alphabet == ("c", "a", "b")
