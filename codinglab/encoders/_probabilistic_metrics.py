"""
Shared helpers for probabilistic prefix-coder metrics.
"""

from typing import Mapping, Optional, Sequence

from codinglab.types import ChannelChar, SourceChar


def expected_code_length(
    probabilities: Mapping[SourceChar, float],
    code_table: Optional[Mapping[SourceChar, Sequence[ChannelChar]]],
) -> float:
    """Expected code length weighted by source probabilities."""
    if not code_table:
        return 0.0

    total = 0.0
    for sym, prob in probabilities.items():
        total += prob * len(code_table[sym])
    return total


def coding_efficiency(entropy: float, expected_length: float) -> float:
    """Ratio of source entropy to expected code length."""
    if expected_length == 0:
        return 0.0
    return entropy / expected_length
