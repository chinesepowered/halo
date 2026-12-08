#!/usr/bin/env python
"""Inkling 2's attention-residual kernels under Triton's interpreter, in a fresh process: the output and the gradients
toward the block states and the partial state match the eager residual, over an empty stack, fp32 and bf16 states
beside fp32 and bf16 partials, one to four queries and a sliced stack."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "ATTENTION_RESIDUAL_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.attention_residual_reference import interpreted_residual_findings
print({_MARKER!r} + "|".join(interpreted_residual_findings()))
"""


def test_the_kernels_match_the_eager_residual():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
