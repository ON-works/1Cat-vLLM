# SPDX-License-Identifier: Apache-2.0
"""Regression test for Inkling-2 reasoning_ended() when speculative decoding
commits a final text/tool segment + trailing <|content_model_end_sampling|> (EOS)
in a single step."""

from __future__ import annotations

from vllm.models.inkling2.parsing import (
    END_SAMPLING_ID,
    MESSAGE_MODEL_ID,
    THINKING_ID,
    reasoning_ended,
)

TEXT_ID = 200004
END_MSG_ID = 200010
USER_MSG_ID = 200000


def test_reasoning_ended_single_burst_with_trailing_eos() -> None:
    # Single-step DSpark burst: <|message_model|><|content_text|>551<|end_message|><EOS>
    ids = [MESSAGE_MODEL_ID, TEXT_ID, 93477, END_MSG_ID, END_SAMPLING_ID]
    assert reasoning_ended(ids) is True


def test_reasoning_ended_ignores_prior_turns_in_prompt() -> None:
    # Prior assistant turn ended with EOS, new user turn, new model turn thinking
    prompt_ids = [
        USER_MSG_ID, 100, END_MSG_ID,
        MESSAGE_MODEL_ID, TEXT_ID, 200, END_MSG_ID, END_SAMPLING_ID,
        USER_MSG_ID, 300, END_MSG_ID,
        MESSAGE_MODEL_ID, THINKING_ID,
    ]
    assert reasoning_ended(prompt_ids) is False


def test_reasoning_ended_thinking_only_with_eos() -> None:
    ids = [MESSAGE_MODEL_ID, THINKING_ID, 123, END_MSG_ID, END_SAMPLING_ID]
    assert reasoning_ended(ids) is False
