"""Long prompts must be stored whole so the archive Copy button gets all of it."""

from gate.queue import extract_prompt_text

LONG_PROMPT = ("a red fox in the snow, " * 70).strip()


def test_linked_positive_prompt_is_not_truncated():
    graph = {
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": LONG_PROMPT}},
        "2": {"class_type": "KSampler", "inputs": {"positive": ["1", 0]}},
    }
    assert len(LONG_PROMPT) > 1000
    assert extract_prompt_text(graph) == LONG_PROMPT


def test_fallback_prompt_is_not_truncated():
    graph = {"1": {"class_type": "CLIPTextEncode", "inputs": {"text": LONG_PROMPT}}}
    assert extract_prompt_text(graph) == LONG_PROMPT
