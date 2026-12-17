"""Tests for extract_prompt_text() across pass-through, switch, and enhancer graphs."""
from __future__ import annotations

import pytest

from gate.queue import extract_prompt_text

SYSTEM_PROMPT_TEXT = "# Edit Prompt Enhancer — General (v2, 精简版)\n\nSystem instructions..."


def _qwen_edit_graph(*, sampler_type: str = "CFGGuider", switch: bool = False,
                     on_false_prompt: str = "Make the sky sunset",
                     enhancer_prompt: str = "Make the sky sunset") -> dict:
    return {
        "459:479": {
            "class_type": "PrimitiveStringMultiline",
            "inputs": {"value": SYSTEM_PROMPT_TEXT},
        },
        "459:500": {
            "class_type": "TextGenerateV2",
            "inputs": {
                "system_prompt": ["459:479", 0],
                "prompt": enhancer_prompt,
            },
        },
        "459:484": {
            "class_type": "ComfySwitchNode",
            "inputs": {
                "on_false": on_false_prompt,
                "on_true": ["459:500", 0],
                "switch": switch,
            },
        },
        "459:480": {
            "class_type": "PreviewAny",
            "inputs": {"source": ["459:484", 0]},
        },
        "459:474": {
            "class_type": "TextEncodeQwenImage21",
            "inputs": {
                "prompt": ["459:480", 0],
                "negative_prompt": "",
            },
        },
        "459:507": {
            "class_type": sampler_type,
            "inputs": {
                "positive": ["459:474", 0],
                "negative": ["459:474", 1],
            },
        },
    }


@pytest.mark.parametrize("sampler_type", ["CFGGuider", "KSampler"])
def test_qwen_edit_enhancer_off_extracts_user_prompt(sampler_type: str) -> None:
    graph = _qwen_edit_graph(sampler_type=sampler_type, switch=False)
    assert extract_prompt_text(graph) == "Make the sky sunset"


def test_qwen_edit_enhancer_on_follows_on_true_branch() -> None:
    graph = _qwen_edit_graph(
        switch=True,
        on_false_prompt="raw unused prompt",
        enhancer_prompt="enhanced user instruction",
    )
    result = extract_prompt_text(graph)
    assert result == "enhanced user instruction"
    assert "Edit Prompt Enhancer" not in result


def test_linked_primitive_boolean_with_unresolvable_enhancer_falls_back_to_on_false() -> None:
    graph = {
        "36": {
            "class_type": "PrimitiveStringMultiline",
            "inputs": {"value": SYSTEM_PROMPT_TEXT},
        },
        "34": {
            "class_type": "TextGenerateV2",
            "inputs": {"system_prompt": ["36", 0], "prompt": "ignored"},
        },
        "44": {
            "class_type": "JsonExtractString",
            "inputs": {"json_string": ["34", 0]},
        },
        "43": {
            "class_type": "PrimitiveStringMultiline",
            "inputs": {"value": "Replace the yellow taxi"},
        },
        "61": {
            "class_type": "PrimitiveBoolean",
            "inputs": {"value": True},
        },
        "41": {
            "class_type": "ComfySwitchNode",
            "inputs": {
                "on_false": ["43", 0],
                "on_true": ["44", 0],
                "switch": ["61", 0],
            },
        },
        "37": {
            "class_type": "PreviewAny",
            "inputs": {"source": ["41", 0]},
        },
        "32": {
            "class_type": "MiniMaxH3ImageConditioning",
            "inputs": {"prompt": ["37", 0]},
        },
        "38": {
            "class_type": "KSampler",
            "inputs": {"positive": ["32", 0]},
        },
    }
    assert extract_prompt_text(graph) == "Replace the yellow taxi"


def test_fallback_skips_system_prompt_and_negative_prompt_nodes() -> None:
    graph = {
        "1": {
            "class_type": "PrimitiveStringMultiline",
            "inputs": {"value": SYSTEM_PROMPT_TEXT},
        },
        "2": {
            "class_type": "PrimitiveStringMultiline",
            "inputs": {"value": "blurry, deformed"},
        },
        "3": {
            "class_type": "TextGenerateV2",
            "inputs": {
                "system_prompt": ["1", 0],
                "negative_prompt": ["2", 0],
                "prompt": "A red fox",
            },
        },
    }
    assert extract_prompt_text(graph) == "A red fox"


def test_cycle_in_passthrough_and_switch_does_not_raise() -> None:
    graph = {
        "1": {
            "class_type": "PreviewAny",
            "inputs": {"source": ["2", 0]},
        },
        "2": {
            "class_type": "ComfySwitchNode",
            "inputs": {
                "on_false": ["1", 0],
                "on_true": ["1", 0],
                "switch": False,
            },
        },
        "3": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": ["1", 0]},
        },
        "4": {
            "class_type": "KSampler",
            "inputs": {"positive": ["3", 0]},
        },
    }
    assert extract_prompt_text(graph) == ""
