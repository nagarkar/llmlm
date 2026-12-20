"""Image prices (`src/llmlm/image_prices.py`): the vendors' printed figures, and None, not a
guess, for what the table does not price."""

import pytest

from llmlm import image_prices as p


@pytest.mark.parametrize(
    ("size", "quality", "usd"),
    [
        ("1024x1536", "high", 0.165),
        ("1024x1536", "medium", 0.041),
        ("1024x1536", "low", 0.005),
        ("1024x1024", "high", 0.211),
        ("1024x1024", "medium", 0.053),
        ("1024x1024", "low", 0.006),
    ],
)
def test_gpt_image_2_matches_the_printed_per_image_prices(size, quality, usd):
    assert round(p.price("openai/gpt-image-2", size, quality), 3) == usd


def test_gemini_prices_by_tier():
    assert p.price("gemini/gemini-3-pro-image-preview", "1024x1536") == 0.134
    assert p.price("gemini/gemini-3-pro-image-preview", "4096x4096") == 0.24
    assert p.price("gemini/gemini-3.1-flash-image", "2K") == 0.101
    assert p.price("gemini/gemini-3.1-flash-lite-image", "") == 0.0336
    assert p.price("gemini/gemini-3.1-flash-lite-image", "2048x2048") is None  # not listed


def test_unpriced_renders_are_none():
    assert p.price("gemini/unknown", "1K") is None
    assert p.price("openai/gpt-image-1", "1024x1024", "high") is None
    assert p.price("openai/gpt-image-2", "1000x1000", "high") is None  # not a multiple of 16
    assert p.price("openai/gpt-image-2", "1024x1024", "") is None
    assert p.price("stability/sd", "1024x1024", "high") is None


def test_a_usage_block_prices_what_was_billed():
    usage = {
        "output_tokens": 1000,
        "input_tokens_details": {"text_tokens": 100, "image_tokens": 50},
    }
    assert p.openai_billed_usd(usage) == round((30_000 + 500 + 400) / 1_000_000, 5)
    assert p.openai_billed_usd(None) is None


def test_gemini_ratio_is_the_nearest_accepted_one():
    assert p.gemini_ratio("1600x900") == "16:9"
