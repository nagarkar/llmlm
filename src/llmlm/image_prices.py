"""Image prices: what one rendered image costs, in US dollars, from the vendors' own pages.

`price(model, size, quality)` is the dollar figure of one image on a litellm-style model string
(`gemini/...`, `openai/...`), or None when the table does not price it: a model missing from
the table, a Gemini tier the vendor lists no price for, an OpenAI render with no quality or no
`WxH` size. None is "cost unknown", never a guess. `codex/*` renders bill the owner's ChatGPT
subscription, not a meter, and are priced by `llmlm.images.usage_line`, not here.

Gemini (`GEMINI_PRICES`) prices per image by output tier: "1K" up to 1024 px on the long side,
"2K" up to 2048, "4K" beyond. gemini-3-pro-image-preview and gemini-2.5-flash-image were verified
2026-10-21 at ai.google.dev/pricing (copied from publishinglm's cover providers);
gemini-3-pro-image, gemini-3.1-flash-image and gemini-3.1-flash-lite-image were verified
2026-12-19 at aistudio.google.com/docs/pricing (Standard tier, paid; the lite model lists only
a 1K price, $0.0336).

OpenAI (`OPENAI_MODELS`, verified 2026-12-17, copied from publishinglm's cover providers) bills
its image models by tokens, so the price of an image is its output tokens times the rate:
- The rates, the same for gpt-image-2, 2.5 and 2.6 (developers.openai.com/api/docs/pricing):
  $30 per million image output tokens, $5 per million text input tokens, $8 per million image
  input tokens.
- The output tokens of one image (`openai_output_tokens`) follow the cost calculator on
  developers.openai.com/api/docs/guides/image-generation, copied from the calculator's script as
  served that day; it reproduces the page's printed per-image prices for gpt-image-2
  (1024x1536: high $0.165, medium $0.041, low $0.005; 1024x1024: high $0.211, medium $0.053,
  low $0.006). For 2.5 and 2.6 the page prints no per-image price, so those rest on the
  calculator alone.
- The estimate leaves out the prompt's text and image input tokens. A reply's `usage` block,
  when the caller has one, gives the billed figure: `openai_billed_usd`.
- gpt-image-1 was shut down on 2026-10-23 (same guide) and is not priced.

Never imports: llm, images, prices, usage.

Terms:
- **tier**: Gemini's output size class, 1K, 2K or 4K.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

# Gemini model -> price per image by tier. A tier missing from a row is not priced.
GEMINI_PRICES: dict[str, dict[str, float]] = {
    "gemini-3-pro-image-preview": {"1K": 0.134, "2K": 0.134, "4K": 0.24},
    "gemini-3-pro-image": {"1K": 0.134, "2K": 0.134, "4K": 0.24},
    "gemini-3.1-flash-image": {"1K": 0.067, "2K": 0.101, "4K": 0.151},
    "gemini-3.1-flash-lite-image": {"1K": 0.0336},
    "gemini-2.5-flash-image": {"1K": 0.039, "2K": 0.039, "4K": 0.039},
}

# OpenAI model -> the pricing family its output tokens follow. Dated snapshots bill as their
# family does.
OPENAI_MODELS: dict[str, str] = {
    "gpt-image-2.6-sunburst": "gpt-image-2.6",
    "gpt-image-2.6-flare": "gpt-image-2.6",
    "gpt-image-2.5-sunburst": "gpt-image-2.5",
    "gpt-image-2.5-sunburst-2026-09-08": "gpt-image-2.5",
    "gpt-image-2.5-flare": "gpt-image-2.5",
    "gpt-image-2.5-flare-2026-09-08": "gpt-image-2.5",
    "gpt-image-2": "gpt-image-2",
}
# Family -> quality -> the token grid's long edge, from the calculator.
_GRID_25 = {"low": 16, "medium": 24, "high": 48, "xhigh": 64, "max": 96}
OPENAI_GRID: dict[str, dict[str, int]] = {
    "gpt-image-2": {"low": 16, "medium": 48, "high": 96},
    "gpt-image-2.5": _GRID_25,
    "gpt-image-2.6": _GRID_25,
}
# gpt-image-2.6 multiplies the token count by this at each quality (the calculator again).
OPENAI_26_FACTOR = {"low": 4.2, "medium": 3.3, "high": 1.0, "xhigh": 1.0, "max": 1.0}
# US dollars per million tokens.
OPENAI_IMAGE_OUTPUT_RATE = 30.0
OPENAI_TEXT_INPUT_RATE = 5.0
OPENAI_IMAGE_INPUT_RATE = 8.0
# The size rules of these models: edges in multiples of 16 up to 3840, at most 3:1, and a pixel
# budget.
OPENAI_EDGE_STEP = 16
OPENAI_MAX_EDGE = 3840
OPENAI_MAX_RATIO = 3
OPENAI_MIN_PIXELS = 655_360
OPENAI_MAX_PIXELS = 8_294_400

# Gemini renders by aspect ratio, not pixel size: the ratios its image models accept.
GEMINI_RATIOS = ("1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9")


def parse_size(size: str) -> tuple[int, int]:
    width, sep, height = size.partition("x")
    if not sep or not width.isdigit() or not height.isdigit() or not int(width) or not int(height):
        raise ValueError(f"size must be WxH in pixels, not {size!r}")
    return int(width), int(height)


def gemini_tier(size: str) -> str:
    """The tier of `size`: a tier name passes through; `WxH` goes by its long edge; a shape
    such as '16:9' or '' is Gemini's default, 1K."""
    if size in ("1K", "2K", "4K"):
        return size
    if not size or re.fullmatch(r"\d+:\d+", size):
        return "1K"
    longest = max(parse_size(size))
    return "1K" if longest <= 1024 else "2K" if longest <= 2048 else "4K"


def gemini_ratio(size: str) -> str:
    """The accepted aspect ratio nearest to `size` (`WxH`)."""
    width, height = parse_size(size)
    wanted = width / height

    def distance(ratio: str) -> float:
        a, b = ratio.split(":")
        return abs(int(a) / int(b) - wanted)

    return min(GEMINI_RATIOS, key=distance)


def openai_output_tokens(model: str, quality: str, size: str) -> int:
    """The image output tokens one image at `size` and `quality` bills, by OpenAI's cost
    calculator. `model` is bare (no `openai/`). An unpriced model or quality, or a size outside
    the model's rules, is a ValueError."""
    family = OPENAI_MODELS.get(model)
    if family is None:
        raise ValueError(
            f"openai model {model!r} has no price in src/llmlm/image_prices.py OPENAI_MODELS "
            f"(priced: {', '.join(OPENAI_MODELS)}); add the vendor's price with its date"
        )
    grid = OPENAI_GRID[family]
    if quality not in grid:
        raise ValueError(
            f"{model} has no price at quality {quality!r}; it renders at {', '.join(grid)}"
        )
    width, height = parse_size(size)
    long_edge, short_edge = max(width, height), min(width, height)
    pixels = width * height
    if (
        width % OPENAI_EDGE_STEP
        or height % OPENAI_EDGE_STEP
        or long_edge > OPENAI_MAX_EDGE
        or long_edge > OPENAI_MAX_RATIO * short_edge
        or not OPENAI_MIN_PIXELS <= pixels <= OPENAI_MAX_PIXELS
    ):
        raise ValueError(
            f"{model} renders sizes with both edges a multiple of {OPENAI_EDGE_STEP}, no edge "
            f"over {OPENAI_MAX_EDGE}, no more than {OPENAI_MAX_RATIO}:1, and {OPENAI_MIN_PIXELS} "
            f"to {OPENAI_MAX_PIXELS} pixels; size {size} is not one"
        )
    long_cells = grid[quality]
    # The short edge of the grid, rounded to the nearest cell (a half goes to the even one).
    short_cells = round(Fraction(long_cells * short_edge, long_edge))
    tokens = math.ceil(Fraction(long_cells * short_cells * (2_000_000 + pixels), 4_000_000))
    if family == "gpt-image-2.6":
        tokens = math.ceil(tokens * OPENAI_26_FACTOR[quality])  # floats, as the calculator
    return tokens


def openai_price(model: str, quality: str, size: str) -> float:
    """The estimate of one image: its output tokens at the output rate. ValueError when
    unpriced (see `openai_output_tokens`)."""
    tokens = openai_output_tokens(model, quality, size)
    return round(tokens * OPENAI_IMAGE_OUTPUT_RATE / 1_000_000, 5)


def openai_billed_usd(usage: object) -> float | None:
    """What a reply's `usage` block bills, in US dollars: text and image input tokens and the
    output tokens, each at its rate. None when the reply carries no usable block (the field is
    optional), so the caller keeps its estimate."""
    if not isinstance(usage, dict):
        return None
    output = usage.get("output_tokens")
    if isinstance(output, bool) or not isinstance(output, int) or output <= 0:
        return None
    details = usage.get("input_tokens_details")
    details = details if isinstance(details, dict) else {}

    def count(value: object) -> int:
        return value if isinstance(value, int) and not isinstance(value, bool) else 0

    image_in = count(details.get("image_tokens"))
    text_in = count(details.get("text_tokens"))
    if not details:
        text_in = count(usage.get("input_tokens"))
    usd = (
        output * OPENAI_IMAGE_OUTPUT_RATE
        + text_in * OPENAI_TEXT_INPUT_RATE
        + image_in * OPENAI_IMAGE_INPUT_RATE
    ) / 1_000_000
    return round(usd, 5)


def price(model: str, size: str = "", quality: str = "") -> float | None:
    """One image on `model` (`gemini/...` or `openai/...`) at `size` and `quality`, in US
    dollars; None when the table does not price it."""
    vendor, _, name = model.partition("/")
    try:
        if vendor == "gemini":
            return GEMINI_PRICES.get(name, {}).get(gemini_tier(size))
        if vendor == "openai" and size and quality:
            return openai_price(name, quality, size)
    except ValueError:
        return None
    return None
