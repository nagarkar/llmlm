"""Images (`src/llmlm/images.py`): one render per call; every failure is one readable sentence."""

import base64
import http.client
import io
import json
import sys
import urllib.error
from types import SimpleNamespace

import pytest

from llmlm import images

PNG = b"\x89PNG\r\n\x1a\nrest"
JPG = b"\xff\xd8\xffrest"


def _gemini_reply(data=PNG):
    body = {
        "candidates": [
            {"content": {"parts": [{"inlineData": {"data": base64.b64encode(data).decode()}}]}}
        ]
    }
    return io.BytesIO(json.dumps(body).encode())


def test_gemini_takes_the_prompt_and_the_input_images_in_order():
    seen = []

    def urlopen(request, timeout):
        seen.append(json.loads(request.data))
        return _gemini_reply()

    out = images.generate_image(
        "gemini/gemini-3.1-flash-lite-image", "draw", images=[PNG, JPG], key="k", urlopen=urlopen
    )
    assert out == PNG
    parts = seen[0]["contents"][0]["parts"]
    assert parts[0] == {"text": "draw"}
    assert [part["inline_data"]["mime_type"] for part in parts[1:]] == ["image/png", "image/jpeg"]


def test_a_gemini_shape_sets_the_aspect_ratio_and_a_pixel_size_is_left_to_gemini():
    seen = []

    def urlopen(request, timeout):
        seen.append(json.loads(request.data))
        return _gemini_reply()

    for size in ("16:9", "1024x1024", ""):
        images.generate_image(
            "gemini/gemini-3.1-flash-lite-image", "draw", size=size, key="k", urlopen=urlopen
        )
    configs = [body["generationConfig"] for body in seen]
    assert configs[0]["imageConfig"] == {"aspectRatio": "16:9"}
    assert "imageConfig" not in configs[1] and "imageConfig" not in configs[2]


def test_a_gemini_timeout_is_tried_once_more_and_a_refusal_is_named():
    calls = []

    def urlopen(request, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError
        return io.BytesIO(json.dumps({"candidates": [{"finishReason": "SAFETY"}]}).encode())

    with pytest.raises(images.ImageError, match="SAFETY"):
        images.generate_image("gemini/x", "draw", key="k", urlopen=urlopen)
    assert len(calls) == 2


def test_an_http_error_is_a_sentence_with_its_code_and_no_key_is_named():
    def urlopen(request, timeout):
        raise urllib.error.HTTPError("u", 429, "busy", {}, io.BytesIO(b"slow down"))

    with pytest.raises(images.ImageError, match=r"429.*slow down"):
        images.generate_image("gemini/x", "draw", key="k", urlopen=urlopen)
    with pytest.raises(images.ImageError, match="GEMINI_API_KEY"):
        images.generate_image("gemini/x", "draw", key="")


@pytest.mark.parametrize("inject_client", [False, True])
def test_openai_with_input_images_uses_the_edits_endpoint(monkeypatch, inject_client):
    sent = {}
    constructed = []

    class Images:
        def edit(self, **kwargs):
            sent.update(kwargs)
            return SimpleNamespace(data=[SimpleNamespace(b64_json=base64.b64encode(PNG).decode())])

    client = SimpleNamespace(images=Images())

    def make_client(**kwargs):
        constructed.append(kwargs)
        return client

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=make_client))
    out = images.generate_image(
        "openai/gpt-image-1",
        "edit",
        images=[PNG, JPG],
        size="1024x1024",
        key="k",
        timeout=37,
        openai_client=client if inject_client else None,
    )
    assert out == PNG and sent["model"] == "gpt-image-1" and len(sent["image"]) == 2
    assert sent["size"] == "1024x1024"
    assert sent["prompt"] == "edit" and sent["n"] == 1
    assert [handle.name for handle in sent["image"]] == ["image-1.png", "image-2.jpg"]
    assert [handle.getvalue() for handle in sent["image"]] == [PNG, JPG]
    assert constructed == ([] if inject_client else [{"api_key": "k", "timeout": 37}])


def test_text_to_image_goes_through_litellm_and_declines_input_images_there():
    def generation(**kwargs):
        assert kwargs["size"] == "1536x1024"
        return {"data": [{"b64_json": base64.b64encode(PNG).decode()}]}

    assert (
        images.generate_image(
            "openai/dall-e-3", "draw", size="1536x1024", image_generation=generation
        )
        == PNG
    )
    with pytest.raises(images.ImageError, match="text-to-image only"):
        images.generate_image("stability/sd", "draw", images=[PNG], key="k")


@pytest.mark.parametrize("response", [{"data": []}, SimpleNamespace(data=[])])
def test_an_empty_text_to_image_result_raises_an_image_error(response):
    calls = []

    def generation(**kwargs):
        calls.append(kwargs)
        return response

    with pytest.raises(
        images.ImageError, match="image model 'openai/dall-e-3' returned no image data"
    ):
        images.generate_image("openai/dall-e-3", "draw", key="test", image_generation=generation)
    assert len(calls) == 1


def test_the_ledger_line_is_a_count_with_no_invented_cost():
    line = images.usage_line("gemini/gemini-3.1-flash-lite-image", "slot-3")
    assert line["tokens_in"] == 0 and line["cost_usd"] is None and line["stage"] == "illustrations"


@pytest.mark.parametrize(
    "failure", [TimeoutError("read timed out"), urllib.error.URLError("read timed out")]
)
def test_exhausted_gemini_retries_raise_an_image_error(failure):
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        raise failure

    with pytest.raises(images.ImageError, match="Gemini image call failed:.*read timed out"):
        images.generate_image(images.DEFAULT_MODEL, "draw", key="test", urlopen=urlopen)
    assert len(calls) == 2


@pytest.mark.parametrize("timeout_first", [False, True])
def test_a_truncated_gemini_response_raises_an_image_error(timeout_first):
    calls = []
    wire = b"HTTP/1.1 200 OK\r\nContent-Length: 20\r\n\r\n{"

    def urlopen(request, timeout):
        calls.append(request)
        if timeout_first and len(calls) == 1:
            raise TimeoutError("read timed out")
        socket = SimpleNamespace(makefile=lambda mode: io.BytesIO(wire))
        response = http.client.HTTPResponse(socket)
        response.begin()
        return response

    with pytest.raises(
        images.ImageError, match="Gemini image call failed:.*incomplete response"
    ) as exc:
        images.generate_image(images.DEFAULT_MODEL, "draw", key="test", urlopen=urlopen)
    assert isinstance(exc.value.__cause__, http.client.IncompleteRead)
    assert exc.value.__cause__.partial == b"{"
    assert len(calls) == (2 if timeout_first else 1)


@pytest.mark.parametrize("timeout_first", [False, True])
@pytest.mark.parametrize("body", [b"", b"<html>Service unavailable</html>"])
def test_invalid_gemini_json_raises_an_image_error(timeout_first, body):
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        if timeout_first and len(calls) == 1:
            raise TimeoutError("read timed out")
        return io.BytesIO(body)

    with pytest.raises(images.ImageError, match="Gemini image call failed:.*not valid JSON") as exc:
        images.generate_image(images.DEFAULT_MODEL, "draw", key="test", urlopen=urlopen)
    assert isinstance(exc.value.__cause__, json.JSONDecodeError)
    assert len(calls) == (2 if timeout_first else 1)
