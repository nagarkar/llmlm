"""The video road: one clip or one lip sync per call on a fal.ai endpoint, against a fake fal."""

from __future__ import annotations

import io
import json
from urllib.response import addinfourl

import pytest

from llmlm import video


class FakeFal:
    """Answers fal's storage, queue and price calls the way fal does, and records each call."""

    def __init__(self, result: dict | None = None, status: str = "COMPLETED", error: str = ""):
        self.calls: list[tuple[str, str, dict, bytes]] = []
        self.result = result or {"video": {"url": "https://cdn.example/out.mp4"}}
        self.status = status
        self.error = error
        self.uploaded: dict[str, bytes] = {}

    def __call__(self, method: str, url: str, headers: dict, body: bytes) -> tuple[int, bytes]:
        self.calls.append((method, url, headers, body))
        if url.startswith(video.FAL_UPLOAD):
            name = json.loads(body)["file_name"]
            return 200, json.dumps(
                {
                    "upload_url": f"https://up.example/{name}",
                    "file_url": f"https://cdn.example/{name}",
                }
            ).encode()
        if url.startswith("https://up.example/"):
            self.uploaded[url.rsplit("/", 1)[1]] = body
            return 200, b""
        if method == "POST" and url.startswith(video.FAL_QUEUE):
            return 200, json.dumps(
                {
                    "request_id": "r1",
                    "status_url": "https://queue.fal.run/x/requests/r1/status",
                    "response_url": "https://queue.fal.run/x/requests/r1",
                }
            ).encode()
        if url.endswith("/status"):
            return 200, json.dumps({"status": self.status}).encode()
        if url == "https://queue.fal.run/x/requests/r1":
            if self.error:
                return 422, json.dumps({"detail": [{"msg": self.error}]}).encode()
            return 200, json.dumps(self.result).encode()
        if url == "https://cdn.example/out.mp4":
            return 200, b"MP4DATA"
        if url.startswith(video.FAL_PRICES):
            return 200, json.dumps(
                {"prices": [{"endpoint_id": "fal-ai/kling", "unit_price": 0.14, "unit": "seconds"}]}
            ).encode()
        raise AssertionError(f"unexpected call {method} {url}")


def test_a_clip_uploads_its_opening_image_and_returns_the_video_bytes():
    fal = FakeFal()
    clip = video.image_to_video(
        "fal/fal-ai/kling",
        "she turns to the mirror",
        b"\x89PNGimage",
        seconds=5,
        key="k",
        http=fal,
        sleep=lambda s: None,
    )
    assert clip == b"MP4DATA"
    assert fal.uploaded == {"opening.png": b"\x89PNGimage"}
    method, url, headers, body = next(
        c for c in fal.calls if c[1] == video.FAL_QUEUE + "fal-ai/kling"
    )
    sent = json.loads(body)
    assert headers["Authorization"] == "Key k"
    assert sent["start_image_url"] == "https://cdn.example/opening.png"
    assert sent["prompt"] == "she turns to the mirror"
    assert sent["duration"] == "5"
    assert sent["generate_audio"] is False


def test_a_lip_sync_uploads_the_video_and_the_sound():
    fal = FakeFal()
    out = video.lipsync(
        "fal/veed/lipsync", b"VIDEO", b"AUDIO", key="k", http=fal, sleep=lambda s: None
    )
    assert out == b"MP4DATA"
    assert fal.uploaded == {"face.mp4": b"VIDEO", "voice.m4a": b"AUDIO"}


def test_a_performance_uploads_the_picture_and_the_voice_and_sends_the_prompt():
    fal = FakeFal()
    out = video.performance(
        "fal/fal-ai/bytedance/omnihuman/v1.5",
        b"\xff\xd8JPEG",
        b"AUDIO",
        prompt="he raps to the camera",
        key="k",
        http=fal,
        sleep=lambda s: None,
    )
    assert out == b"MP4DATA"
    assert fal.uploaded == {"performer.jpg": b"\xff\xd8JPEG", "voice.m4a": b"AUDIO"}
    _, _, _, body = next(
        c for c in fal.calls if c[1] == video.FAL_QUEUE + "fal-ai/bytedance/omnihuman/v1.5"
    )
    sent = json.loads(body)
    assert sent == {
        "image_url": "https://cdn.example/performer.jpg",
        "audio_url": "https://cdn.example/voice.m4a",
        "prompt": "he raps to the camera",
        "resolution": "1080p",
    }


def test_a_safety_answer_is_a_decline_with_fals_reason():
    fal = FakeFal(error="Content flagged by the safety checker")
    with pytest.raises(video.VideoDeclined, match="safety checker"):
        video.image_to_video(
            "fal/fal-ai/kling", "x", b"\x89PNG", seconds=5, key="k", http=fal, sleep=lambda s: None
        )


def test_a_failed_job_is_a_video_error_and_no_key_sends_nothing():
    fal = FakeFal(error="width too small")
    with pytest.raises(video.VideoError, match="width too small") as caught:
        video.image_to_video(
            "fal/fal-ai/kling", "x", b"\x89PNG", seconds=5, key="k", http=fal, sleep=lambda s: None
        )
    assert not isinstance(caught.value, video.VideoDeclined)
    quiet = FakeFal()
    with pytest.raises(video.VideoError, match="FAL_KEY"):
        video.image_to_video("fal/fal-ai/kling", "x", b"", seconds=5, key="", http=quiet)
    assert quiet.calls == []


def test_the_price_comes_from_fal_and_the_ledger_line_carries_the_cost():
    fal = FakeFal()
    assert video.price("fal/fal-ai/kling", key="k", http=fal) == (0.14, "seconds")
    line = video.usage_line("fal/fal-ai/kling", "clip", cost_usd=0.7, stage="clips")
    assert line["cost_usd"] == 0.7 and line["prompt_id"] == "video" and line["stage"] == "clips"


def test_only_fal_models_are_known():
    with pytest.raises(video.VideoError, match="fal/"):
        video.image_to_video("google/veo", "x", b"", seconds=5, key="k", http=FakeFal())


@pytest.mark.parametrize(
    "failure",
    [video.urllib.error.URLError("connection refused"), TimeoutError("timed out")],
)
def test_video_connection_failures_raise_video_error(monkeypatch, failure):
    calls = []

    def fail_open(self, request, timeout):
        calls.append(request.full_url)
        raise failure

    monkeypatch.setattr(video.urllib.request.OpenerDirector, "open", fail_open)
    with pytest.raises(video.VideoError, match="fal.ai request failed") as caught:
        video.image_to_video("fal/fal-ai/kling", "x", b"\x89PNG", seconds=5, key="k")
    assert caught.value.__cause__ is failure
    assert not isinstance(caught.value, video.VideoDeclined)
    assert calls == [f"{video.FAL_UPLOAD}?storage_type=fal-cdn-v3"]


@pytest.mark.parametrize(
    "url, handler, method",
    [
        ("file:///private/video.mp4", "FileHandler", "file_open"),
        ("data:video/mp4;base64,TVA0", "DataHandler", "data_open"),
        ("ftp://example.test/video.mp4", "FTPHandler", "ftp_open"),
        ("custom://example.test/video.mp4", "UnknownHandler", "unknown_open"),
    ],
)
def test_video_transport_rejects_other_protocols_before_opening(monkeypatch, url, handler, method):
    def unexpected_open(*args):
        pytest.fail("unsupported protocol handler was reached")

    monkeypatch.setattr(getattr(video.urllib.request, handler), method, unexpected_open)
    with pytest.raises(video.VideoError, match="HTTP or HTTPS"):
        video._urllib("GET", url, {}, b"")


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_video_transport_preserves_http_requests(monkeypatch, scheme):
    url = f"{scheme}://example.test/video.mp4"

    def open_request(self, request):
        assert request.full_url == url
        assert request.get_method() == "PUT"
        assert request.data == b"upload"
        assert request.get_header("Content-type") == "video/mp4"
        assert request.timeout == 300
        response = addinfourl(io.BytesIO(b"MP4DATA"), {}, url, 200)
        response.msg = "OK"
        return response

    handler = "HTTPSHandler" if scheme == "https" else "HTTPHandler"
    monkeypatch.setattr(getattr(video.urllib.request, handler), f"{scheme}_open", open_request)
    assert video._urllib("PUT", url, {"Content-Type": "video/mp4"}, b"upload") == (
        200,
        b"MP4DATA",
    )


def test_video_transport_rejects_a_redirect_to_ftp(monkeypatch):
    def redirect(self, request):
        response = addinfourl(
            io.BytesIO(b""),
            {"location": "ftp://example.test/video.mp4"},
            request.full_url,
            302,
        )
        response.msg = "Found"
        return response

    def unexpected_ftp(*args):
        pytest.fail("redirect reached the FTP handler")

    monkeypatch.setattr(video.urllib.request.HTTPHandler, "http_open", redirect)
    monkeypatch.setattr(video.urllib.request.FTPHandler, "ftp_open", unexpected_ftp)
    with pytest.raises(video.VideoError, match="HTTP or HTTPS"):
        video._urllib("GET", "http://example.test/start", {}, b"")
