"""Video: one clip from an opening image, one lip sync, or one performance, per call on a
fal.ai endpoint.

A video model is named `fal/<endpoint id>`, for example
`fal/fal-ai/kling-video/v3/pro/image-to-video` or `fal/veed/lipsync`. Each input file (the
opening image, the video and the sound of a lip sync)
is uploaded to fal's storage first and passed by its link, because a clip's video is too large
to send inline. The job goes through fal's queue: submitted, its status read until it is done,
its result fetched, and the video at the result's link downloaded. Every failure is a
`VideoError` with a readable sentence; an answer from fal's safety or content checks is a
`VideoDeclined`, which keeps fal's words, so the caller can record it and send nothing more.

The price comes from fal itself (`price`: the endpoint's unit price and unit), so a caller can
say what a call costs before it spends; a clip's ledger line (`usage_line`) carries that cost,
unlike an image's, whose vendors publish none.

Never imports: usage, estimate, prices, cast, picker. The key follows the model's vendor prefix
(`llm.vendor_key_env`: `fal` is `FAL_KEY`).

Terms:
- **clip**: one generated video, opening on a given image, of a whole number of seconds.
- **lip sync**: a video whose speaker's mouth is redrawn to follow a given sound.
- **performance**: a video made from one picture of a person and a voice, the person singing
  or speaking it with face, mouth and body (for example `fal/fal-ai/bytedance/omnihuman/v1.5`).
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable

FAL_QUEUE = "https://queue.fal.run/"
FAL_UPLOAD = "https://rest.alpha.fal.ai/storage/upload/initiate"
FAL_PRICES = "https://api.fal.ai/v1/models/pricing"
STAGE = "video"
POLL_SECONDS = 5.0
WAIT_SECONDS = 20 * 60
# Words by which fal says its checks will not make a video, as against a failed job.
DECLINE_WORDS = ("safety", "content policy", "content_policy", "moderation", "flagged", "nsfw")

Http = Callable[[str, str, dict, bytes], tuple[int, bytes]]


class VideoError(RuntimeError):
    """A clip or lip sync failed; the message says why and what to change."""


class VideoDeclined(VideoError):
    """fal's checks would not make it. `reason` is fal's own words."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"declined: {reason}")
        self.reason = reason


class _HttpOnlyHandler(urllib.request.BaseHandler):
    """Check initial requests and redirects before any protocol handler runs."""

    def default_open(self, request: urllib.request.Request) -> None:
        if request.type not in ("http", "https"):
            raise VideoError("fal.ai URLs must use HTTP or HTTPS")


def _urllib(method: str, url: str, headers: dict, body: bytes) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body or None, headers=headers, method=method)
    opener = urllib.request.build_opener(_HttpOnlyHandler())
    try:
        with opener.open(request, timeout=300) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()
    except (TimeoutError, urllib.error.URLError) as error:
        raise VideoError(f"fal.ai request failed: {error}") from error


def _endpoint(model: str) -> str:
    vendor, _, endpoint = model.partition("/")
    if vendor != "fal" or not endpoint:
        raise VideoError(
            f"'{model}' is not a video model this knows: name one as fal/<endpoint id>"
        )
    return endpoint


def _need_key(key: str) -> None:
    if not key:
        raise VideoError("no key for fal.ai: set FAL_KEY in .env")


def _call(http: Http, method: str, url: str, key: str, data: dict | None = None) -> dict:
    headers = {"Authorization": f"Key {key}", "User-Agent": "llmlm"}
    body = b""
    if data is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(data).encode()
    status, answer = http(method, url, headers, body)
    try:
        parsed = json.loads(answer or b"{}")
    except ValueError:
        parsed = {"detail": answer.decode(errors="replace")[:300]}
    if status >= 400:
        reason = _reason(parsed) or f"HTTP {status}"
        if any(word in reason.lower() for word in DECLINE_WORDS):
            raise VideoDeclined(reason)
        raise VideoError(f"fal.ai answered {status}: {reason}")
    return parsed


def _reason(parsed: dict) -> str:
    detail = parsed.get("detail") or parsed.get("error") or parsed.get("message") or ""
    if isinstance(detail, list):
        return "; ".join(
            str(item.get("msg", item)) if isinstance(item, dict) else str(item) for item in detail
        )
    return str(detail)


def upload(blob: bytes, content_type: str, name: str, *, key: str, http: Http) -> str:
    """Put one file in fal's storage; returns the link a job reads it from."""
    answer = _call(
        http,
        "POST",
        f"{FAL_UPLOAD}?storage_type=fal-cdn-v3",
        key,
        {"content_type": content_type, "file_name": name},
    )
    status, _ = http("PUT", answer["upload_url"], {"Content-Type": content_type}, blob)
    if status >= 400:
        raise VideoError(f"the upload of {name} to fal.ai failed: HTTP {status}")
    return answer["file_url"]


def run(
    endpoint: str,
    arguments: dict,
    *,
    key: str,
    http: Http,
    sleep: Callable[[float], None] = time.sleep,
    wait_seconds: float = WAIT_SECONDS,
) -> dict:
    """Submit one job to fal's queue, wait for it, and return its result."""
    job = _call(http, "POST", FAL_QUEUE + endpoint, key, arguments)
    waited = 0.0
    while True:
        status = _call(http, "GET", job["status_url"], key).get("status")
        if status == "COMPLETED":
            break
        if status not in ("IN_QUEUE", "IN_PROGRESS"):
            raise VideoError(f"fal.ai job {job.get('request_id')} ended as {status}")
        if waited >= wait_seconds:
            raise VideoError(
                f"fal.ai job {job.get('request_id')} not done after {int(waited // 60)} minutes"
            )
        sleep(POLL_SECONDS)
        waited += POLL_SECONDS
    return _call(http, "GET", job["response_url"], key)


def _download(result: dict, http: Http) -> bytes:
    link = (result.get("video") or {}).get("url")
    if not link:
        raise VideoError(f"fal.ai returned no video: {json.dumps(result)[:300]}")
    status, blob = http("GET", link, {"User-Agent": "llmlm"}, b"")
    if status >= 400 or not blob:
        raise VideoError(f"the video could not be downloaded from fal.ai: HTTP {status}")
    return blob


def image_to_video(
    model: str,
    prompt: str,
    image: bytes,
    *,
    seconds: int,
    key: str,
    negative: str = "",
    http: Http | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """One clip of `seconds` that opens on `image` and does what `prompt` says, with no sound
    of its own (the song is laid under it later). Returns the MP4 bytes."""
    endpoint = _endpoint(model)
    _need_key(key)
    http = http or _urllib
    kind = "png" if image.startswith(b"\x89PNG") else "jpeg"
    opening = upload(
        image, f"image/{kind}", f"opening.{'png' if kind == 'png' else 'jpg'}", key=key, http=http
    )
    arguments = {
        "prompt": prompt,
        "start_image_url": opening,
        "duration": str(seconds),
        "generate_audio": False,
    }
    if negative:
        arguments["negative_prompt"] = negative
    return _download(run(endpoint, arguments, key=key, http=http, sleep=sleep), http)


def lipsync(
    model: str,
    clip: bytes,
    sound: bytes,
    *,
    key: str,
    http: Http | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """`clip` with its speaker's mouth redrawn to follow `sound` (M4A). Returns the MP4 bytes."""
    endpoint = _endpoint(model)
    _need_key(key)
    http = http or _urllib
    face = upload(clip, "video/mp4", "face.mp4", key=key, http=http)
    voice = upload(sound, "audio/mp4", "voice.m4a", key=key, http=http)
    arguments = {"video_url": face, "audio_url": voice}
    return _download(run(endpoint, arguments, key=key, http=http, sleep=sleep), http)


def performance(
    model: str,
    image: bytes,
    sound: bytes,
    *,
    prompt: str = "",
    key: str,
    resolution: str = "1080p",
    http: Http | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """The person in `image` performing `sound` (WAV, a voice; OmniHuman takes only WAV or
    MP3): face, mouth and body move with it, for as long as the sound lasts. Returns the MP4
    bytes."""
    endpoint = _endpoint(model)
    _need_key(key)
    http = http or _urllib
    kind = "png" if image.startswith(b"\x89PNG") else "jpeg"
    name = "performer.png" if kind == "png" else "performer.jpg"
    performer = upload(image, f"image/{kind}", name, key=key, http=http)
    voice = upload(sound, "audio/wav", "voice.wav", key=key, http=http)
    arguments = {"image_url": performer, "audio_url": voice}
    if prompt:
        arguments["prompt"] = prompt
    arguments["resolution"] = resolution
    return _download(run(endpoint, arguments, key=key, http=http, sleep=sleep), http)


def price(model: str, *, key: str, http: Http | None = None) -> tuple[float, str]:
    """fal's unit price for the model's endpoint and its unit (`seconds`, `minutes`, `units`)."""
    endpoint = _endpoint(model)
    _need_key(key)
    answer = _call(http or _urllib, "GET", f"{FAL_PRICES}?endpoint_id={endpoint}", key)
    for entry in answer.get("prices", []):
        if entry.get("endpoint_id") == endpoint:
            return float(entry["unit_price"]), str(entry["unit"])
    raise VideoError(f"fal.ai lists no price for {endpoint}")


def usage_line(model: str, tag: str, *, cost_usd: float | None, stage: str = STAGE) -> dict:
    """The `usage.jsonl` event of one clip or lip sync (`llmlm.ledger.Ledger.usage`)."""
    return {
        "stage": stage,
        "prompt_id": "video",
        "model": model,
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_usd": cost_usd,
        "kind": "api",
        "cached": False,
        "tag": tag,
        "outcome": "ok",
    }
