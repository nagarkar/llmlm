"""Images: one rendered image per call (`llmlm[images]`), the third road beside text and TypeSafe.

`generate_image(model, prompt, ...)` returns the image bytes. A `gemini/*` model takes the prompt
and any input images (an image to edit, cast plates to hold a likeness to) through
`generateContent`; an `openai/*` model with input images goes through the images EDITS endpoint
(the `openai` package, up to 16 inputs); a `codex/*` model runs the Codex CLI headless on the
owner's ChatGPT subscription (`codex exec` in a scratch folder, the inputs as `-i` files, the
prompt on stdin), and collects the file it wrote; every other model goes through
`litellm.image_generation`, which is text-to-image only and so declines input images.
Rendering is an explicit act, so there is no silent degradation: every failure is an
`ImageError` with a readable sentence, never a provider traceback. The key follows the model's
vendor prefix (`llm.vendor_key_env`), never the text model's.

`generate_image` never falls back to another model: the caller names one. `render(models, ...)`
is the fallback, explicit: it tries each model in order, says which ones it skipped and why, and
returns the bytes with the model that drew them, so the ledger line names the right one.

The Codex route: the binary is `LLMLM_CODEX_BIN`, else `codex` on PATH, else the copy the ChatGPT
app installs (`CODEX_APP_BIN`). The part after `codex/` is a label only: OpenAI picks the image
model on its server, so a cast pin records the route. Codex picks the pixels too, so `size` goes
into the prompt as the wanted shape. One render is an agent turn of a minute or two
(`CODEX_TIMEOUT`).

Its ledger line (`usage_line`) has zero tokens. An API render's cost is the price table's
(`llmlm.image_prices`), or null when the table does not price it, which the usage board counts as
`cost_unknown` rather than inventing a dollar figure. A Codex render records 0.0 with kind
`subscription`: it bills the plan, not a meter.

Never imports: usage, estimate, prices. Needs the `images` extra (`openai`) only for edits.

Terms:
- **render**: one `generate_image` call, one image back.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from . import image_prices, llm

# (owner) The default renders on the owner's ChatGPT subscription through the Codex CLI, so a
# caller that names no model runs up no per-image API bill. A caller that wants an API model
# (speed, a cast pin) names it. The part after `codex/` is a label only.
DEFAULT_MODEL = "codex/chatgpt"
STAGE = "illustrations"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
API_TIMEOUT = 120
CODEX_TIMEOUT = 600  # one render took 1-2 minutes on 2026-12-19
CODEX_BIN_ENV = "LLMLM_CODEX_BIN"
CODEX_APP_BIN = "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex"
CODEX_OUT = "out.png"


class ImageError(RuntimeError):
    """A render failed; the message says why and what to change."""


def image_mime(blob: bytes) -> str:
    return "image/png" if blob.startswith(b"\x89PNG") else "image/jpeg"


def generate_image(
    model: str,
    prompt: str,
    *,
    images: list[bytes] | None = None,
    size: str = "",
    quality: str = "",
    timeout: float | None = None,
    key: str | None = None,
    urlopen=None,
    image_generation=None,
    openai_client=None,
    on_trace: Callable[[dict], None] | None = None,
) -> bytes:
    """One image for `prompt` on `model`. `images` are the inputs (the image to edit first, then
    reference plates, in the order the prompt names them). `size` is the vendor's size string, ''
    for its default; for a gemini/* model, a shape such as '16:9' sets the aspect ratio; for a
    codex/* model it is written into the prompt as the wanted shape. `quality` goes to openai/*
    models only ('' for the vendor's default). `timeout` defaults to `API_TIMEOUT`, or
    `CODEX_TIMEOUT` for codex/*. `on_trace`, when given, gets one dict per call, success or
    failure, once it ends (`trace`'s shape); a broken callback never breaks the render."""
    images = list(images or [])
    detail: dict = {}
    started = time.monotonic()
    error = ""
    try:
        return _generate(model, prompt, images, size, quality, timeout, key, urlopen,
                         image_generation, openai_client, detail)  # fmt: skip
    except BaseException as failure:  # noqa: BLE001 — traced as failed, then raised as it was
        error = str(failure) or type(failure).__name__
        raise
    finally:
        if on_trace is not None:
            try:
                on_trace(trace(model, prompt, images, time.monotonic() - started, error, detail))
            except Exception:  # noqa: BLE001 — a trace must not break the render it measures
                pass


def trace(
    model: str, prompt: str, images: list[bytes], seconds: float, error: str, detail: dict
) -> dict:
    """One render's trace: model, wall seconds, how much went in, whether it worked, and for a
    codex/* render its thread id (the name of Codex's own session log) and the split of the
    agent turn from `_codex_trace`: seconds before the image tool was called, in it, after it,
    and the prompt Codex actually sent the image tool (Codex rewrites ours)."""
    return {
        "model": model,
        "seconds": round(seconds, 2),
        "prompt_chars": len(prompt),
        "images_in": len(images),
        "bytes_in": sum(len(blob) for blob in images),
        "ok": not error,
        **({"error": error[:300]} if error else {}),
        **detail,
    }


def _generate(
    model,
    prompt,
    images,
    size,
    quality,
    timeout,
    key,
    urlopen,
    image_generation,
    openai_client,
    detail,
) -> bytes:
    if model.startswith("codex/"):
        return _codex(prompt, images, size, CODEX_TIMEOUT if timeout is None else timeout,
                      detail)  # fmt: skip
    timeout = API_TIMEOUT if timeout is None else timeout
    urlopen = urlopen or urllib.request.urlopen  # looked up now, so a test can patch it
    key = key if key is not None else os.environ.get(llm.vendor_key_env(model), "")
    if model.startswith("gemini/"):
        if not key:
            raise ImageError("no API key for image generation: set GEMINI_API_KEY in .env")
        return _gemini(
            _gemini_request(model.split("/", 1)[1], prompt, images, key, size), timeout, urlopen
        )
    if images and model.startswith("openai/"):
        if not key:
            raise ImageError("no API key for image generation: set OPENAI_API_KEY in .env")
        return _openai_edit(
            model.split("/", 1)[1], prompt, images, size, quality, key, timeout, openai_client
        )
    if images:
        raise ImageError(
            f"an input image or reference plates need a gemini/* or openai/* image model; "
            f"'{model}' goes through litellm.image_generation, which is text-to-image only"
        )
    return _text_to_image(model, prompt, size, quality, timeout, image_generation)


def render(
    models: list[str],
    prompt: str,
    *,
    on_skip: Callable[[str, ImageError], None] | None = None,
    **options,
) -> tuple[bytes, str]:
    """The first model in `models` that renders: its bytes and its name. Each failure before it
    is reported, as a sentence on stderr or to `on_skip(model, error)`; when every model fails,
    one `ImageError` names each failure. `options` go to `generate_image` for every model."""
    if not models:
        raise ImageError("no image model to render with: name at least one")
    failures = []
    for model in models:
        try:
            return generate_image(model, prompt, **options), model
        except ImageError as error:
            failures.append(f"{model}: {error}")
            if on_skip is not None:
                on_skip(model, error)
            else:
                print(f"llmlm: skipped image model {model}: {error}", file=sys.stderr)
    raise ImageError("every image model failed: " + "; ".join(failures))


def usage_line(
    model: str,
    tag: str,
    *,
    stage: str = STAGE,
    outcome: str = "ok",
    size: str = "",
    quality: str = "",
) -> dict:
    """The `usage.jsonl` event of one render (`llmlm.ledger.Ledger.usage`). `size` and `quality`
    are the ones the render was asked for. A gemini/* render is priced at its 1K tier, because
    `generate_image` asks Gemini for no larger size; a codex/* render is 0.0 on the
    subscription."""
    if model.startswith("codex/"):
        cost, kind = 0.0, "subscription"
    elif model.startswith("gemini/"):
        cost, kind = image_prices.price(model, "1K"), "api"
    else:
        cost, kind = image_prices.price(model, size, quality), "api"
    return {
        "stage": stage,
        "prompt_id": "image",
        "model": model,
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_usd": cost,
        "kind": kind,
        "cached": False,
        "tag": tag,
        "outcome": outcome,
    }


def codex_bin() -> str:
    """The Codex CLI: `LLMLM_CODEX_BIN`, else `codex` on PATH, else the ChatGPT app's copy."""
    named = os.environ.get(CODEX_BIN_ENV, "")
    if named:
        if not os.access(named, os.X_OK):
            raise ImageError(f"{CODEX_BIN_ENV} names {named}, which is not an executable file")
        return os.path.abspath(named)  # absolute: the render runs in a scratch folder
    found = shutil.which("codex")
    if found:
        return os.path.abspath(found)
    if os.access(CODEX_APP_BIN, os.X_OK):
        return CODEX_APP_BIN
    raise ImageError(
        "the Codex CLI is not installed: install the ChatGPT app or Codex, or set "
        f"{CODEX_BIN_ENV} to the codex binary"
    )


def _codex_prompt(prompt: str, count: int, size: str) -> str:
    # Codex rewrites the description before it calls the image tool, folding in what it sees in
    # the references; its imagegen skill is what keeps that rewrite faithful, and reading it
    # cost a turn on every render (2026-12-21 trace: about 3 s). The one rule that matters is
    # stated here instead. The file is collected from generated_images/<thread>, so no copy turn.
    lines = [
        "Generate one image with your image generation tool (do not write code, do not draw it "
        "with a script). Call the tool directly: do not read the imagegen skill or any other "
        "file first.",
        "If you restate the description for the tool, keep every detail of it and add no new "
        "creative requirements.",
        "Wait for the tool to finish in that one call (a yield time of 120000 ms) rather than "
        "checking back on it.",
    ]
    if count:
        lines.append(
            f"The {count} attached image(s) are the references the description below names, "
            "in that order."
        )
    if size:
        lines.append(f"Shape of the image: {size} (width to height).")
    lines += [
        "Do not copy, move, resize or edit the image afterwards: it is collected from where "
        "the tool saves it. Reply only with done.",
        "",
        "Description:",
        prompt,
    ]
    return "\n".join(lines)


def _codex_home() -> Path:
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")


def _codex_env() -> dict:
    """The environment for Codex without the API keys it would bill instead of the plan
    (`CODEX_API_KEY` overrides a ChatGPT sign-in)."""
    return {k: v for k, v in os.environ.items() if k not in ("CODEX_API_KEY", "OPENAI_API_KEY")}


def codex_signed_in(binary: str, env: dict) -> None:
    """Raise ImageError unless the Codex CLI is signed in with ChatGPT (the plan, not a meter)."""
    try:
        status = subprocess.run(
            [binary, "login", "status"], capture_output=True, text=True, timeout=60, env=env
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ImageError(f"the Codex CLI at {binary} did not run: {error}") from error
    said = (status.stdout + status.stderr).strip()
    if status.returncode != 0 or "not logged in" in said.lower():
        raise ImageError("Codex is not signed in: run `codex login` with the ChatGPT account")
    if "chatgpt" not in said.lower():
        # An API-key login bills a meter, and its ledger line would wrongly read 0.0.
        raise ImageError(
            f"Codex is not signed in with ChatGPT ({said[:120]}): run `codex login` with the "
            "ChatGPT account, so renders go on the subscription"
        )


def _codex(prompt, images, size, timeout, detail=None) -> bytes:
    detail = {} if detail is None else detail
    binary = codex_bin()
    env = _codex_env()
    codex_signed_in(binary, env)
    with tempfile.TemporaryDirectory(prefix="llmlm-codex-") as folder:
        work = Path(folder)
        command = [binary, "exec", "--json", "--skip-git-repo-check", "--sandbox",
                   "workspace-write"]  # fmt: skip
        for number, blob in enumerate(images, 1):
            name = f"ref{number}.png" if image_mime(blob) == "image/png" else f"ref{number}.jpg"
            (work / name).write_bytes(blob)
            command += ["-i", name]
        command.append("-")  # the prompt on stdin: -i takes several files and swallows a prompt
        try:
            done = subprocess.run(
                command,
                input=_codex_prompt(prompt, len(images), size),
                cwd=work,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as error:
            said = error.stdout or ""
            thread, _ = _codex_events(said.decode("utf-8", "replace") if isinstance(said, bytes)
                                      else said)  # fmt: skip
            if thread:  # the session log still says how far it got
                detail["codex_thread"] = thread
                detail.update(_codex_trace(thread))
            raise ImageError(
                f"Codex image render timed out after {timeout:.0f} s; re-render or raise timeout"
            ) from error
        except OSError as error:
            raise ImageError(f"the Codex CLI at {binary} did not run: {error}") from error
        thread, problem = _codex_events(done.stdout or "")
        if thread:
            detail["codex_thread"] = thread
            detail.update(_codex_trace(thread))
        if done.returncode != 0:
            detail = problem or " ".join((done.stderr or "").split())[-300:]
            raise ImageError(f"Codex image render failed (exit {done.returncode}): {detail}")
        out = work / CODEX_OUT
        if out.is_file() and out.stat().st_size:
            return out.read_bytes()
        # Codex keeps the original under generated_images/<thread id>/: this run's folder only.
        newest = _newest_image(_codex_home() / "generated_images" / thread) if thread else None
        if newest is not None:
            return newest.read_bytes()
        detail = problem or " ".join((done.stderr or "").split())[-300:]
        raise ImageError(f"Codex finished without producing an image: {detail}")


def _codex_events(stdout: str) -> tuple[str, str]:
    """The thread id of a `codex exec --json` run and its last error message, '' when none."""
    thread = problem = ""
    for raw in stdout.splitlines():
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "thread.started":
            thread = str(event.get("thread_id") or "")
        error = event.get("error") if event.get("type") == "turn.failed" else event
        if isinstance(error, dict) and error.get("type") in ("error", "turn.failed", None):
            message = error.get("message")
            if isinstance(message, str) and message:
                problem = message[:300]
    if not re.fullmatch(r"[0-9A-Za-z-]+", thread):
        thread = ""  # a folder name, never a path
    return thread, problem


def _codex_trace(thread: str) -> dict:
    """Where one Codex render's time went, from its own session log
    (`$CODEX_HOME/sessions/YYYY/MM/DD/rollout-*-<thread>.jsonl`): seconds before the image tool
    was called, in it, and after it, the number of tool calls the agent made, and the prompt it
    sent the image tool. {} when the log is not there or reads oddly: a trace is best-effort."""
    try:
        found = sorted((_codex_home() / "sessions").glob(f"*/*/*/rollout-*-{thread}.jsonl"))
        if not found:
            return {}
        rows = [json.loads(line) for line in found[-1].read_text(encoding="utf-8").splitlines()
                if line.strip()]  # fmt: skip
        from datetime import datetime

        def at(row):
            return datetime.fromisoformat(str(row["timestamp"]).replace("Z", "+00:00"))

        first, last = at(rows[0]), at(rows[-1])
        calls = [row for row in rows if row.get("payload", {}).get("type")
                 in ("custom_tool_call", "function_call", "image_generation_call")]  # fmt: skip
        # The image tool is called through a script cell (its name in the
        # code), as a direct call (its name in `name` or `namespace`), or
        # natively (an image_generation_call record).
        image = next((row for row in calls
                      if row["payload"].get("type") == "image_generation_call"
                      or "image_gen" in json.dumps(row["payload"])), None)  # fmt: skip
        out: dict = {"codex_seconds": round((last - first).total_seconds(), 2),
                     "codex_tool_calls": len(calls)}  # fmt: skip
        if image is None:
            return out
        # The tool runs as a script cell: an answer that says it is still
        # running is followed by the agent checking back, so the image is
        # back at the first answer after the call that carries the picture
        # or says the script completed.
        after = rows[rows.index(image) + 1 :]
        back = next((row for row in after if row.get("payload", {}).get("type")
                     in ("custom_tool_call_output", "function_call_output")
                     and _finished(row["payload"])), None)  # fmt: skip
        native = image["payload"].get("type") == "image_generation_call"
        if native:  # logged once, when it is done: its start is not in the log
            out["image_done_seconds"] = round((at(image) - first).total_seconds(), 2)
            out["after_image_seconds"] = round((last - at(image)).total_seconds(), 2)
            said = image["payload"].get("revised_prompt") or image["payload"].get("prompt")
            if isinstance(said, str):
                out["image_prompt"] = said
            return out
        out["codex_checks"] = sum(1 for row in after if row.get("payload", {}).get("type")
                                  in ("custom_tool_call", "function_call")
                                  and (back is None or at(row) <= at(back)))  # fmt: skip
        out["before_image_seconds"] = round((at(image) - first).total_seconds(), 2)
        if back is not None:
            out["image_seconds"] = round((at(back) - at(image)).total_seconds(), 2)
            out["after_image_seconds"] = round((last - at(back)).total_seconds(), 2)
        body = str(image["payload"].get("input") or image["payload"].get("arguments") or "")
        said = re.search(r'prompt"?\s*:\s*"((?:[^"\\]|\\.)*)"', body)
        if said:
            try:
                out["image_prompt"] = json.loads(f'"{said.group(1)}"')
            except json.JSONDecodeError:
                out["image_prompt"] = said.group(1)
        return out
    except Exception:  # noqa: BLE001 — a trace must not break the render it measures
        return {}


def _finished(payload: dict) -> bool:
    said = json.dumps(payload.get("output"))
    return "input_image" in said or "Script completed" in said or "Script running" not in said


def _newest_image(folder: Path) -> Path | None:
    if not folder.is_dir():
        return None
    fresh = [
        path
        for path in folder.iterdir()
        if path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
        and path.is_file()
        and path.stat().st_size
    ]
    return max(fresh, key=lambda path: path.stat().st_mtime, default=None)


def _text_to_image(model, prompt, size, quality, timeout, image_generation) -> bytes:
    if image_generation is None:
        import litellm

        litellm.suppress_debug_info = True
        image_generation = litellm.image_generation
    try:
        response = image_generation(
            model=model,
            prompt=prompt,
            timeout=timeout,
            **({"size": size} if size else {}),
            **({"quality": quality} if quality else {}),
        )
    except Exception as error:  # noqa: BLE001 - a vendor's own types; one readable sentence
        raise ImageError(f"image model '{model}' failed: {str(error).strip()[:300]}") from error
    items = response["data"] if isinstance(response, dict) else response.data
    if not items:
        raise ImageError(f"image model '{model}' returned no image data")
    data = items[0]
    b64 = data["b64_json"] if isinstance(data, dict) else data.b64_json
    if not b64:
        raise ImageError(f"image model '{model}' returned no image data")
    return base64.b64decode(b64)


def _openai_edit(model, prompt, images, size, quality, key, timeout, client) -> bytes:
    """The images EDITS endpoint: the inputs plus the prompt, one image back."""
    files = []
    for number, blob in enumerate(images, 1):
        handle = io.BytesIO(blob)
        handle.name = (
            f"image-{number}.png" if image_mime(blob) == "image/png" else f"image-{number}.jpg"
        )
        files.append(handle)
    if client is None:
        try:
            from openai import OpenAI
        except ImportError as error:
            raise ImageError(
                "the 'openai' package is needed for reference-image renders on openai/* "
                "image models (pip install 'llmlm[images]')"
            ) from error
        client = OpenAI(api_key=key, timeout=timeout)
    try:
        response = client.images.edit(
            model=model,
            image=files if len(files) > 1 else files[0],
            prompt=prompt,
            n=1,
            **({"size": size} if size else {}),
            **({"quality": quality} if quality else {}),
        )
    except Exception as error:  # noqa: BLE001
        raise ImageError(
            f"image model 'openai/{model}' failed: {str(error).strip()[:300]}"
        ) from error
    data = response.data[0] if response.data else None
    b64 = getattr(data, "b64_json", None) if data is not None else None
    if not b64:
        raise ImageError(f"image model 'openai/{model}' returned no image data")
    return base64.b64decode(b64)


def _gemini_request(model, prompt, images, key, size="") -> urllib.request.Request:
    parts: list[dict] = [{"text": prompt}]
    for blob in images:
        parts.append(
            {
                "inline_data": {
                    "mime_type": image_mime(blob),
                    "data": base64.b64encode(blob).decode("ascii"),
                }
            }
        )
    body = {
        "contents": [{"parts": parts}],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
    }
    if re.fullmatch(r"\d+:\d+", size or ""):  # a shape such as 16:9; Gemini picks the pixels
        body["generationConfig"]["imageConfig"] = {"aspectRatio": size}
    return urllib.request.Request(
        GEMINI_URL.format(model=model),
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
    )


def _gemini(request, timeout, urlopen) -> bytes:
    try:
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode())
        except (TimeoutError, urllib.error.URLError) as error:
            if isinstance(error, urllib.error.HTTPError):
                raise
            # Renders run long and stall transiently; one fresh attempt recovers most timeouts.
            with urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:400]
        raise ImageError(f"Gemini image call failed ({error.code}): {detail}") from error
    except (TimeoutError, urllib.error.URLError) as error:
        raise ImageError(f"Gemini image call failed: {error}") from error
    except http.client.IncompleteRead as error:
        raise ImageError("Gemini image call failed: incomplete response; re-render") from error
    except json.JSONDecodeError as error:
        raise ImageError(
            "Gemini image call failed: response is not valid JSON; re-render"
        ) from error
    for candidate in payload.get("candidates", []):
        for part in candidate.get("content", {}).get("parts", []):
            blob = part.get("inlineData") or part.get("inline_data")
            if blob and blob.get("data"):
                return base64.b64decode(blob["data"])
    finish = (payload.get("candidates") or [{}])[0].get("finishReason")
    raise ImageError(
        f"Gemini returned no image (finishReason={finish}): the prompt may have been refused; "
        "reword and re-render"
    )
