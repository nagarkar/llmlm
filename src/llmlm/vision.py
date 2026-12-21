"""Looking at a picture: one question about one or more images, answered as JSON (`look`).

The only road is the Codex CLI on the owner's ChatGPT subscription, the one `images` renders
with: `codex exec` in a scratch folder with a read-only sandbox, the images as `-i` files, the
question on stdin, and the answer shaped by `--output-schema` and read from `-o`. A look is a
short agent turn (about 10 s for one panel), billed to the plan, so it has no ledger cost.
Every failure is a `VisionError` with a readable sentence.

Never imports: usage, estimate, prices.

Terms:
- **look**: one `look` call, one JSON answer back.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from .images import ImageError, _codex_env, codex_bin, codex_signed_in, image_mime

LOOK_TIMEOUT = 180.0
# Codex would otherwise be free to run commands; a look answers from the images alone.
_ANSWER_FROM_IMAGES = "Do not run any commands or read any files: answer from the images."


class VisionError(RuntimeError):
    """A look that did not answer, in one readable sentence."""


def look(
    prompt: str,
    images: list[bytes],
    schema: dict,
    *,
    timeout: float = LOOK_TIMEOUT,
    on_trace: Callable[[dict], None] | None = None,
) -> dict:
    """Ask `prompt` about `images` and return the answer, an object that fits `schema` (a JSON
    schema whose objects all set `additionalProperties: false`, as Codex requires).
    `on_trace` receives {seconds, images_in, ok, error} when the call ends either way."""
    started, error = time.monotonic(), ""
    try:
        return _look(prompt, images, schema, timeout)
    except BaseException as caught:
        error = str(caught) or type(caught).__name__
        raise
    finally:
        if on_trace is not None:
            on_trace({"seconds": round(time.monotonic() - started, 1), "images_in": len(images),
                      "ok": not error, "error": error})  # fmt: skip


def _look(prompt: str, images: list[bytes], schema: dict, timeout: float) -> dict:
    if not images:
        raise VisionError("a look needs at least one image")
    try:
        binary, env = codex_bin(), _codex_env()
        codex_signed_in(binary, env)
    except ImageError as error:
        raise VisionError(str(error)) from error
    with tempfile.TemporaryDirectory(prefix="llmlm-look-") as folder:
        work = Path(folder)
        (work / "schema.json").write_text(json.dumps(schema))
        command = [binary, "exec", "--skip-git-repo-check", "--sandbox", "read-only", "--ephemeral"]
        command += ["--output-schema", "schema.json", "-o", "answer.json"]
        for number, blob in enumerate(images, 1):
            name = f"image{number}.{'png' if image_mime(blob) == 'image/png' else 'jpg'}"
            (work / name).write_bytes(blob)
            command += ["-i", name]
        command.append("-")  # the question on stdin: -i takes several files and swallows it
        try:
            question = f"{prompt}\n\n{_ANSWER_FROM_IMAGES}"
            done = subprocess.run(command, input=question, cwd=work, env=env,
                                  capture_output=True, text=True, timeout=timeout)  # fmt: skip
        except subprocess.TimeoutExpired as error:
            raise VisionError(f"Codex did not answer within {timeout:.0f} s") from error
        except OSError as error:
            raise VisionError(f"the Codex CLI at {binary} did not run: {error}") from error
        answer = work / "answer.json"
        if done.returncode != 0 or not answer.is_file():
            said = " ".join((done.stderr or done.stdout or "").split())[-300:]
            raise VisionError(f"Codex did not answer (exit {done.returncode}): {said}")
        try:
            return json.loads(answer.read_text())
        except json.JSONDecodeError as error:
            raise VisionError(f"Codex answered with something that is not JSON: {error}") from error
