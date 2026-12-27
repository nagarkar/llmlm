"""Subscriptions: a text call through a vendor's own CLI, on the owner's plan and not a meter.

A model string whose first part names a CLI (`codex/gpt-6-luna`) is answered here; `llmlm.llm`
sends it instead of calling litellm, and everything around the call (reply cache, strict parse,
ledger, run log) is the same. The second part is the CLI's own model name; a third, optional, is
the reasoning effort (`codex/gpt-6-luna/low`), which a call's own `reasoning_effort` overrides.

`codex/<model>`: `codex exec` in an empty scratch folder, the prompt on stdin, the answer read
from `-o`. It needs the ChatGPT sign-in (`llmlm.images.codex_signed_in`), and the API keys are
taken out of its environment, so a call can never bill a meter.

`claude-cli/<model>`: `claude -p` in an empty scratch folder, on Claude Code's own sign-in (an
alias such as `haiku`, or a full model name). `anthropic/<model>` stays the API, billed by the
call. The binary is `LLMLM_CLAUDE_BIN`, else `claude` on PATH, else `~/.local/bin/claude` (a
launch agent has a bare PATH). The child gets no `ANTHROPIC_*` variable, which would bill the API
key, and none of the variables a surrounding Claude Code session sets.

A model call answers from its prompt alone, and prompts carry text nobody vetted (transcripts):
the CLI's tools are turned off, not only sandboxed, and the user's own settings are not read.

What a call can carry: text messages and a reasoning effort. A reply schema is not passed on, since
the tools' schemas hold open maps a strict vendor schema rejects; the client's strict parse
checks the reply. A temperature and a token limit do not exist here.

A plan that has used up its allowance raises `llm.OutOfAllowance`; every other failure is an
`llm.VendorError` with the CLI's own sentence, and a CLI that is missing or signed out is
`llm.NotConfigured`.

Never imports: usage, estimate, ledger.

Terms:
- **subscription call**: a text call through a vendor's CLI. Its ledger line has kind
  `subscription`, the vendor's token counts and cost 0.0; spend caps do not count or stop it.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import llm
from .images import ImageError, _codex_env, codex_bin, codex_signed_in

CLI_TIMEOUT_S = 600  # an agent CLI starts slower than an API and thinks longer
INSTRUCTIONS = (
    "Answer the request from its own text. Reply with the answer only, nothing around it."
)

# Codex features that offer the model a tool, or load the owner's own apps and plugins. With these
# off a call has no way to read a file, run a command or reach the web (tried live 2026-12-25 on
# codex-cli 0.173: asked to list its folder, it answered that it has no tools).
CODEX_FEATURES_OFF = (
    "shell_tool", "unified_exec", "code_mode_host", "apps", "plugins", "multi_agent", "goals",
    "browser_use", "browser_use_external", "computer_use", "image_generation",
)  # fmt: skip

# What a vendor says when a plan's allowance is used up.
LIMIT = re.compile(
    r"usage limit|hit your .{0,30}limit|limit reached|out of credits|rate.?limit"
    r"|credit balance (is )?too low",
    re.IGNORECASE,
)

CLAUDE_BIN_ENV = "LLMLM_CLAUDE_BIN"
CLAUDE_HOME_BIN = Path.home() / ".local" / "bin" / "claude"
# `--restricted` and `--tools ""` leave no built-in tool, `--strict-mcp-config` no server; no
# settings file, skill or session of the owner's is read or written.
CLAUDE_FLAGS = (
    "-p", "--output-format", "json", "--restricted", "--tools", "", "--strict-mcp-config",
    "--disable-slash-commands", "--no-session-persistence",
)  # fmt: skip


def _text(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if block.get("type", "text") != "text":
            raise llm.VendorError("a subscription call carries text only, not images or files")
        parts.append(str(block.get("text", "")))
    return "\n\n".join(parts)


def split_messages(messages: list[dict]) -> tuple[str, str]:
    """(system text, prompt text). A conversation of several turns is written out with its roles,
    since a CLI call takes one prompt."""
    system = "\n\n".join(_text(m["content"]) for m in messages if m["role"] == "system")
    turns = [(m["role"], _text(m["content"])) for m in messages if m["role"] != "system"]
    if len(turns) == 1:
        return system, turns[0][1]
    return system, "\n\n".join(f"[{role}]\n{text}" for role, text in turns)


def model_and_effort(model: str, params: dict) -> tuple[str, str]:
    """(the CLI's model name, the effort or "") of a model string and a call's parameters."""
    _channel, name, *effort = model.split("/")
    return name, str(params.get("reasoning_effort") or "".join(effort))


def _run(name: str, command: list[str], prompt: str, folder: Path, env: dict, timeout: float):
    try:
        return subprocess.run(command, input=prompt, cwd=folder, env=env, capture_output=True,
                              text=True, timeout=timeout)  # fmt: skip
    except subprocess.TimeoutExpired as error:
        raise llm.VendorError(f"{name} did not answer within {timeout:.0f} s") from error
    except OSError as error:
        raise llm.NotConfigured(f"the CLI for {name} did not run: {error}") from error


def _failure(model: str, said: str) -> llm.VendorError:
    said = " ".join(said.split())[:400] or "no message"
    if LIMIT.search(said):
        return llm.OutOfAllowance(f"{model}: {said}", reason="credits")
    return llm.VendorError(f"{model}: {said}")


class CodexTransport:
    name = "codex"

    def __init__(self) -> None:
        self._signed_in = False  # asked once per process: the check starts the CLI

    def send(self, model: str, messages: list[dict], params: dict, *, tag: str) -> llm.RawReply:
        env = _codex_env()
        try:
            binary = codex_bin()
            if not self._signed_in:
                codex_signed_in(binary, env)
                self._signed_in = True
        except ImageError as error:
            raise llm.NotConfigured(str(error)) from error
        system, prompt = split_messages(messages)
        name, effort = model_and_effort(model, params)
        timeout = float(params.get("timeout") or CLI_TIMEOUT_S)
        with tempfile.TemporaryDirectory(prefix="llmlm-codex-text-") as scratch:
            folder = Path(scratch)
            instructions = folder / "instructions.md"
            instructions.write_text("\n\n".join(filter(None, (INSTRUCTIONS, system))), "utf-8")
            work = folder / "work"
            work.mkdir()
            command = [binary, "exec", "--json", "--skip-git-repo-check", "--sandbox", "read-only",
                       "--ephemeral", "--ignore-user-config", "--ignore-rules",
                       "-m", name, "-o", str(folder / "answer.txt"),
                       "-c", f"model_instructions_file={json.dumps(str(instructions))}",
                       "-c", "project_doc_max_bytes=0", "-c", 'web_search="disabled"']  # fmt: skip
            for feature in CODEX_FEATURES_OFF:
                command += ["--disable", feature]
            if effort:
                command += [
                    "-c",
                    f"model_reasoning_effort={json.dumps(effort)}",
                ]
            done = _run(model, [*command, "-"], prompt, work, env, timeout)
            usage, problem = _codex_outcome(done.stdout)
            answer = folder / "answer.txt"
            if done.returncode != 0 or not answer.is_file():
                raise _failure(model, problem or done.stderr)
            text = answer.read_text("utf-8")
        cached = int(usage.get("cached_input_tokens") or 0)
        return llm.RawReply(
            text=text,
            tokens_in=max(0, int(usage.get("input_tokens") or 0) - cached),
            tokens_out=int(usage.get("output_tokens") or 0),
            cost_usd=0.0,
            cache_read=cached,
        )


def _codex_outcome(stdout: str) -> tuple[dict, str]:
    """(token usage, the failure's sentence) of a `codex exec --json` run. An `error` item is a
    warning (code mode being off is one); only `error` and `turn.failed` events are failures."""
    usage: dict = {}
    problem = ""
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "turn.completed":
            usage = event.get("usage") or {}
        elif event.get("type") == "error":
            problem = str(event.get("message") or "")
        elif event.get("type") == "turn.failed":
            problem = str((event.get("error") or {}).get("message") or problem)
    return usage, problem


def claude_bin() -> str:
    named = os.environ.get(CLAUDE_BIN_ENV, "")
    found = named or shutil.which("claude") or str(CLAUDE_HOME_BIN)
    if not os.access(found, os.X_OK):
        raise llm.NotConfigured(
            f"the Claude CLI is not at {found}: install Claude Code or set {CLAUDE_BIN_ENV}"
        )
    return os.path.abspath(found)


def _claude_env() -> dict:
    """The environment for `claude` on its own sign-in: no API key or endpoint, no other cloud,
    nothing from a Claude Code session this runs inside; a token from `claude setup-token` stays."""
    keep = "CLAUDE_CODE_OAUTH_TOKEN"
    return {
        name: value
        for name, value in os.environ.items()
        if name == keep or not name.startswith(("ANTHROPIC_", "CLAUDE"))
    }


class ClaudeTransport:
    """Run text model calls through Claude Code's CLI using its own sign-in.

    `send` takes a model, text messages and call parameters and returns an `llm.RawReply`
    with the answer, token usage and zero recorded cost.
    """

    name = "claude-cli"

    def send(self, model: str, messages: list[dict], params: dict, *, tag: str) -> llm.RawReply:
        system, prompt = split_messages(messages)
        name, effort = model_and_effort(model, params)
        instructions = "\n\n".join(filter(None, (INSTRUCTIONS, system)))
        command = [claude_bin(), *CLAUDE_FLAGS, "--model", name, "--system-prompt", instructions]
        if effort:
            command += ["--effort", effort]
        timeout = float(params.get("timeout") or CLI_TIMEOUT_S)
        with tempfile.TemporaryDirectory(prefix="llmlm-claude-text-") as scratch:
            done = _run(model, command, prompt, Path(scratch), _claude_env(), timeout)
        try:
            body = json.loads(done.stdout)
        except json.JSONDecodeError:
            body = None
        if not isinstance(body, dict):
            raise _failure(model, done.stderr or done.stdout)
        said = str(body.get("result") or "")
        if body.get("is_error") or done.returncode != 0:
            if "not logged in" in said.lower() or "/login" in said:
                raise llm.NotConfigured(
                    f"Claude Code is not signed in ({said[:120]}): run `claude`"
                )
            if body.get("api_error_status") in (402, 429):
                raise llm.OutOfAllowance(f"{model}: {said[:400]}", reason="credits")
            raise _failure(model, said or done.stderr)
        usage = body.get("usage") or {}
        reply = llm.RawReply(
            text=said,
            tokens_in=int(usage.get("input_tokens") or 0),
            tokens_out=int(usage.get("output_tokens") or 0),
            cost_usd=0.0,
            cache_read=int(usage.get("cache_read_input_tokens") or 0),
            cache_write=int(usage.get("cache_creation_input_tokens") or 0),
        )
        if body.get("stop_reason") == "max_tokens":
            raise llm.TruncatedReply("reply cut off by the token limit (max_tokens)", reply)
        if body.get("stop_reason") == "refusal":
            raise llm.Refused(f"{model} declined to answer", reply)
        return reply


_TRANSPORTS = {"codex": CodexTransport(), "claude-cli": ClaudeTransport()}


def transport_for(model: str) -> llm.Transport:
    return _TRANSPORTS[model.split("/", 1)[0]]
