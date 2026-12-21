"""The Codex route and the fallback helper (`src/llmlm/images.py`): a fake `codex` executable
stands in for the CLI, so no test runs the real one."""

import json
import os
import stat
import textwrap

import pytest

from llmlm import images, schemas

PNG = b"\x89PNG\r\n\x1a\nrest"
JPG = b"\xff\xd8\xffrest"

FAKE = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import json, os, sys, time
    from pathlib import Path
    mode = os.environ.get("FAKE_CODEX_MODE", "ok")
    log = Path(os.environ["FAKE_CODEX_LOG"])
    if sys.argv[1:3] == ["login", "status"]:
        if mode == "signed_out":
            print("Not logged in"); sys.exit(1)
        if mode == "apikey":
            print("Logged in using an API key - sk-***"); sys.exit(0)
        print("Logged in using ChatGPT"); sys.exit(0)
    stdin = sys.stdin.read()
    refs = [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "-i"]
    log.write_text(json.dumps({"argv": sys.argv[1:], "stdin": stdin, "refs": [
        Path(r).read_bytes().hex() for r in refs], "keys": sorted(
        k for k in ("CODEX_API_KEY", "OPENAI_API_KEY") if k in os.environ)}))
    print(json.dumps({"type": "thread.started", "thread_id": "01thread"}))
    home = Path(os.environ["CODEX_HOME"]) / "generated_images"
    if mode == "ok":
        Path("out.png").write_bytes(b"\\x89PNG\\r\\n\\x1a\\ndrawn")
    elif mode in ("generated", "other_session", "empty"):
        folder = home / ("01thread" if mode != "other_session" else "01other")
        folder.mkdir(parents=True, exist_ok=True)
        body = b"" if mode == "empty" else b"\\x89PNG\\r\\n\\x1a\\nfromhome"
        (folder / "ig_1.png").write_bytes(body)
    elif mode == "sleep":
        time.sleep(5)
    elif mode == "limit":
        print(json.dumps({"type": "error", "message": "You've hit your usage limit."}))
        sys.exit(1)
    """
)


@pytest.fixture
def fake_codex(tmp_path, monkeypatch):
    binary = tmp_path / "codex"
    binary.write_text(FAKE)
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "log.json"
    monkeypatch.setenv(images.CODEX_BIN_ENV, str(binary))
    monkeypatch.setenv("FAKE_CODEX_LOG", str(log))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    return lambda: json.loads(log.read_text())


def test_codex_renders_with_the_refs_as_files_and_the_prompt_on_stdin(fake_codex, monkeypatch):
    monkeypatch.setenv("CODEX_API_KEY", "would-bill-a-meter")
    monkeypatch.setenv("OPENAI_API_KEY", "would-bill-a-meter")
    out = images.generate_image("codex/chatgpt", "a man in a thobe", images=[PNG, JPG], size="1:1")
    assert out == b"\x89PNG\r\n\x1a\ndrawn"
    seen = fake_codex()
    assert seen["argv"][:6] == ["exec", "--json", "--skip-git-repo-check", "--sandbox",
                                "workspace-write", "-i"]  # fmt: skip
    assert seen["argv"][-1] == "-" and seen["argv"].count("-i") == 2
    assert seen["refs"] == [PNG.hex(), JPG.hex()]
    assert "a man in a thobe" in seen["stdin"] and "1:1" in seen["stdin"]
    assert (
        "do not write code" in seen["stdin"] and "do not read the imagegen skill" in seen["stdin"]
    )
    assert "add no new creative requirements" in seen["stdin"] and "120000" in seen["stdin"]
    assert seen["keys"] == []  # the plan, never an API key


def test_a_relative_codex_binary_still_runs_from_the_scratch_folder(fake_codex, monkeypatch):
    binary = os.environ[images.CODEX_BIN_ENV]
    monkeypatch.chdir(os.path.dirname(binary))
    monkeypatch.setenv(images.CODEX_BIN_ENV, "./codex")
    assert images.generate_image("codex/x", "draw") == b"\x89PNG\r\n\x1a\ndrawn"


def test_codex_falls_back_to_the_newest_file_in_generated_images(fake_codex, monkeypatch):
    monkeypatch.setenv("FAKE_CODEX_MODE", "generated")
    assert images.generate_image("codex/x", "draw") == b"\x89PNG\r\n\x1a\nfromhome"


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("signed_out", "not signed in"),
        ("limit", r"exit 1.*usage limit"),
        ("silent", "without producing an image"),
        ("apikey", "not signed in with ChatGPT"),
        ("other_session", "without producing an image"),
        ("empty", "without producing an image"),
    ],
)
def test_codex_failures_are_one_sentence(fake_codex, monkeypatch, mode, message):
    monkeypatch.setenv("FAKE_CODEX_MODE", mode)
    with pytest.raises(images.ImageError, match=message):
        images.generate_image("codex/x", "draw")


def test_a_codex_timeout_is_an_image_error(fake_codex, monkeypatch):
    monkeypatch.setenv("FAKE_CODEX_MODE", "sleep")
    with pytest.raises(images.ImageError, match="timed out after 1 s"):
        images.generate_image("codex/x", "draw", timeout=1)


def test_a_missing_codex_binary_is_named(tmp_path, monkeypatch):
    monkeypatch.setenv(images.CODEX_BIN_ENV, str(tmp_path / "nope"))
    with pytest.raises(images.ImageError, match="not an executable"):
        images.generate_image("codex/x", "draw")
    monkeypatch.delenv(images.CODEX_BIN_ENV)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(images, "CODEX_APP_BIN", str(tmp_path / "absent"))
    with pytest.raises(images.ImageError, match="Codex CLI is not installed"):
        images.codex_bin()


def test_render_skips_a_failing_model_and_names_the_one_that_drew(fake_codex, monkeypatch):
    monkeypatch.setenv("FAKE_CODEX_MODE", "signed_out")
    skipped = []

    def generation(**kwargs):
        import base64

        return {"data": [{"b64_json": base64.b64encode(PNG).decode()}]}

    blob, model = images.render(
        ["codex/x", "openai/dall-e-3"],
        "draw",
        image_generation=generation,
        on_skip=lambda name, error: skipped.append((name, str(error))),
    )
    assert (blob, model) == (PNG, "openai/dall-e-3")
    assert skipped[0][0] == "codex/x" and "not signed in" in skipped[0][1]


def test_render_raises_naming_every_failure(fake_codex, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_CODEX_MODE", "signed_out")
    with pytest.raises(images.ImageError, match=r"codex/x: .*; gemini/y: .*GEMINI_API_KEY"):
        images.render(["codex/x", "gemini/y"], "draw", key="")
    assert "skipped image model codex/x" in capsys.readouterr().err
    with pytest.raises(images.ImageError, match="at least one"):
        images.render([], "draw")


def test_a_codex_ledger_line_is_zero_on_the_subscription():
    line = images.usage_line("codex/chatgpt", "panel-1")
    assert line["cost_usd"] == 0.0 and line["kind"] == "subscription"
    schemas.validate("usage_line", line | {"at": "2026-12-19T00:00:00Z"})


def test_api_ledger_lines_carry_the_table_price_or_null():
    gemini = images.usage_line("gemini/gemini-3.1-flash-lite-image", "t", size="16:9")
    assert gemini["cost_usd"] == 0.0336 and gemini["kind"] == "api"
    openai = images.usage_line("openai/gpt-image-2", "t", size="1024x1536", quality="high")
    assert round(openai["cost_usd"], 3) == 0.165
    assert images.usage_line("openai/gpt-image-2", "t", size="1024x1536")["cost_usd"] is None
    assert images.usage_line("stability/sd", "t")["cost_usd"] is None


def _rollout(home, thread):
    folder = home / "sessions" / "2026" / "12" / "21"
    folder.mkdir(parents=True, exist_ok=True)
    rows = [
        {"timestamp": "2026-12-21T16:50:04.000Z", "type": "session_meta", "payload": {}},
        {
            "timestamp": "2026-12-21T16:50:10.500Z",
            "type": "response_item",
            "payload": {
                "type": "custom_tool_call",
                "call_id": "c1",
                "input": 'await tools.image_gen__imagegen({prompt:"a \\"bold\\" ink panel"})',
            },
        },
        {
            "timestamp": "2026-12-21T16:50:11.500Z",
            "type": "response_item",
            "payload": {
                "type": "custom_tool_call_output",
                "call_id": "c1",
                "output": "Script running with cell ID 1",
            },
        },
        {
            "timestamp": "2026-12-21T16:50:13.000Z",
            "type": "response_item",
            "payload": {"type": "function_call", "call_id": "c2", "arguments": '{"cell_id":"1"}'},
        },
        {
            "timestamp": "2026-12-21T16:50:40.500Z",
            "type": "response_item",
            "payload": {
                "type": "function_call_output",
                "call_id": "c2",
                "output": [{"type": "input_text", "text": "Script completed"}],
            },
        },
        {"timestamp": "2026-12-21T16:50:42.000Z", "type": "event_msg", "payload": {}},
    ]
    (folder / f"rollout-2026-12-21T08-50-04-{thread}.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows)
    )


def test_a_codex_render_is_traced_from_its_own_session_log(fake_codex, tmp_path):
    _rollout(tmp_path / "codex-home", "01thread")
    seen = []
    images.generate_image("codex/x", "draw", images=[PNG], on_trace=seen.append)
    (line,) = seen
    assert line["ok"] and line["model"] == "codex/x" and line["codex_thread"] == "01thread"
    assert line["images_in"] == 1 and line["bytes_in"] == len(PNG)
    assert line["before_image_seconds"] == 6.5 and line["image_seconds"] == 30.0
    assert line["after_image_seconds"] == 1.5 and line["codex_seconds"] == 38.0
    assert line["image_prompt"] == 'a "bold" ink panel' and line["codex_tool_calls"] == 2
    assert line["codex_checks"] == 1


def test_a_failed_render_is_traced_too_and_a_broken_callback_breaks_nothing(
    fake_codex, monkeypatch
):
    monkeypatch.setenv("FAKE_CODEX_MODE", "limit")
    seen = []
    with pytest.raises(images.ImageError):
        images.generate_image("codex/x", "draw", on_trace=seen.append)
    assert seen[0]["ok"] is False and "usage limit" in seen[0]["error"]
    monkeypatch.setenv("FAKE_CODEX_MODE", "ok")

    def broken(_line):
        raise ValueError("trace sink down")

    assert images.generate_image("codex/x", "draw", on_trace=broken).endswith(b"drawn")


def test_a_direct_or_native_image_call_is_found_by_name(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    folder = tmp_path / "sessions" / "2026" / "12" / "21"
    folder.mkdir(parents=True)

    def log(thread, rows):
        (folder / f"rollout-x-{thread}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))

    start = {"timestamp": "2026-12-21T16:50:00.000Z", "payload": {}}
    log("direct", [start,
        {"timestamp": "2026-12-21T16:50:05.000Z", "payload": {
            "type": "function_call", "name": "image_gen", "call_id": "c",
            "arguments": json.dumps({"prompt": "a padre"})}},
        {"timestamp": "2026-12-21T16:50:35.000Z", "payload": {
            "type": "function_call_output", "call_id": "c", "output": "saved"}},
        {"timestamp": "2026-12-21T16:50:36.000Z", "payload": {}}])  # fmt: skip
    got = images._codex_trace("direct")
    assert got["image_seconds"] == 30.0 and got["image_prompt"] == "a padre"
    log("native", [start,
        {"timestamp": "2026-12-21T16:50:40.000Z", "payload": {
            "type": "image_generation_call", "revised_prompt": "a monk"}},
        {"timestamp": "2026-12-21T16:50:42.000Z", "payload": {}}])  # fmt: skip
    got = images._codex_trace("native")
    assert got["image_done_seconds"] == 40.0 and got["image_prompt"] == "a monk"


def test_a_timed_out_codex_render_keeps_its_thread(fake_codex, monkeypatch):
    monkeypatch.setenv("FAKE_CODEX_MODE", "sleep")
    seen = []
    with pytest.raises(images.ImageError, match="timed out"):
        images.generate_image("codex/x", "draw", timeout=1, on_trace=seen.append)
    assert seen[0]["ok"] is False


def test_any_failure_is_traced_as_failed(monkeypatch):
    def boom(*_args, **_kw):
        raise KeyError("no such thing")

    monkeypatch.setattr(images, "_generate", boom)
    seen = []
    with pytest.raises(KeyError):
        images.generate_image("gemini/x", "draw", on_trace=seen.append)
    assert seen[0]["ok"] is False and "no such thing" in seen[0]["error"]
