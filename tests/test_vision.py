"""`llmlm.vision.look`: a fake `codex` executable stands in for the CLI."""

import json
import stat
import textwrap

import pytest

from llmlm import images, vision

PNG = b"\x89PNG\r\n\x1a\nrest"

FAKE = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import json, os, sys
    from pathlib import Path
    mode = os.environ.get("FAKE_CODEX_MODE", "ok")
    if sys.argv[1:3] == ["login", "status"]:
        print("Not logged in" if mode == "signed_out" else "Logged in using ChatGPT")
        sys.exit(1 if mode == "signed_out" else 0)
    argv = sys.argv[1:]
    Path(os.environ["FAKE_CODEX_LOG"]).write_text(json.dumps({
        "argv": argv, "stdin": sys.stdin.read(),
        "schema": json.loads(Path(argv[argv.index("--output-schema") + 1]).read_text()),
        "images": [Path(argv[i + 1]).read_bytes().hex() for i, a in enumerate(argv) if a == "-i"]}))
    if mode == "fail":
        print("boom", file=sys.stderr); sys.exit(2)
    out = Path(argv[argv.index("-o") + 1])
    out.write_text("not json" if mode == "garbled" else json.dumps({"figures": [{"name": "a"}]}))
    """
)

SCHEMA = {
    "type": "object",
    "properties": {"figures": {"type": "array"}},
    "required": ["figures"],
    "additionalProperties": False,
}


@pytest.fixture
def fake_codex(tmp_path, monkeypatch):
    binary = tmp_path / "codex"
    binary.write_text(FAKE)
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    log = tmp_path / "log.json"
    monkeypatch.setenv(images.CODEX_BIN_ENV, str(binary))
    monkeypatch.setenv("FAKE_CODEX_LOG", str(log))
    return lambda: json.loads(log.read_text())


def test_a_look_sends_the_images_and_schema_and_returns_the_answer(fake_codex):
    traced = []
    got = vision.look("Where are the heads?", [PNG], SCHEMA, on_trace=traced.append)
    assert got == {"figures": [{"name": "a"}]}
    sent = fake_codex()
    assert sent["schema"] == SCHEMA
    assert sent["images"] == [PNG.hex()]
    assert "read-only" in sent["argv"] and "--ephemeral" in sent["argv"]
    assert sent["stdin"].startswith("Where are the heads?")
    assert "answer from the images" in sent["stdin"]
    assert traced[0]["ok"] and traced[0]["images_in"] == 1


@pytest.mark.parametrize(
    "mode, says", [("signed_out", "not signed in"), ("fail", "exit 2"), ("garbled", "not JSON")]
)
def test_a_look_that_fails_says_why(fake_codex, monkeypatch, mode, says):
    monkeypatch.setenv("FAKE_CODEX_MODE", mode)
    traced = []
    with pytest.raises(vision.VisionError, match=says):
        vision.look("q", [PNG], SCHEMA, on_trace=traced.append)
    assert traced[0]["ok"] is False and says in traced[0]["error"]


def test_a_look_needs_an_image():
    with pytest.raises(vision.VisionError, match="at least one image"):
        vision.look("q", [], SCHEMA)


def test_a_missing_codex_binary_is_a_vision_error(tmp_path, monkeypatch):
    missing = tmp_path / "missing-codex"
    monkeypatch.setenv(images.CODEX_BIN_ENV, str(missing))
    traced = []
    with pytest.raises(vision.VisionError, match="not an executable file") as caught:
        vision.look("q", [PNG], SCHEMA, on_trace=traced.append)
    assert str(missing) in str(caught.value)
    assert isinstance(caught.value.__cause__, images.ImageError)
    assert len(traced) == 1
    assert traced[0]["ok"] is False
    assert traced[0]["error"] == str(caught.value)
