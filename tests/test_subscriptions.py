"""Text calls on a subscription (`llmlm.subscriptions`): a fake CLI stands in for the vendor's, so
no test runs a real one."""

import json
import stat
import textwrap

import pytest

from llmlm import images, llm, prices, subscriptions
from llmlm.llm import Client

FAKE_CODEX = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import json, os, re, sys
    from pathlib import Path
    mode = os.environ.get("FAKE_MODE", "ok")
    argv = sys.argv[1:]
    if argv[:2] == ["login", "status"]:
        print("Not logged in" if mode == "signed_out" else "Logged in using ChatGPT")
        sys.exit(1 if mode == "signed_out" else 0)
    config = next(a for a in argv if a.startswith("model_instructions_file="))
    Path(os.environ["FAKE_LOG"]).write_text(json.dumps({
        "argv": argv, "stdin": sys.stdin.read(), "cwd": os.listdir("."),
        "system": Path(json.loads(config.split("=", 1)[1])).read_text(),
        "keys": [k for k in ("CODEX_API_KEY", "OPENAI_API_KEY") if k in os.environ]}))
    print(json.dumps({"type": "item.completed", "item": {"type": "error", "message": "a warning"}}))
    if mode != "ok":
        said = {"limit": "You've hit your usage limit. Try again in 2 hours.",
                "bad_model": "The 'nope' model is not supported."}[mode]
        print(json.dumps({"type": "turn.failed", "error": {"message": said}}))
        sys.exit(1)
    Path(argv[argv.index("-o") + 1]).write_text('{"greeting": "hello"}')
    print(json.dumps({"type": "turn.completed", "usage": {
        "input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 7}}))
    """
)
CODEX = "codex/gpt-6-luna"
MESSAGES = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": [{"type": "text", "text": "Say hello."}]},
]


@pytest.fixture
def fake_codex(tmp_path, monkeypatch):
    binary = tmp_path / "codex"
    binary.write_text(FAKE_CODEX)
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv(images.CODEX_BIN_ENV, str(binary))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "log.json"))
    monkeypatch.setitem(subscriptions._TRANSPORTS, "codex", subscriptions.CodexTransport())
    return lambda: json.loads((tmp_path / "log.json").read_text())


def client(tmp_path, **caps):
    return Client(tmp_path / "root", {"greeting": {"model": CODEX}, "llm": caps, "logs": {}})


def usage_lines(tmp_path):
    return [json.loads(s) for s in (tmp_path / "root/logs/usage.jsonl").read_text().splitlines()]


def test_a_codex_call_runs_with_no_tools_no_api_key_and_the_prompt_on_stdin(
    tmp_path, fake_codex, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "would-bill-a-meter")
    reply = client(tmp_path).complete_messages(
        "greeting", MESSAGES, tag="t", reasoning_effort="low", parse=llm.parse_json_object
    )
    seen = fake_codex()
    assert reply.parsed == {"greeting": "hello"} and reply.model == CODEX
    assert seen["stdin"] == "Say hello." and "Be brief." in seen["system"]
    assert seen["keys"] == [] and seen["cwd"] == []
    assert seen["argv"][seen["argv"].index("-m") + 1] == "gpt-6-luna"
    assert 'model_reasoning_effort="low"' in seen["argv"]
    off = {seen["argv"][i + 1] for i, a in enumerate(seen["argv"]) if a == "--disable"}
    assert off == set(subscriptions.CODEX_FEATURES_OFF)


def test_a_subscription_call_is_cached_costs_nothing_and_ignores_a_reached_cap(
    tmp_path, fake_codex
):
    caller = client(tmp_path, max_usd_per_run=0.0, max_usd_per_day=0.0)
    first = caller.complete_messages("greeting", MESSAGES, tag="t")
    again = caller.complete_messages("greeting", MESSAGES, tag="t")
    assert (first.cost_usd, first.tokens_in, first.cache_read, first.tokens_out) == (0.0, 60, 40, 7)
    assert again.cached and caller.spent_usd == 0.0
    assert [line["kind"] for line in usage_lines(tmp_path)] == ["subscription"] * 2


def test_a_used_up_plan_is_out_of_allowance_and_any_other_failure_is_not(
    tmp_path, fake_codex, monkeypatch
):
    monkeypatch.setenv("FAKE_MODE", "limit")
    with pytest.raises(llm.OutOfAllowance, match="hit your usage limit") as caught:
        client(tmp_path).complete_messages("greeting", MESSAGES, tag="t")
    assert caught.value.reason == "credits"
    monkeypatch.setenv("FAKE_MODE", "bad_model")
    with pytest.raises(llm.VendorError, match="not supported") as caught:
        client(tmp_path).complete_messages("greeting", MESSAGES, tag="t")
    assert not isinstance(caught.value, llm.OutOfAllowance)


def test_a_signed_out_or_missing_cli_is_not_configured(tmp_path, fake_codex, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "signed_out")
    with pytest.raises(llm.NotConfigured, match="codex login"):
        client(tmp_path).complete_messages("greeting", MESSAGES, tag="t")
    monkeypatch.setenv(images.CODEX_BIN_ENV, str(tmp_path / "nope"))
    with pytest.raises(llm.NotConfigured, match="not an executable"):
        client(tmp_path).complete_messages("greeting", MESSAGES, tag="t")


def test_a_picture_is_declined_and_a_conversation_keeps_its_roles():
    with pytest.raises(llm.VendorError, match="text only"):
        subscriptions.split_messages([{"role": "user", "content": [{"type": "image_url"}]}])
    turns = [{"role": r, "content": t} for r, t in (("user", "a"), ("assistant", "b"))]
    assert subscriptions.split_messages(turns) == ("", "[user]\na\n\n[assistant]\nb")


def test_a_subscription_model_prices_to_nothing_and_is_never_unpriced(tmp_path):
    table = prices.Prices(tmp_path / "prices.json", fetch=dict)
    assert table.price_usd(CODEX, 1000, 1000) == 0.0
    assert not [line for line in table.problems([CODEX]) if CODEX in line]


@pytest.mark.parametrize(
    ("suffix", "params", "expected"),
    [
        ("/low", {}, ['model_reasoning_effort="low"']),
        ("/low", {"reasoning_effort": "high"}, ['model_reasoning_effort="high"']),
        ("", {"reasoning_effort": "low"}, ['model_reasoning_effort="low"']),
        ("", {}, []),
    ],
)
def test_codex_passes_the_resolved_effort_to_the_cli(fake_codex, suffix, params, expected):
    subscriptions.CodexTransport().send(CODEX + suffix, MESSAGES, params, tag="t")
    argv = fake_codex()["argv"]
    assert argv[argv.index("-m") + 1] == "gpt-6-luna"
    assert [arg for arg in argv if arg.startswith("model_reasoning_effort=")] == expected


def test_an_effort_in_the_model_string_is_used_unless_the_call_names_one():
    split = subscriptions.model_and_effort
    assert split("codex/gpt-6-luna", {}) == ("gpt-6-luna", "")
    assert split("codex/gpt-6-luna/low", {}) == ("gpt-6-luna", "low")
    assert split("codex/gpt-6-luna/low", {"reasoning_effort": "high"}) == ("gpt-6-luna", "high")


FAKE_CLAUDE = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import json, os, sys
    from pathlib import Path
    Path(os.environ["FAKE_LOG"]).write_text(json.dumps({
        "argv": sys.argv[1:], "stdin": sys.stdin.read(), "cwd": os.listdir("."),
        "env": sorted(k for k in os.environ if k.startswith(("ANTHROPIC_", "CLAUDE")))}))
    body = {"is_error": False, "result": "hello", "stop_reason": "end_turn", "usage": {
        "input_tokens": 3, "cache_creation_input_tokens": 50, "output_tokens": 7}}
    body.update(json.loads(os.environ.get("FAKE_BODY", "{}")))
    print(json.dumps(body))
    sys.exit(1 if body["is_error"] else 0)
    """
)


@pytest.fixture
def fake_claude(tmp_path, monkeypatch):
    binary = tmp_path / "claude"
    binary.write_text(FAKE_CLAUDE)
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv(subscriptions.CLAUDE_BIN_ENV, str(binary))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "log.json"))
    return lambda: json.loads((tmp_path / "log.json").read_text())


def ask_claude(tmp_path):
    return client(tmp_path).complete_messages(
        "greeting", MESSAGES, tag="t", model="claude-cli/haiku/low"
    )


def test_a_claude_call_has_no_tools_and_runs_on_the_cli_s_own_sign_in(
    tmp_path, fake_claude, monkeypatch
):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "CLAUDECODE", "CLAUDE_CODE_SIMPLE"):
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "x")
    reply = ask_claude(tmp_path)
    seen = fake_claude()
    argv = seen["argv"]
    assert reply.raw == "hello" and (reply.cost_usd, reply.cache_write) == (0.0, 50)
    assert seen["stdin"] == "Say hello." and seen["cwd"] == []
    assert seen["env"] == ["CLAUDE_CODE_OAUTH_TOKEN"]
    assert argv[argv.index("--tools") + 1] == "" and "--strict-mcp-config" in argv
    assert argv[argv.index("--model") + 1] == "haiku" and argv[argv.index("--effort") + 1] == "low"
    assert "Be brief." in argv[argv.index("--system-prompt") + 1]
    assert usage_lines(tmp_path)[0]["kind"] == "subscription"


@pytest.mark.parametrize(
    ("body", "raised"),
    [
        ({"is_error": True, "api_error_status": 429, "result": "x"}, llm.OutOfAllowance),
        ({"is_error": True, "result": "You've hit your weekly limit"}, llm.OutOfAllowance),
        ({"is_error": True, "result": "Credit balance is too low"}, llm.OutOfAllowance),
        ({"is_error": True, "result": "Not logged in · Please run /login"}, llm.NotConfigured),
        ({"is_error": True, "api_error_status": 404, "result": "no model"}, llm.VendorError),
        ({"stop_reason": "max_tokens"}, llm.TruncatedReply),
        ({"stop_reason": "refusal"}, llm.Refused),
    ],
)
def test_each_way_claude_can_fail_is_told_apart(tmp_path, fake_claude, monkeypatch, body, raised):
    monkeypatch.setenv("FAKE_BODY", json.dumps(body))
    with pytest.raises(raised) as caught:
        ask_claude(tmp_path)
    assert caught.type is raised


def test_a_reply_that_talks_about_limits_is_a_reply(tmp_path, fake_claude, monkeypatch):
    monkeypatch.setenv("FAKE_BODY", json.dumps({"result": "He hit your usage limit, then /login"}))
    assert "usage limit" in ask_claude(tmp_path).raw


def test_a_missing_claude_cli_is_not_configured(tmp_path, monkeypatch):
    monkeypatch.setenv(subscriptions.CLAUDE_BIN_ENV, str(tmp_path / "nope"))
    with pytest.raises(llm.NotConfigured, match="Claude CLI"):
        ask_claude(tmp_path)
