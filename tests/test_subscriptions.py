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


def test_an_effort_in_the_model_string_is_used_unless_the_call_names_one():
    split = subscriptions.model_and_effort
    assert split("codex/gpt-6-luna", {}) == ("gpt-6-luna", "")
    assert split("codex/gpt-6-luna/low", {}) == ("gpt-6-luna", "low")
    assert split("codex/gpt-6-luna/low", {"reasoning_effort": "high"}) == ("gpt-6-luna", "high")
