"""A model list (`llmlm.llm`, "A model list"): the next model is used only when the one before it
is out of allowance, and that fact is remembered (`llmlm.availability`)."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from llmlm import availability, llm
from llmlm.llm import Client, OutOfAllowance, RawReply

GEMINI, CODEX, OPENAI = "gemini/gemini-3.1-flash-lite", "codex/gpt-6-luna", "openai/gpt-5.5"
MODELS = [GEMINI, CODEX, OPENAI]
HELLO = [{"role": "user", "content": "hello"}]


class Vendors:
    """Answers with the model's name, or raises what `failing` holds for it."""

    name = "vendors"

    def __init__(self, **failing):
        self.failing = {GEMINI: failing.get("gemini"), CODEX: failing.get("codex"),
                        OPENAI: failing.get("openai")}  # fmt: skip
        self.asked = []

    def send(self, model, messages, params, *, tag):
        self.asked.append(model)
        if self.failing[model] is not None:
            raise self.failing[model]
        return RawReply(text=json.dumps({"by": model}), tokens_in=1, tokens_out=1, cost_usd=0.0)


class Clock:
    now = datetime(2026, 12, 26, tzinfo=UTC)

    def __call__(self):
        return self.now


def empty(model, reason="credits"):
    return OutOfAllowance(f"{model}: nothing left", reason=reason)


@pytest.fixture
def make(tmp_path):
    clock = Clock()
    count = iter(range(100))

    def client(vendors, models=MODELS, **llm_config):
        """A new client each time (a new run), over the same remembered marks."""
        config = {"greeting": {"model": models}, "llm": llm_config, "logs": {}}
        return Client(tmp_path / f"root{next(count)}", config, transport=vendors, clock=clock,
                      availability=availability.Availability(tmp_path / "marks.json",
                                                             clock=clock))  # fmt: skip

    client.clock = clock
    return client


def ask(client, **options):
    return client.complete_messages("greeting", HELLO, tag="t", **options)


def test_the_first_model_answers_while_it_has_credits(make):
    vendors = Vendors()
    assert ask(make(vendors)).model == GEMINI and vendors.asked == [GEMINI]


@pytest.mark.parametrize("reason", ["credits", "rate"])
def test_an_empty_account_hands_over_and_the_reply_and_ledger_name_who_answered(
    make, capsys, reason
):
    client = make(Vendors(gemini=empty(GEMINI, reason)))
    reply = ask(client)
    assert reply.model == CODEX and reply.provenance()["model"] == CODEX
    lines = (client.root / "logs/usage.jsonl").read_text().splitlines()
    assert [json.loads(line)["model"] for line in lines] == [CODEX]
    said = capsys.readouterr().err
    assert f"fallback: using {CODEX}" in said and GEMINI in said


def test_the_next_run_skips_the_empty_account_until_the_mark_expires(make):
    ask(make(Vendors(gemini=empty(GEMINI))))
    later = Vendors()
    assert ask(make(later)).model == CODEX and later.asked == [CODEX]
    make.clock.now += timedelta(minutes=availability.CREDITS_MINUTES + 1)
    recovered = Vendors()
    assert ask(make(recovered)).model == GEMINI


def test_how_long_credits_are_remembered_is_a_setting(make):
    ask(make(Vendors(gemini=empty(GEMINI)), out_of_credits_minutes=5))
    make.clock.now += timedelta(minutes=6)
    assert ask(make(Vendors())).model == GEMINI


def test_two_empty_accounts_reach_the_third(make):
    vendors = Vendors(gemini=empty(GEMINI), codex=empty(CODEX))
    assert ask(make(vendors)).model == OPENAI and vendors.asked == MODELS


def test_when_all_are_marked_they_are_asked_again_and_a_success_clears_the_mark(make):
    every = Vendors(gemini=empty(GEMINI), codex=empty(CODEX), openai=empty(OPENAI))
    with pytest.raises(OutOfAllowance, match="no model has any allowance left") as caught:
        ask(make(every))
    assert all(model in str(caught.value) for model in MODELS)
    assert ask(make(Vendors())).model == GEMINI  # topped up: found at once
    again = Vendors()
    assert ask(make(again)).model == GEMINI and again.asked == [GEMINI]


@pytest.mark.parametrize(
    "failure",
    [
        llm.VendorError("400 malformed request"),
        llm.VendorError("529 overloaded"),
        llm.TruncatedReply("cut off"),
        llm.Refused("declined"),
        llm.NotConfigured("no key"),
        llm.SpendCapReached("cap"),
    ],
)
def test_no_other_failure_falls_back(make, failure):
    vendors = Vendors(gemini=failure)
    with pytest.raises(type(failure)):
        ask(make(vendors))
    assert vendors.asked == [GEMINI]
    assert ask(make(Vendors())).model == GEMINI  # and nothing was remembered


def test_one_model_alone_is_always_asked(make):
    ask(make(Vendors(gemini=empty(GEMINI))))
    vendors = Vendors()
    assert ask(make(vendors, models=GEMINI)).model == GEMINI


@pytest.mark.parametrize("reason", ["credits", "rate"])
@pytest.mark.parametrize("api_key", [None, "test-key"])
def test_a_single_model_success_clears_its_mark_for_later_runs(make, reason, api_key):
    failed = make(Vendors(gemini=empty(GEMINI, reason)))
    assert ask(failed, api_key=api_key).model == CODEX

    recovered = Vendors()
    reply = ask(make(recovered, models=GEMINI), api_key=api_key)
    assert reply.model == GEMINI and not reply.cached
    assert recovered.asked == [GEMINI]

    later = Vendors()
    assert ask(make(later), api_key=api_key).model == GEMINI
    assert later.asked == [GEMINI]


def test_a_reply_cached_for_any_model_of_the_list_is_served_first(make):
    client = make(Vendors(gemini=empty(GEMINI)))
    first = ask(client)
    client.availability.clear(GEMINI)
    client.transport = Vendors()
    again = ask(client)
    assert again.cached and again.model == CODEX and client.transport.asked == []
    assert client.messages_hash("greeting", HELLO) == first.payload_sha256


def test_an_argument_may_be_a_list_too(make):
    vendors = Vendors(openai=empty(OPENAI))
    assert ask(make(vendors, models=GEMINI), model=[OPENAI, CODEX]).model == CODEX


def test_marks_hold_no_key_and_a_new_key_is_not_marked(tmp_path):
    marks = availability.Availability(tmp_path / "marks.json", clock=Clock())
    marks.mark(GEMINI, "secret-one", reason="credits", said="empty")
    assert "secret-one" not in (tmp_path / "marks.json").read_text()
    assert marks.blocked("gemini/another", "secret-one") and not marks.blocked(GEMINI, "two")
    marks.mark(OPENAI, "k", reason="rate", said="slow down")
    assert marks.blocked(OPENAI, "k") and not marks.blocked("openai/another", "k")


@pytest.mark.parametrize("body", ["not json", "[]", '{"codex": 3}', '{"codex": {"until": "x"}}'])
def test_an_unreadable_mark_file_marks_nothing(tmp_path, body):
    (tmp_path / "marks.json").write_text(body)
    assert availability.Availability(tmp_path / "marks.json").blocked(CODEX) is None


def test_the_config_checks_read_a_list():
    config = {"a": {"model": [GEMINI, "x/unknown"]}, "b": {"model": MODELS, "temperature": 0.2}}
    assert ["x/unknown" in line for line in llm.unprofiled_models(config, ("a",))] == [True]
    with pytest.raises(ValueError, match="temperature"):
        llm.check_temperatures(config, ("b",))
    config["b"]["model"] = ["gemini/gemini-2.5-flash", CODEX]
    llm.check_temperatures(config, ("b",))
