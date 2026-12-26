"""Availability: which models' accounts have nothing left right now, remembered across runs.

One machine-wide file (`STATE_PATH`, `~/.llmlm/unavailable.json`, beside the price cache), because
the fact is about the account and every tool on this machine spends from the same ones. A mark says
why, until when, and what the vendor said. An expired mark is ignored, so an account is tried again
by itself; a call that succeeds removes its mark. An unreadable file counts as empty.

A mark is kept under the account for credits (`gemini#<8 hex of the key's sha256>`, or the CLI's
name) and under the account and model for a rate limit, which vendors set per model.

Never imports: llm, ledger, usage.

Terms:
- **availability mark**: the remembered fact that an account is out of credits or rate-limited,
  with its expiry.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

from . import clock as clock_mod
from .files import write_atomic

STATE_PATH = Path.home() / ".llmlm" / "unavailable.json"
CREDITS_MINUTES = 60  # an account out of credits is asked again after this
RATE_MINUTES = 5  # too many calls: the vendors' windows are a minute, or a day


@dataclass(frozen=True, slots=True)
class Mark:
    reason: str  # "credits" | "rate"
    until: str  # ISO, UTC
    said: str


def account(model: str, api_key: str = "") -> str:
    """The account a model's calls are paid from. The key itself is never written."""
    vendor = model.split("/", 1)[0]
    return f"{vendor}#{hashlib.sha256(api_key.encode()).hexdigest()[:8]}" if api_key else vendor


class Availability:
    """`path` None keeps the marks in memory only (a scripted client, a test)."""

    def __init__(self, path: Path | None, *, clock: clock_mod.Clock = clock_mod.utc_now):
        self.path = path
        self.clock = clock
        self._memory: dict[str, dict] = {}

    def _read(self) -> dict[str, dict]:
        if self.path is None:
            return dict(self._memory)
        try:
            marks = json.loads(self.path.read_text("utf-8"))
        except (OSError, ValueError):
            return {}
        return marks if isinstance(marks, dict) else {}

    def _write(self, marks: dict[str, dict]) -> None:
        self._memory = marks
        if self.path is not None:
            try:
                write_atomic(self.path, json.dumps(marks, indent=1, sort_keys=True))
            except OSError:
                return  # best effort: the next call finds out again

    @staticmethod
    def _keys(model: str, api_key: str) -> tuple[str, str]:
        paid_from = account(model, api_key)
        return paid_from, f"{paid_from} {model}"

    def blocked(self, model: str, api_key: str = "") -> Mark | None:
        """The live mark on this model or its account, or None."""
        marks, now = self._read(), self.clock()
        for key in self._keys(model, api_key):
            try:
                mark = Mark(**marks[key])
                if datetime.fromisoformat(mark.until.replace("Z", "+00:00")) > now:
                    return mark
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
        return None

    def mark(
        self, model: str, api_key: str = "", *, reason: str, said: str, minutes: float | None = None
    ) -> Mark:
        if minutes is None:
            minutes = CREDITS_MINUTES if reason == "credits" else RATE_MINUTES
        until = clock_mod.iso(self.clock() + timedelta(minutes=minutes))
        made = Mark(reason, until, said[:300])
        per_account, per_model = self._keys(model, api_key)
        key = per_account if reason == "credits" else per_model
        self._write(self._read() | {key: asdict(made)})
        return made

    def clear(self, model: str, api_key: str = "") -> None:
        marks = self._read()
        left = {k: v for k, v in marks.items() if k not in self._keys(model, api_key)}
        if left != marks:
            self._write(left)
