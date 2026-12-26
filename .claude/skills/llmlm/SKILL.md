---
name: llmlm
description: House rules for llmlm, the shared model-call library the lm repos import (transport, price cache, estimate, ledger, caps). Use when changing how any tool calls a model, prices a run, or records spend, or when a consumer's tests must run against an llmlm change.
---

# llmlm

llmlm is a library. It has no command line; a tool's own `usage`, `doctor` and
run verbs call it.

- Call a model with a versioned prompt, cached, parsed strictly, under the spend
  caps — `llmlm.llm.Client(root, config, validator=..., schema_loader=...)`,
  then `complete(stage, prompt, variables, tag=...)`
- Run a text call on a subscription instead of a billed API — name the model
  `codex/<model>` (ChatGPT plan, Codex CLI) or `claude-cli/<model>` (Claude
  plan, Claude Code), with an optional effort: `codex/gpt-6-luna/low`
- Use a second model when the first runs out of credits — give `model` a list,
  `["gemini/gemini-3.1-flash-lite", "codex/gpt-6-luna"]`; only no credits or
  too many calls moves on, never another error. What is remembered is in
  `~/.llmlm/unavailable.json` (60 minutes, `[llm].out_of_credits_minutes`);
  delete the file to ask every account again at once
- What would a run cost at the configured model, before spending —
  `Client.estimate(prompt, [variables, ...])`; the prompt's front matter sets
  `expected_output_tokens`
- A model's price, or why a tool's `doctor` warns about prices —
  `llmlm.prices.default().rates(model)`; `.problems(models)`
- Add a model litellm's map lacks or gets wrong — a row in `OVERRIDES`
  (`src/llmlm/prices.py`) with its source page and verified date
- Add a model whose request shape was verified live — a row in `MODEL_PROFILES`
  (`src/llmlm/llm.py`), one exact model string, no wildcard
- A tool's month of spend for its `usage` verb —
  `llmlm.usage.tool_spend(name, ledger_folder, settings_file, "YYYY-MM")`
- Render one image, on the ChatGPT subscription through Codex or on an API —
  `llmlm.images.generate_image("codex/chatgpt" | "gemini/..." | "openai/...", prompt, images=[...], size=...)`;
  to fall back in a stated order,
  `llmlm.images.render([models...], prompt, ...)`
  returns `(bytes, model_that_drew)`; record
  `llmlm.images.usage_line(model, tag, size=..., quality=...)`
- What one image costs — `llmlm.image_prices.price(model, size, quality)`
  (None when unpriced); add a price as a row with its source page and verified
  date
- Keep a character looking the same across rendered pictures (plates as
  references, candidate names, the record inside each image, the model-and-size
  pin) — `llmlm.cast`:
  `render(folder, slug, Request(...), [Character(slug, plate)], resolve_pin(ensure_pin(folder, model, size)), Settings(series=..., prefix=...))`;
  the caller keeps its own picks
- Let the owner pick among candidate images on a host app's own page (no server
  here) — `llmlm.picker`:
  `render(Page(title, back_text, back_url, post_url, [Choice(id, title, [Candidate(file, url)], picks=..., several=...)]))`
  for the HTML, `static_file(name)` for `picker.css` and `picker.js`,
  `read_reply(body, page)` for the posted picks and notes or its problems as
  sentences; the host records them. Example host: `tests/picker_example_host.py`
- Run the consumers' tests against this working tree —
  `tools/check-consumers.sh [name ...]` (also the pre-push hook). Local runs
  install nothing, so they are safe from a worktree; never `pip install -e` a
  worktree of llmlm into a tool's venv, because every live tool then runs from
  that folder

- Tests never call a model or the network: the scripted transport
  (`<dir>/<stage>/<tag>.json`) or a recorded cache directory serves replies. A
  test that prices anything builds
  `llmlm.prices.Prices(tmp_path / "prices.json", fetch=...)`; the machine-wide
  cache under `~/.llmlm/` is never read by a test.
- The reply-cache key (`payload_sha256`) never changes.
- A changed `MODEL_PROFILES` or `OVERRIDES` row names its verification (page and
  date) in a comment.
- The launcher for checks is `.venv/bin/pytest` in this checkout.

## Secrets

Set by the owner, never by an agent (metalm `operations.md#repo-secrets`). Check
with `gh secret list --repo nagarkar/llmlm`.

- `CONSUMERS_TOKEN` — Scope: fine-grained PAT, Contents read-only on the eight
  consumer repos in `consumers.toml`, with an expiry; Read by:
  `.github/workflows/consumers.yml` (`tools/check-consumers.sh --ci`); Set:
  `gh secret set CONSUMERS_TOKEN --repo nagarkar/llmlm`, value pasted at the
  prompt; create it at https://github.com/settings/personal-access-tokens

Keys in the tools' own `.env` files are the owner's too. An **Anthropic
organization key** (one that belongs to no single workspace) also needs the
workspace named on every call, or Anthropic answers with an error about the
workspace id. Beside `ANTHROPIC_API_KEY` the `.env` carries:

```
ANTHROPIC_CUSTOM_HEADERS=anthropic-workspace-id:<workspace id>
```

The id (`wrkspc_…`, not a secret) is on
https://platform.claude.com/settings/workspaces: ask the owner to open the
workspace and copy it. Anthropic's SDK reads the variable itself; llmlm passes
it to litellm, which does not (`custom_headers` in `src/llmlm/llm.py`).

## Merging

- Merge once the change is tested: the full suite and the consumer
  gate pass, and a change to a page has been tried in a browser. No
  word from the owner is needed. The owner decided this on 2026-12-20:
  "Once you test it, you can merge it."

## Rulings

- Every mention of a ruling in a message links inline to the document that
  records it: a markdown link whose target is the absolute path of the rulings
  file, or the full URL of its Doc tab, on the ruling's id. A ruling named
  without its link is a claim the owner cannot check. Standard for every repo
  skill: metalm `guidelines/requirements.md`, "Capturing owner input" (owner).
