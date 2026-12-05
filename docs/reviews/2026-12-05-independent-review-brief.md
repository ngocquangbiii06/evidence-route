# Independent review brief: Claude-written commits before the locked W3 test run

Reviewer: Codex `full` / `gpt-6.2-astra` (`reasoningEffort: xhigh`). The reviewer must be a different model family from the author (Claude). Playbook §6 applies: **read-only**.

## Rules

- Do not edit code, tests or config. Only write your report to `tmp/review/codex-findings.md`. `tmp/` is gitignored, so create the folder if it is missing.
- Never open, list or hash anything under `eval/private/`. That is the sealed held-out test set; reading it voids the experiment.
- Never read or print `.env`, and do not make network or live LLM calls. The unit tests are offline.
- Stay on branch `feat/w1-w4`. Do not commit, push or switch branches.
- Use PowerShell 5.1 syntax (no `&&`).

## What to review

Three commits, all written by Claude with no independent review yet:

| Commit | What it does |
|---|---|
| `bf90cba` | Rules emit an `EV_CALC_ewallet_premises_*` evidence item listing each premise with its source (receipt / user_stated / receipt_inferred). Derived e-wallet claims cite it, and the trace UI shows it. |
| `d06959f` | `AnthropicLLMClient` (`src/evidence_route/orchestrator/anthropic_llm.py`) implements the `LLMClient` protocol on the Anthropic Messages API (Claude Haiku 5.5). Adds provider and key resolution in `llm.py`, and runner wiring in `eval/runner.py`. |
| `e28c356` | The decomposer canonicalizes loosely spelled BI args from the LLM plan: `channel: "EWallet"` → `filters: {"Channel": ["EWallet"]}`, `start_date` → `start`, and scalar values become lists. It rejects keys it cannot map, and restores deterministic BI subtasks when an LLM BI subtask is rejected. The decomposer prompt now states the exact BI arg contract. |

Inspect with `git show bf90cba`, `git show d06959f` and `git show e28c356`, plus whatever surrounding code you need.

Narrow tests (offline):

```powershell
$env:TEMP = "$env:LOCALAPPDATA\Temp"; $env:TMP = "$env:LOCALAPPDATA\Temp"; .\.venv\Scripts\python.exe -m pytest -q tests/unit/test_anthropic_llm.py tests/unit/test_router_decomposer.py tests/unit/test_verifier_rules.py
```

## Review focus

The next step is a one-shot locked test run: 100 cases, variants M/S/K, live on `claude-haiku-5-5`. Anything that would make that result wrong, unfair between variants, or unreproducible matters most.

1. **`d06959f` adapter correctness**
   - **Message conversion:** check system joining, merging consecutive tool messages into one user turn of `tool_result` blocks, and replaying raw assistant blocks (thinking + `tool_use`) keyed by tool-call ids. Can a sequence produce an invalid request, such as an empty assistant turn being dropped, or a `tool_result` without its matching `tool_use`?
   - **Structured output:** check the json_schema `output_config` path vs the prompt-JSON fallback (`_schema_has_open_object`), and what happens when the reply is unparseable.
   - **Replay cache:** check that the key covers provider/model/effort/max_tokens. Could a cache hit serve a reply recorded under a different prompt or schema? Are secrets scrubbed from errors and recorded replays?
   - **Provider and key resolution** (`resolve_llm_provider`, `resolve_llm_api_key`, `build_default_llm_client`, `build_locked_llm_client`): can a locked live run silently fall back to offline or replay-only, or mix providers?
   - **Cost:** check pricing, cache-token accounting and the long-prompt tier in `_estimate_cost_usd`.
   - **Comparability:** Claude rejects `temperature`, so none is sent, but `build_locked_llm_client` still documents and records "locked temperature=0.0". Is that claim now misleading for this provider? Is anything else non-deterministic that would differ between M, S and K?
2. **`e28c356` plan sanitizer**
   - Can `_canonicalize_bi_args` widen or change the segment the user asked for: wrong dimension, wrong value mapping, or a dropped filter?
   - Can restoring fallback BI subtasks add a subtask whose period or filters conflict with the LLM's valid ones? Could that extra BI evidence then be picked up by a rule, for example `receipt_to_segment_revenue_ratio` or `dpl_cross_border_penalty_cap`, giving a wrong derived number?
   - Does the prompt change encode anything specific to individual dev cases rather than the tool contract?
3. **`bf90cba` premise evidence**
   - Are the premise sources correct on every e-wallet branch?
   - Does an evidence item with `value=None` cited by a derived claim interact badly with the verifier or `finding_validation`?
   - Does the UI regex mis-parse any premise quote?

Out of scope: style nits, code outside these commits unless a focus item depends on it, and anything needing the test set.

## Report format (`tmp/review/codex-findings.md`)

A table with the columns `ID | Severity | File:line | Finding | How to reproduce | Suggested fix`.

- **P0:** would invalidate or bias the locked test result, leak a secret, or touch the test set.
- **P1:** wrong behavior on a plausible input.
- **P2:** minor or robustness issues.

End with one line: `Verdict: OK to run locked test` or `Verdict: fix P0/P1 first`. "No findings" is a valid result.
