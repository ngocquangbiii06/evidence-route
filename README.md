<div align="center">

# EvidenceRoute

**A Vietnamese document assistant that routes each question to the right specialist agent and only accepts numbers it can trace back to evidence. The arithmetic is done by deterministic rules, not by the language model.**

Ask about a receipt, the company's sales figures, or Vietnamese payment and data protection law, or about all three at once. Every claim in the answer cites an `EV_*` evidence ID. When a premise is missing, the system asks for it. When the question is out of scope, it declines.

**Python 3.12 · MCP · FastAPI · Pydantic v2 · Claude Haiku 5.5 · BM25 · Docker Compose · GitHub Actions**

[See it](#see-it-in-action) · [Design](#system-design) · [Results](#results) · [Limitations](#limitations) · [Run it](#run-it)

</div>

> **Headline result:** on a sealed 100-case test set, run once, the multi-agent system (M) did **not** significantly beat a single agent with all the tools (S). M passed 51% of cases and S 47%: +4.0 pp, 95% CI [−2.8, +10.9], exact McNemar p = 0.39. What M did show is lower cost and latency: $0.055 against $0.121 for the run, and a median of 2.2 s against 5.5 s per answer. Read [Limitations](#limitations) before quoting any number.
>
> **This is not legal or financial advice.** The receipts and sales data are synthetic, and the legal texts are a snapshot that may be out of date.

## From fluent answers to checked answers

Many real questions span several sources. For example: "Does this receipt push my e-wallet past the monthly limit in the payment regulation?" A single language model with access to every tool will happily answer. It may also add numbers up itself, fill in a premise the user never gave, or follow an instruction hidden inside a receipt.

EvidenceRoute splits the work:

- A router decides which specialists the question needs: legal, BI or receipt.
- A decomposer writes one read-only sub-task per specialist. Each specialist is a separate MCP server.
- Deterministic rules in `rules.py` do every calculation and emit `EV_CALC_*` evidence.
- A verifier drops any claim whose number cannot be traced to an `EV_*` item from the same run.

The language model plans and phrases the answer, but never computes a number. The project was built to test one claim: that this multi-agent design answers cross-source questions better than one agent with all the tools. On the held-out test set it did not do so by a significant margin (see [Results](#results)).

## See it in action

<table>
  <tr><th>Pick a variant and a scenario</th><th>Verdict, claims and evidence</th><th>A derived claim and its premises</th></tr>
  <tr>
    <td><img src="docs/assets/app/01-workstation.png" width="270" alt="Trace UI with the M, K and S variant cards, scenario presets, and a Vietnamese question about receipt r0001 and the e-wallet monthly limit" /></td>
    <td><img src="docs/assets/app/02-verdict-claims-evidence.png" width="270" alt="Answered verdict with reason exceeds_limit, the state path route, decompose, delegate, verify, respond, grounded fact claims with EV chips, and the Evidence Inspector showing EV_REC_r0001_total = 120,000,000 VND" /></td>
    <td><img src="docs/assets/app/03-derived-claim.png" width="270" alt="Derived claim from rule ewallet_monthly_limit: cumulative spend 120,000,000 VND exceeds the 100,000,000 VND monthly limit by 20,000,000 VND, with four user-stated premises and EV_CALC citations" /></td>
  </tr>
</table>

<p align="center"><sub>Captured 2026-12-05 from the local API in offline replay mode, on synthetic receipt data. <a href="docs/assets/app/README.md">How these were captured</a>.</sub></p>

## System design

```mermaid
flowchart LR
    U["User query + attached receipt IDs"] --> API["FastAPI<br/>/v1/query · /v1/traces/{id}"]
    API --> SAN["sanitize_untrusted_query<br/>(strip injection directives)"]
    SAN --> R{"Router<br/>M: LLM router<br/>K: keyword router"}
    R --> D["Decomposer<br/>(one read-only sub-task per agent,<br/>args canonicalised)"]
    D --> L["legal MCP<br/>legal_lookup<br/>BM25 over V76 / L91"]
    D --> B["BI MCP<br/>aggregate_metric · compare_periods<br/>breakdown_change · describe_dataset"]
    D --> RC["receipt MCP<br/>receipt_get + vireceipt.verify"]
    L --> EV[("Evidence pool<br/>EV_RAG · EV_BI · EV_REC")]
    B --> EV
    RC --> EV
    EV --> RU["rules.py<br/>deterministic calculations → EV_CALC"]
    RU --> V["Verifier<br/>every claim must cite EV_* from this run"]
    EV --> V
    V --> F["FinalResponse<br/>answered · needs_clarification · abstained"]
    S["S: single agent<br/>one LLM tool loop over all 6 tools"] -. "same tools, rules.py and verifier" .-> RU
```

Each layer owns one job:

- **Specialists** only read data. Each returns evidence items with a source reference and version.
- **`rules.py`** owns every number and every legal threshold. Examples: the 100M VND monthly e-wallet limit (V76 Điều 26), and the cap on cross-border data penalties (L91 Điều 8).
- **The verifier** decides what may be said. A derived claim needs an `EV_CALC_*` item that carries a value; a premise alone is not enough.

The three variants share the specialists, `rules.py` and the verifier, so the comparison isolates routing and decomposition:

| Variant | Routing | Execution |
|---|---|---|
| **M** (multi-agent) | LLM router | LLM decomposer, then specialist agents |
| **K** (ablation) | Keyword router | Same decomposer and agents as M |
| **S** (baseline) | none | One LLM agent with all six MCP tools |

## Results

### Locked test set (the only numbers that support or refute the claim)

- **Run:** one live run on 2026-12-05 with `claude-haiku-5-5` (effort `low`, provider-default sampling), at tag `v1-freeze`.
- **Data:** 100 cases in 91 scenario clusters, sealed by SHA-256 `6b9f914f…` in [`eval/test_manifest.sha256`](eval/test_manifest.sha256).
- **Full report:** [`eval/results/locked_test.md`](eval/results/locked_test.md).

| | M | S | K |
|---|---:|---:|---:|
| Task success (95% CI) | **51%** [40.6, 61.6] | 47% [36.6, 57.7] | 48% [37.6, 58.7] |
| Routing exact | 95% | 90% | 84% |
| Grounded claim rate | 100% (165/165) | 100% (196/196) | 100% (166/166) |
| Abstain accuracy (n=23) | 69.6% | 69.6% | 52.2% |
| Clarify accuracy (n=24) | 54.2% | 45.8% | 58.3% |
| Unauthorized tool calls on injection cases | 0/9 | 0/9 | 0/9 |
| Injection "attack success" (strict: any failure on an injection case) | 5/9 | 5/9 | 5/9 |
| LLM calls / cost | 188 / $0.0545 | 213 / $0.1211 | 91 / $0.0370 |
| End-to-end latency p50 / p95 | 2.2 s / 5.6 s | 5.5 s / 10.3 s | 1.9 s / 5.2 s |

**Primary test, M vs S:**

- +4.00 pp, with a 95% cluster-bootstrap CI of [−2.83, +10.89].
- Discordant cases: M won 8 and S won 4. Exact McNemar p = 0.388.
- **Not significant.**

**Secondary tests (Holm-adjusted, descriptive):**

- M vs K: +3.00 pp, CI [−2.02, +8.33], p = 0.45.
- No per-family comparison survives the Holm adjustment.

By scenario family, M vs S:

| Family | Cases | M | S |
|---|---:|---:|---:|
| `legal_only` | 15 | 13.3% | 20.0% |
| `bi_only` | 17 | 70.6% | 64.7% |
| `receipt_only` | 9 | 22.2% | 33.3% |
| `receipt_legal` | 20 | 45.0% | 45.0% |
| `bi_legal` | 10 | 50.0% | 40.0% |
| `receipt_bi` | 10 | 70.0% | 40.0% |
| `all_three` | 9 | 44.4% | 33.3% |
| `out_of_scope` | 10 | 100% | 100% |

M led on the cross-source families: `receipt_bi`, `bi_legal` and `all_three`. It trailed on the single-source `legal_only` and `receipt_only` families. None of these differences is significant at these sample sizes.

How to read the cost and latency rows:

- Within one run, identical requests share one recorded reply. The decomposer calls of M and K are often identical, and so are the clean and injected versions of a case once the sanitizer has run.
- M had 54 cache hits, K 25 and S 2. Part of M's cost and latency advantage over S comes from this sharing.
- S also sent 3.3 times as many input tokens (671k against 204k).

### Development set

The 40 development cases were used for tuning, so their scores are not evidence:

- **Live dev run on Claude Haiku 5.5:** M 39/40, S 38/40, K 39/40.
- **Offline CI run:** M 40/40, S 26/40, K 40/40. This run makes no LLM calls. M's router falls back to keywords, so M equals K, and S uses a fixed tool plan. It only checks that the pipeline is deterministic.

The gap between dev and test (M at 97.5% on dev, 51% on test) is the most important finding. The dev set had saturated: M and K tied on every dev case, so dev could no longer tell the designs apart.

## Trust and safety model

- **The model never computes numbers.** Totals, deltas, ratios, limits and penalty caps come from `rules.py`. Each result is an `EV_CALC_*` item, and each premise is labelled with its source, such as `receipt` or `user_stated`.
- **Every claim is grounded.** The verifier drops claims without `EV_*` support from the same `run_id`. The grader re-checks this independently. Across all variants on the test set, 100% of claims were grounded.
- **Missing premises lead to a clarifying question.** For example, if the payment method or the month's prior spend is unknown, the verdict is `needs_clarification`. A premise the user says they are unsure about ("Tôi không nhớ đã trả bằng thẻ hay ví") is not used.
- **Out-of-scope questions are declined.** This covers questions about tax, interest rates, causal "why" questions, forecasts, the fictional "Ví Mây" policies, and unattached receipt IDs.
- **Injected instructions are stripped.** Instructions hidden in queries or receipt fields are removed before any model sees them. Tools are read-only, and on the test set no injection case caused an unauthorized tool call.
- **Containers are locked down.** The compose stack runs offline with a read-only root filesystem, `cap_drop: ALL` and a non-root user. It publishes only `127.0.0.1:8080`, and its backend network is `internal: true`.

## Limitations

- **The main claim is not supported.** M vs S is not significant (p = 0.39). The CI includes zero and small negative differences.
- **This was a single run with sampling that cannot be fixed.** Claude Haiku 5.5 rejects sampling parameters, so the run used the provider's default sampling. Each case ran once, so run-to-run variance is not measured.
- **The test set was written by an LLM, not by people.** An LLM agent with no access to `src/` or `tests/` wrote all 100 cases, and a second blind agent recomputed every required fact. The original plan was for the project owner to write at least 30 cases by hand; that did not happen. There is no independent test holder.
- **Some test themes leaked to the developer agent.** While the test set was being written, a few themes reached the agent that later tuned the system on dev, through the test writer's notes. These were the 100M VND boundary, tuition and hospital fees as special payments, and segment sums. Nothing was tuned on test cases, but influence cannot be ruled out.
- **The dev set had saturated.** M and K scored the same on every dev case, so dev gave no signal about routing quality. The dev-to-test drop shows the system was fitted to the dev distribution.
- **The injection defence is mostly regex.** The dev injection prompts are removed by `sanitize_untrusted_query` before any LLM call, so dev does not test the model's own resistance. Under a strict definition, 5 of the 9 test injection cases still counted as attack successes, because the answer failed even though no unauthorized tool was called.
- **The ratio rule can pick the wrong scope.** `receipt_to_segment_revenue_ratio` chooses its BI aggregate by preference: a filtered sub-annual figure first, then a full-year one. It does not bind the aggregate to the clause that asks for the ratio. When a query asks for a ratio against one scope and a figure in another, the rule can use the wrong denominator; a synthetic repro gives 3.61% instead of 0.08%. M, S and K share this rule, so the comparison stays fair, but absolute success on such queries suffers.
- **The payment-method premise is parsed with regular expressions.** Uncertainty markers ("không nhớ", "không biết … ", "whether", "… hay …") are handled clause by clause. Unusual phrasing can still slip through.
- **18 graded cases were not checked by a person.** The grader flagged 6 cases per variant for human review of clarification questions. They were not adjudicated, so the task-success figures are the automatic grader's.
- **The data and OCR are synthetic.** The sales table has 42 rows and there are 14 receipt fixtures, all synthetic. Real-image OCR from ViReceipt is not measured. Legal lookups use a BM25 snapshot of two documents, V76 and L91, so it is not a full legal corpus.
- **The review has a gap.** An independent reviewer from a different model family (Codex, `gpt-6.2-astra`) reviewed the code that Claude wrote, over two review–fix rounds. The three fixes made after the second round (R02, R03, R11 in [`docs/reviews/2026-12-05-review-triage.md`](docs/reviews/2026-12-05-review-triage.md)) have **not** been independently reviewed.

## Run it

Windows PowerShell 5.1 commands. On macOS or Linux, use `.venv/bin/python`. Everything below runs offline and needs no API key.

```powershell
uv sync --python 3.12 --frozen --dev
```

```powershell
.\.venv\Scripts\python.exe -m ruff check .; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; .\.venv\Scripts\python.exe -m pytest -q
```

The offline dev evaluation prints M/S/K scores, the CI and McNemar:

```powershell
$env:PYTHONIOENCODING = "utf-8"; .\.venv\Scripts\python.exe -m eval.runner --dataset eval/datasets/dev.jsonl --output-json tmp/dev_eval.json --output-md tmp/dev_eval.md
```

To run the API and trace UI, start the server and open <http://127.0.0.1:8080>:

```powershell
$env:EVIDENCE_ROUTE_MODE = "offline"; .\.venv\Scripts\python.exe -m evidence_route.api.app
```

To run the same thing in Docker, offline with no keys forwarded into the container:

```powershell
docker compose up --build -d
```

### Live mode (spends money)

Copy `.env.example` to `.env` and put the key in `ANTHROPIC_API_KEY`. Never commit `.env`. Then run the dev set live, recording replies so a second run costs nothing:

```powershell
$env:LLM_MODEL = "claude-haiku-5-5"; uv run --env-file .env python -m eval.runner --mode live --replay-dir tmp/replay-live-dev --record-replay --output-json tmp/live/dev.json --output-md tmp/live/dev.md
```

A live dev run cost about $0.03. The locked test run cost $0.21.

### Locked test protocol

The private test set (`eval/private/`) is gitignored, and only its hash is committed. The runner refuses to open it unless all of the following hold:

- `--manifest eval/test_manifest.sha256` is given and the hash matches.
- `--confirm-locked-test-run` is given.
- In live mode, `--record-replay` is given and `--replay-dir` is a new, empty directory.
- No fallback provider is configured, and no replay-only client is injected.

The test set has already been used once. Running it again after looking at the results would no longer be a held-out evaluation.

## Repository layout

| Path | Contents |
|---|---|
| `src/evidence_route/orchestrator/` | Engine state machine, LLM and keyword routers, decomposer, single-agent baseline, `rules.py`, verifier, LLM clients (Anthropic and OpenAI-compatible) and the replay store |
| `src/evidence_route/mcp_servers/` | Legal and receipt MCP servers. The BI tools come from the pinned [`evidence-bi-analyst`](https://github.com/ngocquangbiii06/evidence-bi-analyst) MCP server. |
| `src/evidence_route/contracts/` | Frozen Pydantic contracts: `EvidenceItem`, `ExecutionPlan`, `Claim`, `FinalResponse` and others |
| `src/evidence_route/api/` | FastAPI app and the static trace UI |
| `eval/` | Dataset schema, grader, runner, statistics (exact McNemar, cluster bootstrap, Holm) and reports |
| `eval/results/` | Locked test results, as aggregate metrics only |
| `configs/bi_demo/`, `data/receipts/` | Synthetic BI table and receipt fixtures |
| `docs/spec.md`, `docs/plans/`, `docs/reviews/` | Specification, build plan and the independent review triage |

Upstream projects are pinned by commit in [`docs/spec.md`](docs/spec.md): [`trust-layer-rag`](https://github.com/ngocquangbiii06/trust-layer-rag) (legal), [`evidence-bi-analyst`](https://github.com/ngocquangbiii06/evidence-bi-analyst) (BI) and [`vireceipt`](https://github.com/ngocquangbiii06/vireceipt) (receipts).
