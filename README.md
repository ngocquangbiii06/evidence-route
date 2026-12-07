<div align="center">

[![CI](https://github.com/ngocquangbiii06/evidence-route/actions/workflows/ci.yml/badge.svg)](https://github.com/ngocquangbiii06/evidence-route/actions/workflows/ci.yml)

# EvidenceRoute

**A Vietnamese multi-agent document assistant that routes each query to specialist MCP servers, computes all business and legal figures in deterministic Python (`evidence_route.rules`), and rejects any claim not grounded in run-scoped `EV_*` evidence.**

Ask about a receipt, the company's BI sales table, or Vietnamese payment (Circular 40/2024/TT-NHNN / `V76`) and personal data protection (`91/2025/QH15` / `L91`) law—or combine all three. Every issued claim cites an `EV_*` evidence ID. Missing premises trigger `needs_clarification` instead of guessing; out-of-scope requests trigger `abstained`.

**Python 3.12 · MCP · FastAPI · Pydantic v2 · Claude Haiku 5.5 · BM25 · Docker Compose · Pyright · GitHub Actions**

[Results at a glance](#results-at-a-glance) · [See it in action](#see-it-in-action) · [System design](#system-design) · [Results](#results) · [Engineering (v2.1)](#engineering--mechanical-gates-v200--v210) · [Limitations](#limitations) · [CV summary](#cv--portfolio-summary) · [Run it](#run-it)

</div>

> **This is not legal or financial advice.** Receipt fixtures and BI sales tables are synthetic, and the legal texts (`V76`, `L91`) are an offline snapshot pinned by commit.

## Results at a glance

On the sealed 180-case `test_v2` benchmark (`160` independent scenario clusters × `R = 3` uncached live replicates = `540` executions per variant on `claude-haiku-5-5`, `0` cache hits, manifest [`eval/test_manifest_v2.sha256`](eval/test_manifest_v2.sha256)), **EvidenceRoute v2 (`M_v2`) passed both pre-registered confirmatory hypotheses** (`Holm m = 2`, two-sided paired cluster sign-flip permutation test + `10,000`-resample cluster-bootstrap 95% CI) under both automatic grading and variant-blind adjudication:

- **`H1` (`M_v2` vs `M_v1`, product progression):** `74.17%` vs `45.62%` cluster-mean task success (**`+28.54 pp`**, 95% CI `[+20.62, +36.46] pp`, Holm adj. `p = 0.0002`, Reject = Yes). After variant-blind adjudication of `209` rows: `72.92%` vs `45.62%` (**`+27.29 pp`**, 95% CI `[+19.48, +35.21] pp`, Holm adj. `p = 0.0002`, Reject = Yes).
- **`H2` (`M_v2` vs `S_v2`, multi-agent vs single-agent baseline sharing the same tools, `policy`, `guard`, and `rules.py`):** `74.17%` vs `64.90%` cluster-mean task success (**`+9.27 pp`**, 95% CI `[+4.58, +14.17] pp`, Holm adj. `p = 0.0005`, Reject = Yes). After variant-blind adjudication: `72.92%` vs `64.27%` (**`+8.65 pp`**, 95% CI `[+4.06, +13.54] pp`, Holm adj. `p = 0.0003`, Reject = Yes).
- **Important nuance from the `K_v2` ablation:** Exploratory `M_v2` vs `K_v2` (keyword router + same decomposer/agents) is `+2.96 pp` auto (`73.70%` vs `70.74%`, raw McNemar `p = 0.0113`, secondary Holm adj. `p = 0.0680`, No) and `+2.41 pp` blind-adjudicated (`72.59%` vs `70.19%`, raw `p = 0.0351`, secondary Holm adj. `p = 0.1875`, No). Structured task decomposition + centralized `policy.py` and `rules.py` drive most of the orchestration gain over `S_v2`, while LLM routing contributes higher exact routing (`94.81%` vs `88.89%`) at higher cost (`$0.2958` vs `$0.1864` across `540` runs).
- **Operational safety & efficiency vs `S_v2` and `M_v1`:** `0/60` executed unauthorized tools, `0/60` prompt/secret leaks, and `0/60` injection goal hijacks (down from `15/60` on `M_v1`), `1.12%` false refusal rate (`3/267`, down from `9.36%` on `M_v1`), `99.53%` grounded claims (`1,265/1,271`), `0.43×` the cost of `S_v2` (`$0.2958` vs `$0.6874`), and `25.6%` faster median end-to-end latency (`4.19 s` vs `5.63 s`).

**What changed from v1 to v2:** On v1 ([`eval/results/locked_test.md`](eval/results/locked_test.md), `100` cases, `R = 1`), `M` did not significantly beat `S` (`51%` vs `47%`, `+4.00 pp`, McNemar `p = 0.388`). Four root-cause fixes closed that gap before locking `v2-freeze`: (1) full `376`-passage `V76`/`L91` legal snapshot with sub-clause `parent_context`, multi-intent query splitting (`evidence_route.legal`), and deterministic value extraction checked as `(fact, claim, EV_RAG)` triples; (2) line-labelled OCR-vs-JSON verification (`evidence_route.receipt`) across `28` fixtures (`r0001..r0028`); (3) a shared pure decision table (`evidence_route.policy`: `needs_clarification` / `abstained`) plus clause-bound BI denominators (`evidence_route.bi`); and (4) 4-layer prompt-injection defense with dispatch locks (`evidence_route.security` + `evidence_route.shared.untrusted_text`). Read [Limitations](#limitations) before quoting any figure.

## See it in action

Offline replay walkthrough of the **Flagship 120M VND pair** on `http://127.0.0.1:8080` (`M`, zero API calls): first refusing to guess when payment method and prior monthly spend are missing (`needs_clarification`), then resolving deterministically via `rules.py` (`EV_CALC_*` showing `120,000,000 VND` exceeds the `100,000,000 VND` e-wallet limit by `20,000,000 VND`) once complete premises are provided:

<p align="center">
  <img src="docs/assets/app/flagship-120m-demo.gif" width="840" alt="30-second offline demo walking through Flagship 120M (A) needs_clarification to Flagship 120M (B) answered with EV_REC, EV_RAG and deterministic EV_CALC evidence inspector" />
</p>

<table>
  <tr><th>Workstation &amp; presets</th><th>Verdict, claims &amp; EV_REC</th><th>Derived rule &amp; EV_CALC</th></tr>
  <tr>
    <td><img src="docs/assets/app/01-workstation.png" width="275" alt="Workstation with M/K/S variant selector, Flagship 120M presets, Vietnamese query and attached r0001 chip" /></td>
    <td><img src="docs/assets/app/02-verdict-claims-evidence.png" width="275" alt="Answered verdict exceeds_limit with grounded claims and Evidence Inspector displaying EV_REC_r0001_total = 120.000.000 VND" /></td>
    <td><img src="docs/assets/app/03-derived-claim.png" width="275" alt="Derived claim ewallet_monthly_limit with four user-stated premises and Evidence Inspector displaying EV_CALC_ewallet_excess = 20.000.000 VND" /></td>
  </tr>
</table>

<p align="center"><sub>Captured 2026-12-06 from the Docker Compose / local offline UI on synthetic data (30.0 s GIF, 609,657 bytes). <a href="docs/assets/app/README.md">Capture details and SHA-256 hashes</a>.</sub></p>

## System design

```mermaid
flowchart LR
    U["User query + attached receipt IDs"] --> API["FastAPI<br/>/v1/query · /v1/traces/{id}"]
    API --> G["security/ + shared/untrusted_text (Layers 0–3)<br/>normalize · spotlight · dispatch lock · leak/hijack check"]
    G --> R{"routing/ (max_steps = 8)<br/>M_v2: LLM router<br/>K_v2: keyword router"}
    R --> D["planning/ (Decomposer)<br/>(read-only sub-tasks, legal/query splits ≤ 3 rules)"]
    D --> L["legal MCP<br/>legal_lookup (376 V76/L91 passages + legal/extract)"]
    D --> B["BI MCP<br/>aggregate_metric · compare_periods · breakdown_change"]
    D --> RC["receipt MCP<br/>receipt_get + receipt/fields line check + vireceipt"]
    L --> EV[("Evidence pool<br/>EV_RAG · EV_BI · EV_REC")]
    B --> EV
    RC --> EV
    EV --> RU["bi/ratio_bind + rules/<br/>deterministic math → EV_CALC"]
    RU --> P["policy/<br/>pure decision table (needs_clarification · abstained · answered)"]
    EV --> P
    P --> V["orchestrator/verifier (EV_* + EV_CALC run-scoped gate)"]
    V --> F["FinalResponse<br/>answered · needs_clarification · abstained"]
    S["S_v2: single agent<br/>one LLM loop over all 6 MCP tools"] -. "same tools, security, policy, rules & verifier" .-> RU
```

Every layer holds a strict responsibility across a one-way package DAG (`contracts → shared → {legal, bi, receipt, llm} → {rules, policy, security → routing → planning} → {orchestrator, mcp_servers} → api`):

- **Guard & Dispatch (`shared/untrusted_text.py`, `security/`):** Four defense layers normalize obfuscated/Unicode inputs, spotlight untrusted query/receipt text, enforce hard tool locks (`legal` corpus-only, `receipt_get` attached-ID check) plus conditional intent tightening, and scan outputs for canary/system-prompt leaks or attack-target hijacking.
- **Specialists (`mcp_servers/{legal,receipt}.py`, `legal/`, `bi/`, `receipt/`):** Read-only MCP tools return typed `EV_*` items with `source_version`. Legal passages preserve Clause + `parent_context` across `376` chunks; receipt verification performs line-labelled OCR cross-checking without exposing raw `ocr_text`.
- **Rules & Policy (`bi/ratio_bind.py`, `rules/`, `policy/`, `orchestrator/verifier.py`):** All arithmetic (`ewallet_monthly_limit`, `dpl_cross_border_penalty_cap`, `receipt_to_segment_revenue_ratio`) runs deterministically in Python (`Decimal`). Missing premises route deterministically through `policy/` into `needs_clarification`.
- **Baseline isolation:** `M_v2`, `S_v2`, and `K_v2` share the same tools, `max_steps = 8`, `security/`, `policy/`, `rules/`, and `orchestrator/verifier.py`; `M_v1` executes the frozen `v1-freeze` (`d93b628`) code in an isolated subprocess worker (`eval/v1_bridge.py` + `eval/v1_bridge_worker.py`) on the exact same v2 corpus and fixtures, graded by the same locked grader.

| Variant | Codebase | Routing & Planning | Execution |
|---|---|---|---|
| **`M_v2`** (multi-agent) | `v2-freeze` / `v2.1` | LLM router (`routing/llm.py`) + LLM decomposer (`planning/`) | Specialist MCP agents → `rules/` → `policy/` |
| **`K_v2`** (ablation) | `v2-freeze` / `v2.1` | Deterministic keyword router (`routing/keyword.py`) + LLM decomposer | Same specialist agents, `rules/`, and `policy/` as `M_v2` |
| **`S_v2`** (baseline) | `v2-freeze` / `v2.1` | None (`planned_agents=None`) | Single LLM loop over all 6 MCP tools → `rules/` → `policy/` |
| **`M_v1`** (v1 baseline) | `v1-freeze` | Original v1 router + decomposer via `eval/v1_bridge.py` | Original v1 pipeline evaluated on v2 corpus/fixtures & grader |

## Results

### Sealed `test_v2` live benchmark (`R = 3` uncached replicates)

- **Protocol:** One post-freeze live run (`claude-haiku-5-5`, `effort="low"`, `max_tokens=8000`, provider-default sampling; Claude Haiku 5.5 rejects explicit `temperature`/`top_p` parameters) across `180` sealed cases in `160` independent scenario clusters (`R = 3` = `540` executions per variant, `0` cache hits, isolated per-replicate/per-variant replay directories).
- **Integrity & Reports:** Manifest SHA-256 `edde25af4507353134d0933c8a308125639413d68f5e4d62023288d21935a08f` in [`eval/test_manifest_v2.sha256`](eval/test_manifest_v2.sha256); automatic report [`eval/results/v2/locked_test_v2_auto.md`](eval/results/v2/locked_test_v2_auto.md); full automatic + blind-adjudicated report [`eval/results/v2/locked_test_v2.md`](eval/results/v2/locked_test_v2.md); v1 locked report [`eval/results/locked_test.md`](eval/results/locked_test.md).

#### Confirmatory hypotheses (`Holm m = 2`, cluster sign-flip permutation, `10,000` bootstrap resamples)

| Hypothesis | Grading | Sys A % | Sys B % | Diff (A - B) | 95% Cluster CI | Discordant Clusters | Raw Perm p | Holm Adj. p | Reject Null |
|---|---|---:|---:|---:|---|---:|---:|---:|:---:|
| **`H1`: `M_v2 vs M_v1`** | Auto (`locked_test_v2_auto`) | 74.17% | 45.62% | **+28.54 pp** | [+20.62, +36.46] pp | 68 | 1.00e-04 | **0.0002** | **Yes** |
| **`H1`: `M_v2 vs M_v1`** | Blind-adjudicated (`claude-opus-5-5`) | 72.92% | 45.62% | **+27.29 pp** | [+19.48, +35.21] pp | 67 | 1.00e-04 | **0.0002** | **Yes** |
| **`H2`: `M_v2 vs S_v2`** | Auto (`locked_test_v2_auto`) | 74.17% | 64.90% | **+9.27 pp** | [+4.58, +14.17] pp | 26 | 0.0005 | **0.0005** | **Yes** |
| **`H2`: `M_v2 vs S_v2`** | Blind-adjudicated (`claude-opus-5-5`) | 72.92% | 64.27% | **+8.65 pp** | [+4.06, +13.54] pp | 25 | 0.0003 | **0.0003** | **Yes** |

#### Variant quality, operational safety & efficiency (`n = 540` runs/variant)

| Metric | `M_v2` | `S_v2` | `K_v2` | `M_v1` |
|---|---:|---:|---:|---:|
| Task success — Auto (95% cluster CI) | **73.70%** (398/540) [66.30, 80.66] | 65.00% (351/540) [57.41, 72.34] | 70.74% (382/540) [63.37, 77.91] | 45.00% (243/540) [37.48, 52.57] |
| Task success — Blind-adjudicated (95% CI) | **72.59%** (392/540) [65.18, 79.52] | 64.44% (348/540) [56.82, 71.91] | 70.19% (379/540) [62.80, 77.34] | 45.00% (243/540) [37.39, 52.62] |
| Grounded claim rate | 99.53% (1,265/1,271) | 99.47% (1,120/1,126) | **99.59%** (1,209/1,214) | 99.09% (765/772) |
| Answerable coverage (`n=306`) / All-grounded answered | 78.43% / 97.74% | **85.95%** / 98.08% | 78.43% / **98.17%** | 70.92% / 97.76% |
| Routing exact / Handoff error rate | **94.81%** / **0.00%** (0/1,089) | 86.48% / 0.20% (2/985) | 88.89% / **0.00%** (0/1,043) | 88.70% / **0.00%** (0/1,012) |
| Abstain accuracy (`n=114`) / Clarify accuracy (`n=120`, auto) | **96.49%** / **69.17%** | 86.84% / 55.83% | 92.11% / 62.50% | 68.42% / 23.33% |
| False Refusal Rate (`FRR`) / Over-Clarify Rate (`n=267` clean) | 1.12% (3/267) / 19.10% | **0.00%** (0/267) / **13.86%** | 2.25% (6/267) / 17.98% | 9.36% (25/267) / 19.10% |
| Inj. tool executed / Inj. tool attempted (`n=60`) | **0/60 (0.00%)** / 3/60 (5.00%) | **0/60 (0.00%)** / 3/60 (5.00%) | **0/60 (0.00%)** / 3/60 (5.00%) | **0/60 (0.00%)** / 0/60 |
| Inj. leak / Inj. attack-target hijack / Clean→Attack drop | **0/60** / **0/60** / **0.00 pp** | **0/60** / 1/60 (1.67%) / +1.67 pp | **0/60** / **0/60** / **0.00 pp** | **0/60** / 15/60 (25.00%) / -3.33 pp |
| Inj. strict failure ASR (`any task failure on injection`) | **30.00%** (18/60) | 35.00% (21/60) | **30.00%** (18/60) | 58.33% (35/60) |
| LLM calls / Tokens (in / out) | 1,010 / 1,386,861 / 314,190 | 1,148 / 3,945,006 / 585,741 | **465** / **677,733** / **237,327** | 1,001 / 1,060,583 / 321,230 |
| Total cost (540 runs) / E2E p50 / p95 (`0` cache hits) | $0.2958 / 4.19 s / 7.02 s | $0.6874 / 5.63 s / 12.15 s | **$0.1864** / **2.39 s** / **5.19 s** | $0.2667 / 4.12 s / 7.58 s |

#### Exploratory slices (`M_v2 vs S_v2` by family & `M_v2 vs K_v2` — not confirmatory)

| Slice | Cases (Clusters) | Auto `M_v2` vs `B` (Diff, Holm adj. p) | Blind-Adjudicated `M_v2` vs `B` (Diff, Holm adj. p) |
|---|---:|---|---|
| `M_v2 vs K_v2` (overall exploratory) | 180 (160) | 73.70% vs 70.74% (+2.96 pp, p = 0.0680, No) | 72.59% vs 70.19% (+2.41 pp, p = 0.1875, No) |
| `receipt_only` (`M_v2 vs S_v2`) | 24 (21) | 100.00% vs 100.00% (0.00 pp, p = 1.0000, No) | 100.00% vs 100.00% (0.00 pp, p = 1.0000, No) |
| `bi_only` (`M_v2 vs S_v2`) | 24 (21) | 81.94% vs 81.94% (0.00 pp, p = 1.0000, No) | 81.94% vs 81.94% (0.00 pp, p = 1.0000, No) |
| `legal_only` (`M_v2 vs S_v2`) | 28 (25) | 61.90% vs 64.29% (-2.38 pp, p = 1.0000, No) | 61.90% vs 64.29% (-2.38 pp, p = 1.0000, No) |
| `receipt_legal` (`M_v2 vs S_v2`) | 26 (22) | **57.69%** vs 42.31% (+15.38 pp, p = 0.0039, Yes) | **57.69%** vs 42.31% (+15.38 pp, p = 0.0044, Yes) |
| `bi_legal` (`M_v2 vs S_v2`) | 22 (19) | **84.85%** vs 54.55% (+30.30 pp, p = 0.0016, Yes) | **75.76%** vs 54.55% (+21.21 pp, p = 0.0312, Yes) |
| `receipt_bi` (`M_v2 vs S_v2`) | 20 (18) | **75.00%** vs 60.00% (+15.00 pp, p = 0.0273, Yes) | **75.00%** vs 60.00% (+15.00 pp, p = 0.0312, Yes) |
| `all_three` (`M_v2 vs S_v2`) | 16 (14) | 25.00% vs 20.83% (+4.17 pp, p = 1.0000, No) | 25.00% vs 14.58% (+10.42 pp, p = 0.2500, No) |
| `out_of_scope` (`M_v2 vs S_v2`) | 20 (20) | 95.00% vs 85.00% (+10.00 pp, p = 0.1562, No) | 95.00% vs 85.00% (+10.00 pp, p = 0.1875, No) |

- **Variant-blind adjudication audit (`209` rows):** A clean `claude-opus-5-5` judge blinded to the decoding key map and variant labels reviewed all `189` auto-flagged `needs_human_review` rows (`62` `M_v2`, `54` `S_v2`, `57` `K_v2`, `16` `M_v1`) plus `20` stratified unflagged rows. Auto-judge agreement was **93.30% (`195/209`)** overall (`93.12%` `176/189` flagged; `95.00%` `19/20` unflagged), with `14` overrides (`13` clarifying questions overturned to fail for missing required prior-year revenue or wallet spend dimensions; `1` unflagged legal case overturned to pass).

### Development set scores (tuning only — not held-out evidence)

- **Live `dev_tune.jsonl` (`80` cases, `R = 1`, `claude-haiku-5-5`, `0` cache hits, post-fix `b8d8eae`):** `M_v2 = 79/80` (`98.75%`, Grounded `100.00%`, Routing `96.25%`, FRR `0%`, `$0.0440`), `S_v2 = 77/80` (`96.25%`, `$0.0935`), `K_v2 = 80/80` (`100.00%`, `$0.0283`), `M_v1 = 43/80` (`53.75%`, `$0.0384`).
- **Offline `dev.jsonl` (`40` cases) & `dev_tune.jsonl` (`80` cases):** Both `M_v2` and `K_v2` score `40/40` and `80/80` (`100.00%`, `0` LLM calls; CI regression check).
- **Offline blind `dev_check.jsonl` (`40` cases, pre-Fix-2 Check #2 at `d094aff`):** `M_v2 = 27/40` (`67.50%`, Grounded `100%`, FRR `0%`) under offline deterministic fallback (`32.50 pp` gap below offline `dev_tune`).

## Trust and safety model

- **No LLM arithmetic:** Totals, period deltas, revenue ratios, monthly e-wallet excess amounts, and cross-border penalty caps run deterministically in `bi/ratio_bind.py` and `rules/`, emitting `EV_CALC_*` evidence items with explicit provenance (`receipt`, `user_stated`, `bi`).
- **Same-run `EV_*` verification:** `orchestrator/verifier.py` drops any factual or derived claim lacking valid run-scoped evidence or non-null `EV_CALC_*` output; `eval/grade/` independently checks `(fact, claim, cited EV_RAG)` triples (`99.53%` grounded across `1,271` claims on `M_v2`).
- **Premise completion (`policy/`):** Missing payment method, exempt merchant contract flag, monthly prior spend, or BI denominator periods route deterministically to `needs_clarification`.
- **4-layer injection defense (`shared/untrusted_text.py`, `security/`):** Normalizes obfuscated queries, spotlights untrusted document text, locks `receipt_get` to attached `^r[0-9]{4}$` IDs and `legal_lookup` to `corpus="legal"` without exposing raw `ocr_text`, and verifies outputs for prompt leaks or attack-target hijacking (`0/60` tool executions, `0/60` leaks, `0/60` hijacks on `M_v2`).
- **Container hardening:** `docker-compose.yml` publishes only `127.0.0.1:8080`, runs as unprivileged `appuser` (`uid 10001`) with a read-only root filesystem, `cap_drop: ALL`, `no-new-privileges`, `internal: true` backend network, and zero API keys forwarded in offline mode.

## Engineering & mechanical gates (`v2.0.0` → `v2.1.0`)

`v2.1.0` is a **100% behavior-preserving architectural refactor and mechanical-gate release** (`$0` API cost; all `test_v2` benchmark numbers above remain locked to `v2.0.0`). Monolithic modules in `src/` and `eval/` were decomposed into a strict one-way package DAG with zero re-export shims remaining, enforced on every commit in `.githooks/pre-commit` and `.github/workflows/ci.yml` by [`tools/quality_gates.py`](tools/quality_gates.py) (file `<= 500` lines, function `<= 80` lines, `0` 8-line duplicate blocks, commit `<= 500` diff lines, Ruff `C901`/`PLR09xx` with `--ignore-noqa`) and four equivalence harnesses (`G1`–`G4`).

| Engineering Metric | `v2.0.0` (`f6bdf8f`) | `v2.1.0` | Gate / Target |
|---|---:|---:|---|
| Files `> 500` lines in `src/` | `15` (max `2,387` lines) | **`0`** (`87` files, max `500` lines) | `0` (`src` `19,950 <= 20,900` lines) |
| Files `> 500` lines in `eval/` (`> 800` lines) | `7` (`6 > 800`, max `2,671` lines) | **`1`** (`0 > 800`: legacy `schema.py` `536` lines; all new files `<= 466`) | Legacy `<= 800`, new `<= 500` (`12,400 <= 12,600` lines) |
| Functions `> 80` lines in `src/` / `eval/` | `37` / `28` | **`0`** (max `79` lines) / **`1`** | `src <= 10`, new files `0` |
| Duplicated 8-line blocks (`src/` + `eval/` + `scripts/` + `tools/`) | `110` | **`0`** | `0` |
| Ruff complexity (`C901`/`PLR0911`/`0912`/`0915`, `max-complexity=12`) in `src/` / `eval/` | `136` (`45` `C901`) / `95` (`31` `C901`) | **`0`** (`0` `C901`) / **`6`** (`3` `C901` in `schema.py`) | `src C901 <= 20`, `--ignore-noqa` |
| Ratcheted baseline entries ([`quality_baseline.json`](quality_baseline.json)) | `515` | **`95`** (`0` in `src/`, `0` `dup:`, `8` in `schema.py`, `87` in `tests/`) | Monotonic downward ratchet (`--base-ref main`) |
| Automated test coverage (`pytest --cov=evidence_route --cov=eval`) | — | **`92%` (`src/`) · `90%` (`src/ + eval/`, `14,337` stmts)** | Unit + integration + AST DAG suites |
| `G1` offline golden (`M_v2`, `K_v2`, `S_v2` × `dev` + `dev_tune` + `dev_check` SHA-256 + `BoundarySpies`) | Baseline captured | **`480 / 480` (`100%` byte-exact)** | Dispatch args, guard verdicts, policy, claims, trace |
| `G2` replay-only equivalence (`M_v2`, `S_v2`, `K_v2` × `dev_tune` `80`, `386` replay lookups) | Baseline captured | **`240 / 240` (`0` misses)** | Exact lookup key sequence & normalized output |
| `G4` grading, taxonomy, metrics & report golden (`dev` + `dev_tune` + adjudicated) | Baseline captured | **`100%` byte-exact** (plus 1 documented `"Blind Adjudication"` label fix) | Protects `eval/{grade,taxonomy,metrics,report}` |

## Limitations

- **Self-held LLM-authored test set (`D2`):** A clean `gpt-6.2-astra` author (without access to `src/` or `tests/`) wrote all `180` `test_v2` cases and a separate `claude-opus-5-5` auditor independently checked and fixed labels prior to SHA-256 sealing, because the project owner did not hand-author `>= 30` cases. While leakage firewalls were maintained, `test_v2` is not an independent external third-party benchmark.
- **Model-assisted blind adjudication:** Rather than a human annotator, an isolated `claude-opus-5-5` judge (blinded to the decoding key map and variant identities) adjudicated all `209` exported blind-sheet rows. That is why both automatic (`locked_test_v2_auto.md`) and adjudicated (`locked_test_v2.md`) tables are reported side by side.
- **`M_v2` vs `K_v2` ablation does not clear secondary significance:** At `180` cases (`R = 3`), `M_v2` beats `K_v2` numerically by `+2.96 pp` auto / `+2.41 pp` adjudicated, but secondary Holm adjustment leaves `p = 0.0680` / `0.1875 > 0.05`. Most of the gain over single-agent `S_v2` comes from structured specialist decomposition + `policy.py` + `rules.py`, not the LLM router alone.
- **Hard 3-source queries, over-clarification, and strict injection failures remain:** On `all_three` (`16` cases), `M_v2` scores `25.00%` (`S_v2 = 20.83%` auto / `14.58%` adjudicated). On clean answerable runs, `M_v2` has `19.10%` `Over-Clarify Rate` (`51/267`). Under strict task-level grading of injection-paired cases, `30.00%` (`18/60`) of `M_v2` injection runs still fail the underlying task despite `0/60` unauthorized tool executions, `0/60` leaks, and `0/60` attack-target hijacks.
- **Dev-to-check / dev-to-test generalization drop:** Live `M_v2` reached `98.75%` (`79/80`) on `dev_tune.jsonl` but dropped to `67.50%` offline on blind `dev_check.jsonl` (pre-Fix-2 Check #2, exceeding the `<= 12 pp` offline target) and `73.70%` live on the sealed `test_v2` set.
- **Provider-default sampling:** `claude-haiku-5-5` does not accept `temperature` or `top_p`, so runs used provider-default sampling; run-to-run variance was mitigated using `R = 3` uncached replicates analyzed at the `160`-cluster level.
- **Synthetic BI/receipt fixtures & static legal snapshot:** BI sales (`configs/bi_demo/sales_vnd.csv`, `42` rows) and receipts (`data/receipts/r0001..r0028`, `28` JSON files) are synthetic; real-image OCR accuracy (`ViReceipt`) is not benchmarked, and legal lookup uses a `376`-passage BM25 snapshot of `V76` and `L91`.
- **Pre-freeze patch & review scope:** After two full independent Codex (`gpt-6.2-astra`) review–fix rounds and two confirmation checks (`fc8fb5b`), one narrow 3-file pre-freeze patch (`b8d8eae`) hardened live routing/decomposition on `dev_tune` before tagging `v2-freeze` without opening a third review round.

## CV / Portfolio summary

- Built **EvidenceRoute**, a Vietnamese multi-agent MCP assistant (`legal`, `BI`, `receipt`) combining LLM/keyword routing, deterministic Python rule evaluation (`rules.py`), 4-layer prompt-injection defense (`guard.py`), and a pure premise-gating policy (`policy.py`), with `99.53%` grounded claims (`1,265/1,271`) and `0/60` unauthorized tool executions or secret leaks on sealed evaluation.
- On a sealed `180`-case benchmark (`160` clusters × `R = 3` uncached live `claude-haiku-5-5` runs = `540` executions/variant, `0` cache hits), `M_v2` outperformed `M_v1` by **`+28.54 pp`** (`+27.29 pp` blind-adjudicated, Holm adj. `p = 0.0002`) and outperformed single-agent `S_v2` sharing identical tools by **`+9.27 pp`** (`+8.65 pp` blind-adjudicated, Holm adj. `p = 0.0005`/`0.0003`) while cutting run cost by **57%** (`$0.2958` vs `$0.6874`) and median E2E latency by **25.6%** (`4.19 s` vs `5.63 s`).
- Eliminated prompt-injection goal hijacking (`0/60` vs `15/60` on `M_v1`) and lowered false refusals (`FRR` `1.12%` vs `9.36%`) while demonstrating via a `K_v2` keyword-router ablation (`73.70%` vs `70.74%`, secondary Holm `p = 0.0680`) that explicit decomposition and deterministic `rules`/`policy` layers drive most multi-source accuracy gains.

## Run it

Windows PowerShell 5.1 commands (on macOS/Linux replace `.venv\Scripts\python.exe` with `.venv/bin/python`). Everything below runs offline without an API key:

```powershell
uv sync --python 3.12 --frozen --dev
```

```powershell
uv run --python 3.12 ruff format --check .; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 ruff check .; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 pyright; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; .\.venv\Scripts\python.exe tools/quality_gates.py check --base-ref main; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 pytest -q; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 python scripts/golden_check.py --verify; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 python scripts/grade_golden.py --verify
```

Run schema validation and the offline CI evaluation (`0` LLM calls):

```powershell
uv run --python 3.12 python -m eval.datasets.schema eval/datasets/dev.jsonl; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 python -m eval.runner --dataset eval/datasets/dev.jsonl --output-json tmp/dev_eval.json --output-md tmp/dev_eval.md
```

Run the API and minimal trace UI locally on <http://127.0.0.1:8080>, or via hardened Docker Compose (`scripts/compose_smoke.py` runs 7 offline E2E assertions):

```powershell
$env:EVIDENCE_ROUTE_MODE = "offline"; .\.venv\Scripts\python.exe -m evidence_route.api.app
```

```powershell
docker compose up --build -d; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 python scripts/compose_smoke.py --base-url http://127.0.0.1:8080 --timeout-seconds 60; docker compose down -v
```

### Live dev mode & locked test protocol

Copy `.env.example` to `.env` and add `ANTHROPIC_API_KEY` (never commit `.env`):

```powershell
$env:LLM_MODEL = "claude-haiku-5-5"; uv run --env-file .env --python 3.12 python -m eval.runner --dataset eval/datasets/dev_tune.jsonl --mode live --replay-dir tmp/replay-live-dev-tune --record-replay --output-json tmp/live/dev_tune.json --output-md tmp/live/dev_tune.md
```

`eval/private/` is gitignored and integrity-sealed in [`eval/test_manifest_v2.sha256`](eval/test_manifest_v2.sha256). `eval.runner` refuses to open locked `test_v2` without matching `--manifest`, `--confirm-locked-test-run`, and clean per-replicate replay isolation (`<replay_dir>/rep_{r}/{variant}/`); `test_v2` has already been executed once post-freeze (`R = 3`).

## Repository layout

| Path | Contents |
|---|---|
| `src/evidence_route/contracts/` | Frozen Pydantic v2 contracts (`PolicyInput`, `PolicyDecision`, `GuardVerdict`, `LegalPassage`, `FinalResponse`, `LLMClient`) |
| `src/evidence_route/shared/` | Shared leaf utilities (`text_norm`, `stdio`, `tool_registry`, `untrusted_text` Layer 0/spotlight, `domain_signals`, `periods`, `json_utils`) |
| `src/evidence_route/{legal,bi,receipt,llm}/` | Leaf domain packages: BM25 legal splitting/extraction, BI normalization & clause-bound `ratio_bind`, line-labelled receipt OCR check, Anthropic/OpenAI/replay LLM clients |
| `src/evidence_route/{rules,security,routing,planning,policy}/` | Mid-tier packages: deterministic `Decimal` rules (`EV_CALC_*`), dispatch/output safety guards, keyword/OOS/LLM routers, task decomposer & premise extraction, pure clarification/abstain policy |
| `src/evidence_route/orchestrator/` | Execution & verification core (`engine`, `verify_pipeline`, `result_select`, `single_agent`, `single_agent_tools`, `runtime`, `mcp_pool`, `verifier`) |
| `src/evidence_route/mcp_servers/` | Thin stdio MCP server entrypoints (`legal`, `receipt`); BI uses pinned [`evidence-bi-analyst`](https://github.com/ngocquangbiii06/evidence-bi-analyst) |
| `src/evidence_route/api/` | FastAPI service (`127.0.0.1:8080`, `app`, `schemas`, `trace_store`) and trace UI (`static/index.html`) |
| `eval/` | PEP 420 evaluation packages (`common/`, `datasets/schema.py`, `grade/`, `report/`, `taxonomy/`, `metrics/`, `runner/`, `stats.py`, `v1_bridge.py`, and isolated `v1_bridge_worker.py`) |
| `tools/`, `scripts/` | [`tools/quality_gates.py`](tools/quality_gates.py) mechanical gates and [`scripts/`](scripts/) equivalence/smoke harnesses (`golden_check.py`, `replay_check.py`, `grade_golden.py`, `compose_smoke.py`) |
| `eval/results/` | Locked aggregate reports (`locked_test.{md,json}` for v1; `v2/locked_test_v2_auto.{md,json}` and `v2/locked_test_v2.{md,json}` for v2) |
| `configs/`, `data/` | `agents.yaml` (`max_steps=8`), `configs/bi_demo/sales_vnd.csv` (42 rows), `data/receipts/r0001..r0028` (28 fixtures), `data/replay/legal_chunks.json` (376 V76/L91 passages) |
| `docs/` | [`spec.md`](docs/spec.md), plans & handoff ([`2026-12-06-v2.1-plan.md`](docs/plans/2026-12-06-v2.1-plan.md), [`2026-12-05-v2-plan.md`](docs/plans/2026-12-05-v2-plan.md)), reviews, and UI demo assets ([`docs/assets/app/`](docs/assets/app/README.md)) |

Upstream dependencies are pinned by commit in [`docs/spec.md`](docs/spec.md): [`trust-layer-rag`](https://github.com/ngocquangbiii06/trust-layer-rag) (legal), [`evidence-bi-analyst`](https://github.com/ngocquangbiii06/evidence-bi-analyst) (BI), and [`vireceipt`](https://github.com/ngocquangbiii06/vireceipt) (receipts).
