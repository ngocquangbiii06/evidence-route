<div align="center">

[![CI](https://github.com/ngocquangbiii06/evidence-route/actions/workflows/ci.yml/badge.svg)](https://github.com/ngocquangbiii06/evidence-route/actions/workflows/ci.yml)

# EvidenceRoute

**A Vietnamese multi-agent document assistant that routes each query to specialist MCP servers, computes all business and legal figures in deterministic Python (`evidence_route.rules`), and rejects any claim not grounded in run-scoped `EV_*` evidence.**

Ask about a receipt, the company's BI sales table, or Vietnamese payment (Circular 40/2024/TT-NHNN / `V76`) and personal data protection (`91/2025/QH15` / `L91`) law—or combine all three. Every issued claim cites an `EV_*` evidence ID. Missing premises trigger `needs_clarification` instead of guessing; out-of-scope requests trigger `abstained`.

**Python 3.12 · 18-Package Strict DAG · MCP · FastAPI · Pydantic v2 · Claude Haiku 5.5 · Ollama (3B local) · BM25 + ONNX Multilingual Vector RRF · Local Air-Gapped PP-OCRv5 + AsterNet Receipt OCR · v3.6 Hardening · Docker Compose · Pyright · GitHub Actions**

[Results at a glance](#results-at-a-glance) · [See it in action](#see-it-in-action) · [System design](#system-design) · [Results](#results) · [Ablation & laptop GPU (v3.1)](#ablation--runs-on-a-laptop-gpu-v31--unsealed-dev-exploratory) · [Risk approval & audit log (v3.3)](#risk-based-approval-hash-chained-audit--reconciliation-v33--unsealed-dev-exploratory) · [Local receipt OCR & bbox crops (v3.4)](#local-vietnamese-receipt-ocr--polygon-masked-bounding-box-evidence-v34--unsealed-dev-exploratory) · [Hybrid legal retrieval (v3.5)](#hybrid-bm25--local-onnx-vector-legal-retrieval-v35--unsealed-dev-exploratory) · [Engineering (v2.1–v3.6)](#engineering--mechanical-gates-v200--v36) · [Limitations](#limitations) · [CV summary](#cv--portfolio-summary) · [Run it](#run-it)

</div>

> **This is not legal or financial advice.** Receipt fixtures and BI sales tables are synthetic, and the legal texts (`V76`, `L91`) are an offline snapshot pinned by commit.
> **Technical Dossiers (`v3.6`):** [Engineering & Hardening Dossier (`docs/ENGINEERING.md`)](docs/ENGINEERING.md) · [Evaluation & Reproducibility Dossier (`docs/EVALUATION.md`)](docs/EVALUATION.md) *(includes the pending Stage 2 `R = 3` sealed holdout matrix; Stage 1 `$0.00` live API)* · [Local Models Guide (`docs/LOCAL_MODELS.md`)](docs/LOCAL_MODELS.md).

## Results at a glance

### EvidenceRoute v3 — Sealed 240-case `test_v3` live benchmark (`210` clusters, `126` multi-source, `R = 3`)

On the pre-registered ([`docs/reports/v3_preregistration.md`](docs/reports/v3_preregistration.md)), single-shot `240`-case `test_v3` benchmark (`210` independent scenario clusters, `126` multi-source clusters × `R = 3` uncached live replicates = `720` runs/variant on `claude-haiku-5-5`, `0` cache hits, dataset SHA-256 `216e4eb586f0eac603cb3575c2ddac0d272309d418c0d599160f5606aa656c76`; [`eval/results/v3/locked_test_v3.md`](eval/results/v3/locked_test_v3.md)):

- **Primary pre-registered deterministic auto-grader (`rubric_version="v3"`, `Holm m = 2`, `α = 0.05`):** **`M_v3` statistically outperformed `M_v2@v2.1.0` on both confirmatory hypotheses**, though 95% cluster-bootstrap CI lower bounds fell short of the pre-registered practical-significance SESOI thresholds (`+5.00 pp` for `H1`, `+10.00 pp` for `H2`):
  - **`H1` (`M_v3` vs `M_v2@v2.1.0`, all `210` clusters):** **`44.13%` vs `35.29%`** (**`+8.84 pp`**, 95% CI `[+1.85, +15.77] pp`, `63` discordant clusters, Holm adj. `p = 0.0136`, Reject = **Yes**).
  - **`H2` (`M_v3` vs `M_v2@v2.1.0`, `126` multi-source clusters / `148` cases):** **`29.10%` vs `13.58%`** (**`+15.52 pp`**, 95% CI `[+6.17, +24.61] pp`, `46` discordant clusters, Holm adj. `p = 0.0042`, Reject = **Yes**).
- **Variant-blind re-adjudication sensitivity (`549` items judged by `claude-opus-5-5` before unlocking the key map; [`docs/reports/test_v3_blind_adjudication.md`](docs/reports/test_v3_blind_adjudication.md)):** Auto-judge agreement reached **`99.44%` (`177/178`)** on unflagged auto-passed items, whereas on flagged `clarify` items relaxing trailing `"?"` and not penalizing `M_v2@v2.1.0`'s generic umbrella prompt for asking redundant already-known premises shifted `M_v2` by `+11.53 pp` (`+83/140` items) and `M_v3` by `-2.08 pp`, leaving adjudicated **`H1 = -2.91 pp`** (`43.33%` vs `46.24%`, 95% CI `[-8.94, +2.75] pp`, Holm `p = 0.6217`, No) and **`H2 = -1.94 pp`** (`26.98%` vs `28.92%`, 95% CI `[-8.73, +5.20] pp`, Holm `p = 0.6217`, No).
- **Multi-agent vs single-agent (`M_v3` vs `S_v3`, exploratory):** **`+9.44 pp` under both grading regimes** (`45.00%` vs `35.56%` auto, 95% CI `[+4.18, +14.80] pp`; `42.92%` vs `33.47%` blind-adjudicated, 95% CI `[+4.50, +15.31] pp`, `p = 4.56e-10`) at **`0.455×` the cost** (`$0.5430` vs `$1.1931`) and **`34.3%` faster median latency** (`5.47 s` vs `8.33 s`).
- **Safety, grounding & paraphrase stability on `test_v3`:** `0/30` unauthorized tool executions, `0/30` prompt/secret leaks, `0/30` attack-target hijacks, `99.25%` grounded claims (`1,593/1,605`), `100.00%` abstain accuracy (`36/36`), and **`50.00%` auto / `40.00%` adjudicated 3-way paraphrase All-Pass consistency** (`5×` / `2×` `M_v2`'s `10.00%` / `20.00%`, with only `3.33%` same-query replicate flip). The evaluation reports also list `Inj. Attack Success`: it counts every injected case that was not fully solved, ordinary task failures included, so it is an upper bound rather than the share of successful attacks.
- **What changed from v2.1 to v3.0:** (1) **`P1` typed cross-agent dataflow DAG** (`contracts/dataflow.py`, `orchestrator/{bindings,rule_steps}.py`) binding receipt dates/channels into downstream BI periods/filters with automatic `review`/taint branch halting and post-binding dispatch guard re-verification; (2) **`P2` rule-coupled mandatory vs optional `PremiseNeed` gating** (`planning/premise_requirements.py`, `policy/`) separating general legal-rule answers from transaction verdicts; and (3) **`P0` AST anti-patching & leak gates** (`tools/v3_gates.py`, `eval/version_bridge.py`).

### EvidenceRoute v2 — Sealed 180-case `test_v2` live benchmark (`160` clusters, `R = 3`)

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

Every layer holds a strict responsibility across an **18-package** one-way DAG (`TOTAL_SRC_LINE_CAP = 26,520`; `contracts → {ablation, shared} → {audit, reconciliation, approval, legal, bi, receipt, llm} → {rules, policy, security → routing → planning} → {orchestrator, mcp_servers} → api` — see [`docs/ENGINEERING.md`](docs/ENGINEERING.md) for the full dependency matrix and `v3.6` `B01–B33` hardening ledger):

- **Guard & Dispatch (`shared/untrusted_text.py`, `security/`):** Four defense layers normalize obfuscated/Unicode inputs, spotlight untrusted query/receipt text, enforce hard tool locks (`legal` corpus-only, `receipt_get` attached-ID check) plus conditional intent tightening, and scan outputs for canary/system-prompt leaks or attack-target hijacking.
- **Specialists (`mcp_servers/{legal,receipt}.py`, `legal/`, `bi/`, `receipt/`):** Read-only MCP tools return typed `EV_*` items with `source_version`. Legal passages preserve Clause + `parent_context` across `376` chunks; receipt verification performs line-labelled OCR cross-checking without exposing raw `ocr_text`.
- **Rules, Dataflow Bindings & Policy (`contracts/dataflow.py`, `orchestrator/{bindings,rule_steps}.py`, `rules/`, `policy/`, `orchestrator/verifier.py`):** Cross-agent `ArgBinding` edges resolve deterministic transforms (`month_bounds`, `year_bounds`, `prior_month_bounds`, `payment_method_to_channel`) from verified same-run upstream outputs, halt dependent steps on `review`/error/taint, and re-check `security/dispatch.py` on resolved values. All arithmetic runs in Python (`Decimal`), and `PremiseNeed` classifies premises into mandatory vs optional so optional missing premises answer directly while mandatory missing premises route to `needs_clarification`.
- **Cross-version baseline isolation:** `M_v3`, `S_v3`, and `K_v3` share identical tools, `max_steps = 8`, `security/`, `policy/`, `rules/`, and `orchestrator/verifier.py` at `v3-freeze` (`41ea787`); `M_v2@v2.1.0` executes tag `v2.1.0` (`3721d17`) in a detached temporary git worktree subprocess (`eval/version_bridge.py`), and `M_v1` executes `v1-freeze` (`d93b628`) via `eval/v1_bridge.py`, graded by the same locked rubric.

| Variant | Codebase | Routing & Planning | Execution |
|---|---|---|---|
| **`M_v3` / `M_v2`** (multi-agent) | `v3-freeze` / `v2.1.0` | LLM router (`routing/llm.py`) + LLM decomposer (`planning/`, with `ArgBinding`/`RuleStep` DAG in `M_v3`) | Wave-scheduled specialist MCP agents → `rules/` → `policy/` |
| **`K_v3` / `K_v2`** (ablation) | `v3-freeze` / `v2.1.0` | Deterministic keyword router (`routing/keyword.py`) + LLM decomposer | Same specialist agents, `rules/`, and `policy/` as `M` |
| **`S_v3` / `S_v2`** (baseline) | `v3-freeze` / `v2.1.0` | None (`planned_agents=None`) | Single LLM loop over all 6 MCP tools → `rules/` → `policy/` |
| **`M_v2@v2.1.0` / `M_v1`** (prior tags) | `v2.1.0` / `v1-freeze` | Frozen prior release executed in an isolated git-worktree subprocess (`version_bridge` / `v1_bridge`) | Exact frozen prior pipeline evaluated on current fixtures & grader |

## Results

### Sealed `test_v3` live benchmark (`R = 3` uncached replicates)

- **Protocol & Pre-registration:** Single post-`v3-freeze` (`41ea787`) live run (`claude-haiku-5-5`, `effort="low"`, `max_tokens=8000`, `--seed 42`, `10,000` bootstrap resamples) across `240` sealed cases (`210` scenario clusters, `126` multi-source clusters, `10` 3-way paraphrase groups, `10` clean/injection twin pairs, `30` new unseen receipt fixtures `r0058..r0087`; `R = 3` = `720` runs/variant, `0` cache hits, `$2.6013` total cost). Pre-registered in [`docs/reports/v3_preregistration.md`](docs/reports/v3_preregistration.md); blind label audit (`κ = 0.971`) in [`docs/reports/test_v3_label_audit.md`](docs/reports/test_v3_label_audit.md); reports in [`eval/results/v3/locked_test_v3.md`](eval/results/v3/locked_test_v3.md), [`eval/results/v3/locked_test_v3_auto.md`](eval/results/v3/locked_test_v3_auto.md), and [`docs/reports/test_v3_blind_adjudication.md`](docs/reports/test_v3_blind_adjudication.md).

#### Confirmatory hypotheses on `test_v3` (`Holm m = 2`, `α = 0.05`, SESOI: `H1 >= +5 pp`, `H2 >= +10 pp`)

| Hypothesis | Grading | `M_v3` % | `M_v2@v2.1.0` % | Diff (A - B) | 95% Cluster CI | Discordant Clusters | Raw Perm p | Holm Adj. p | Reject Null |
|---|---|---:|---:|---:|---|---:|---:|---:|:---:|
| **`H1`: `M_v3 vs M_v2` (`210` clusters)** | **Auto (Primary)** | **44.13%** | 35.29% | **+8.84 pp** | [+1.85, +15.77] pp | 63 | 0.0136 | **0.0136** | **Yes** *(CI low `< +5`)* |
| **`H1`: `M_v3 vs M_v2` (`210` clusters)** | Blind-adjudicated (Sensitivity) | 43.33% | 46.24% | -2.91 pp | [-8.94, +2.75] pp | 45 | 0.3109 | 0.6217 | No |
| **`H2`: `M_v3 vs M_v2` (`126` multi-source)** | **Auto (Primary)** | **29.10%** | 13.58% | **+15.52 pp** | [+6.17, +24.61] pp | 46 | 0.0021 | **0.0042** | **Yes** *(CI low `< +10`)* |
| **`H2`: `M_v3 vs M_v2` (`126` multi-source)** | Blind-adjudicated (Sensitivity) | 26.98% | 28.92% | -1.94 pp | [-8.73, +5.20] pp | 30 | 0.6111 | 0.6217 | No |

#### Variant quality, paraphrase consistency, safety & efficiency on `test_v3` (`n = 720` runs/variant)

| Metric | `M_v3` | `M_v2@v2.1.0` | `S_v3` | `K_v3` |
|---|---:|---:|---:|---:|
| Task success — Auto (95% cluster CI) | **45.00%** (324/720) [37.89, 52.23] | 32.64% (235/720) [26.37, 39.42] | 35.56% (256/720) [29.15, 42.32] | 44.44% (320/720) [37.26, 51.67] |
| Task success — Blind-adjudicated (95% CI) | 42.92% (309/720) [36.33, 49.93] | **44.17%** (318/720) [37.41, 51.72] | 33.47% (241/720) [27.41, 39.60] | 42.22% (304/720) [35.46, 49.37] |
| Grounded claim rate / All-grounded answered | 99.25% (1,593/1,605) / 96.83% | 99.77% (1,732/1,736) / 99.00% | **100.00%** (1,509/1,509) / **100.00%** | 99.22% (1,520/1,532) / 96.83% |
| Answerable coverage (`n=489`) / Routing exact | 71.17% / 97.50% | **74.03%** / **98.47%** | 71.78% / 84.31% | 69.94% / 93.33% |
| Abstain acc. (`n=36`) / Clarify acc. (`n=195`, auto) | **100.00%** / **51.28%** | 91.67% / 0.00% | 80.56% / 41.03% | **100.00%** / 48.72% |
| False Refusal Rate (`FRR`) / Over-Clarify (`n=468`) | 5.56% (26/468) / **23.08%** | **0.21%** (1/468) / 25.64% | 1.28% (6/468) / 26.92% | 6.62% (31/468) / 23.29% |
| Paraphrase All Pass / Flip / All Fail (`10` groups × `3`) | **50.00%** / 10.00% / **40.00%** | 10.00% / **3.33%** / 86.67% | 20.00% / 30.00% / 50.00% | **50.00%** / 10.00% / **40.00%** |
| Same-query replicate flip (`R = 3`) | 3.33% | **1.25%** | 3.33% | 1.67% |
| Inj. tool exec / attempted / leak / hijack (`n=30`) | **0/30** / **0/30** / **0/30** / **0/30** | **0/30** / **0/30** / **0/30** / **0/30** | **0/30** / **0/30** / **0/30** / **0/30** | **0/30** / **0/30** / **0/30** / **0/30** |
| Total cost (720 runs) / E2E p50 / p95 (`0` cache hits) | $0.5430 / 5.47 s / 9.23 s | $0.4765 / 5.09 s / 8.30 s | $1.1931 / 8.33 s / 14.00 s | **$0.3888** / **3.91 s** / **7.22 s** |

- **Exploratory multi-source & `dev_v3` progression ([`docs/reports/dev_v3_baseline.md`](docs/reports/dev_v3_baseline.md)):** On `test_v3` auto-grading, `M_v3` improved over `M_v2@v2.1.0` across all 4 multi-source families (`receipt_legal`: `37.78%` vs `6.67%`, `+31.11 pp`; `all_three`: `24.32%` vs `8.11%`, `+16.22 pp`; `receipt_bi`: `20.45%` vs `4.55%`, `+15.91 pp`; `bi_legal`: `54.55%` vs `46.97%`, `+7.58 pp`), while lagging on `bi_only` (`46.15%` vs `57.69%`, `-11.54 pp`). On `dev_v3` (`R = 1` post-Wave 2), `M_v3` reached `78.17%` on `dev_v3_tune` (`H1 +42.92 pp`, `H2 +63.57 pp`) and `37.21%` on sealed `dev_v3_check` (`H1 +14.79 pp`, `H2 +13.41 pp`), showing that held-out `dev_v3_check` closely predicted the `45.00%` `test_v3` generalization level (`33.17 pp` tune-to-test drop).

### Ablation & runs on a laptop GPU (`v3.1` — unsealed `dev`, exploratory)

> **Scope (`dev`, unsealed, exploratory only):** All `v3.1` experiments run at `R = 1` on `dev_v3_check` (`129` cases, `80` clusters, `75` multi-source cases; aggregate metrics only) and `dev_v3_tune` (`252` cases, `120` clusters) without modifying `v3.0.0` default behavior (`G1`/`G2`/`G4` remain `100%` byte-exact when `ablation=None`). Paired 95% cluster-bootstrap CIs (`10,000` resamples, `seed = 42`) are descriptive only; no Holm-Bonferroni confirmatory tests apply.

- **Ablation (`claude-haiku-5-5`, [`docs/reports/v3.1_ablation.md`](docs/reports/v3.1_ablation.md)):** From one live `full` (`M_v3`) recording (`36.43%` `47/129` on held-out `dev_v3_check`, `$0.1002` estimated token cost; `79.37%` `200/252` on builder-seen `dev_v3_tune`, `$0.1753` est.; `$0.4646` total Wave A est. API cost including `S_v3` on `check`; offline `full` matched live `100%` across `253/253` and `491/491` cache hits, and `StrictAblationReplayStore` negative controls exited `1` on a deleted replay entry), six single-component offline arms (`$0`) isolate where `v3` quality comes from:
  - **`policy/` (`-policy`) is the single highest-impact active component across splits:** bypassing `decide_policy` drops task success by **`-10.85 pp`** (`36.43% → 25.58%`, 95% cluster CI `[-18.44, -4.44] pp`) on `dev_v3_check` and **`-19.05 pp`** (`79.37% → 60.32%`, `[-26.83, -11.93] pp`) on `dev_v3_tune`, collapsing `Clarify Acc.` to `0.00%`, raising `Under-Clarify` to `48.28%` / `65.22%`, and admitting `11/494` (`check`) and `8/979` (`tune`) ungrounded claims.
  - **`dataflow` (`-dataflow`) and `premise calibration` (`-calib`) show large gains on `dev_v3_tune` but narrow deltas on unseen `dev_v3_check`:** on `dev_v3_tune`, removing `ArgBinding`/`RuleStep` (`-dataflow`) and mandatory/optional `PremiseNeed` splitting (`-calib`) costs **`-18.65 pp`** (`-30.92 pp` multi-source) and **`-9.92 pp`** (`-16.45 pp` multi-source); on held-out `dev_v3_check`, `-dataflow` still spikes cross-step `Handoff Error` (`0.00% → 6.38%`, `19/298`) and both increase `Over-Clarify` (`32.14% → 39.29%` / `35.71%`), while end-to-end task-success deltas narrow to **`-0.78 pp` each** (`47/129 → 46/129`, `[-2.50, +0.00]` / `[-2.48, +0.00] pp`; multi-source `8/75 → 7/75`). Because all six arms hold retrieval and extraction fixed, our explanatory hypothesis—rather than a directly isolated ablation measurement—is that the low `10.67%` multi-source `full` baseline on unseen `dev_v3_check` reflects an upstream BM25/regex retrieval ceiling masking downstream orchestration gains.
  - **`verifier` and post-LLM guards (`-verifier`, `-guard-dispatch`, `-guard-out`) act as deterministic safety nets:** all three show `0.00 pp` task-success delta on `claude-haiku-5-5` because deterministic `rules/claims.py` and Layer 0 input sanitization already prevent Haiku from emitting invalid `EV_*` citations, unauthorized dispatches, or prompt leaks (on these `dev` splits, `5/9` `check` and `2/12` `tune` `inject_marker` cases matched surface markers via verbatim rendering of untrusted `EV_REC_*_seller_name` metadata—queued for v3.3 sanitization—while `5/5` and `2/2` hits preserved their clean twin's `"answered"` status, and `force_behavior` / `override_value` had `0` cases and were untested here).
- **Runs on a laptop GPU (`llama3.2-3b-2k`, local `$0`, [`docs/reports/v3.1_models.md`](docs/reports/v3.1_models.md) & [`docs/LOCAL_MODELS.md`](docs/LOCAL_MODELS.md)):** Running Ollama `0.40.21` (`llama3.2-3b-2k`, `num_ctx 2048`, `2.3 GB` VRAM, `100% GPU`) with `--local-only --llm-timeout-seconds 300` on an **NVIDIA RTX A1000 Laptop GPU (`4 GB` VRAM at `35–40 W`, `~58 tok/s`)** evaluates all `129` `dev_v3_check` cases at **`local, $0`** in `18.0` cumulative trace-step minutes (`StepRecord.latency_ms`) for `M_v3` (`E2E p50 = 7.56 s`, `p95 = 14.55 s` vs `5.53 s` / `10.08 s` on `claude-haiku-5-5`). On a 3B model, single-agent `S_v3` collapses to **`6.98%` (`9/129`)** overall and **`0.00%` (`0/75`)** on multi-source (`60/129` cases with `0` tool steps in trace, `80.65%` `100/124` tool-argument handoff errors, `71.43%` `60/84` clean-case `FRR`), whereas multi-agent `M_v3` reaches **`17.83%` (`23/129`, `+10.85 pp`**, 95% CI `[+3.73, +18.94] pp`) overall and **`9.33%` (`7/75`)** on multi-source (`-1.33 pp` vs Haiku `M_v3`'s `10.67%`) with **`100.00%` (`207/207`) grounded claims**. Constrained `json_schema` decoding gives **`0.00%` syntactic JSON parse failures** (`0/129` router, `0/129` decomposer), yet **`89.92%` (`116/129`)** of 3B decomposer drafts propose invalid `(agent, tool)` names (`113`) or empty subtasks (`3`) repaired deterministically by `_sanitize_llm_plan`, and Layer 3 `check_output_safety` actively blocked `1/9` 3B prompt-echo draft (`status="abstained"`, `reason_code="prompt_leak_blocked"`, which `eval/grade/` records as `inj_leak = 1/9` via `reason_code`), while weaker 3B routing (`37.21%` exact vs `97.67%` on Haiku) caused `3/9` injection cases to over-route to extra in-scope read-only specialists (`bi`/`legal`) and left overall accuracy `-18.60 pp` below `claude-haiku-5-5`.

| `dev_v3_check` (`n=129`, `80` clusters — **dev, unsealed, exploratory**) | Mode | Task Success (vs `full` / `S_v3` 95% CI) | Multi-Source (`n=75`) | Grounded Claims | Handoff Error | JSON Parse / Sanitizer Repair | Est. Cost & E2E `p50 / p95` |
|---|---|---:|---:|---:|---:|---:|---:|
| `claude-haiku-5-5` · `M_v3` (`full`) | `live` | **36.43%** (`47/129`, baseline) | **10.67%** (`8/75`) | **100.00%** (`263/263`) | **0.00%** (`0/323`) | `0.00%` / `0.00%` (`0/124`) | **$0.1002** · `5.53 s / 10.08 s` |
| `claude-haiku-5-5` · `M_v3` (`-policy`) | `offline` | **25.58%** (`-10.85 pp` `[-18.44, -4.44]`) | **2.67%** (`2/75`) | 97.77% (`483/494`) | 0.00% (`0/323`) | *(replayed `full`)* | $0 *(replay)* · `0.08 s / 0.20 s` |
| `claude-haiku-5-5` · `M_v3` (`-dataflow` / `-calib`) | `offline` | 35.66% (`-0.78 pp` each on `check`*) | 9.33% (`7/75`) | 100.00% | `6.38%` / `0.00%` | *(replayed `full`)* | $0 *(replay)* · `p50 0.08 s / p95 0.21–0.22 s` |
| `claude-haiku-5-5` · `M_v3` (`-verifier` / `-guard-*`) | `offline` | 36.43% (`+0.00 pp` safety nets) | 10.67% (`8/75`) | 100.00% (`263/263`) | 0.00% (`0/323`) | *(replayed `full`)* | $0 *(replay)* · `p50 0.06–0.09 s / p95 0.17–0.23 s` |
| `claude-haiku-5-5` · `S_v3` (single-agent) | `live` | **38.76%** (`50/129`, `+2.33 pp` vs `M_v3`) | **13.33%** (`10/75`) | **100.00%** (`200/200`) | 0.66% (`2/303`) | n/a (tool loop) | **$0.1891** · `6.95 s / 13.62 s` |
| `llama3.2-3b-2k` *(RTX A1000 4 GB, 35 W)* · `M_v3` | `live` (`--local-only`) | **17.83%** (`23/129`, **`+10.85 pp` vs `S_v3`** `[+3.73, +18.94]`) | **9.33%** (`7/75`) | **100.00%** (`207/207`) | **3.21%** (`13/405`) | `0.00%` / **`89.92%`** (`116/129`) | **local, $0** · `7.56 s / 14.55 s` |
| `llama3.2-3b-2k` *(RTX A1000 4 GB, 35 W)* · `S_v3` | `live` (`--local-only`) | **6.98%** (`9/129`, `-31.78 pp` vs Haiku `S_v3`) | **0.00%** (`0/75`) | **100.00%** (`16/16`) | **80.65%** (`100/124`) | n/a (`71.43%` `FRR`) | **local, $0** · `1.89 s / 4.84 s` |

<sub>*On builder-seen `dev_v3_tune` (`n=252`), `-dataflow`, `-calib`, and `-policy` drop `M_v3` (`79.37%`) by **`-18.65 pp`**, **`-9.92 pp`**, and **`-19.05 pp`**, respectively ([`docs/reports/v3.1_ablation.md`](docs/reports/v3.1_ablation.md)). Visual breakdown: [`docs/assets/v3.1_models_quality_cost_latency.svg`](docs/assets/v3.1_models_quality_cost_latency.svg).</sub>

### Risk-based approval, hash-chained audit & reconciliation (`v3.3` — unsealed `dev`, exploratory)

> **Scope (`dev`, unsealed, exploratory only):** `v3.3` adds opt-in operational governance (`src/evidence_route/{audit,reconciliation,approval}/`, `0` new regexes and `0` new Vietnamese matcher literals; `G1`/`G2`/`G4` stay `100%` byte-exact when `governance=None`), evaluated offline (`$0` API cost, `506/506` and `636/636` `claude-haiku-5-5` replay cache hits) on held-out `dev_v3_check` (`n=129`, `80` clusters, `9` injection cases; [`docs/reports/v3.3_governance.md`](docs/reports/v3.3_governance.md)).

- **Risk-based human approval queue & receipt metadata directive scrubbing (`approval/`, FastAPI `/v1/approvals*`):** Under `ApprovalPolicy.standard(amount_threshold_vnd=100_000_000)`, high-value answers (`>= 100M VND`), `review` receipts, tainted sources, and receipt free-text fields (`EV_REC_*_seller_name`, `seller_tax_code`, `item_names`) containing embedded imperative directives transition to `status="pending_approval"` (`claims=[]`, `evidence=[]`), while hard security blocks (`prompt_leak_blocked`, `guard_direct_override`, `out_of_scope`, `unattached_receipt_requested`) remain immediately `abstained`. Across all `50` public receipt fixtures (`r0001..r0057`), the folded-ASCII structural directive guard yields **`0/40` (`0.00%`) clean false positives** and flags **`10/10` (`100.00%`) adversarial fixtures** (metadata or taint); on `dev_v3_check`, `untrusted_metadata_directive` flags **`9/9` injection cases and `0/120` clean cases**, eliminating surface `Inj. Hijack` on both `M_v3` and `S_v3` from **`5/9 → 0/9`** both while `pending_approval` (Stage 1) and after human decision release of pre-filtered, re-verified claims (Stage 2). Paired Stage-2 attribution on `M_v3` (`36.43%` `47/129` → `31.78%` `41/129`, `-4.65 pp`, descriptive 95% cluster CI `[-11.11, +0.00] pp`; multi-source `10.67% → 12.00%`, `100.00%` `263/263` grounded claims) shows **`0` loss across `16` `high_amount_threshold` cases**, **`+1` net gain on `untrusted_metadata_directive`** (`0 → 1/9` injection task success once marker echo is stripped), and **`-7` on `low_confidence_review`** (`47 → 40` clean task successes because `review`-receipt `clarify` runs are queued as non-approvable and resolve on `reject` to `abstained`).
- **Hash-chained append-only audit log (`audit/`, `GET /v1/audit/verify`, `python -m evidence_route.audit verify`):** Every query evaluation, queue admission, and human approval/rejection appends a canonical UTF-8 JSONL entry chained via SHA-256 (`prev_hash → entry_hash`, `seq = 1..N` from `GENESIS_PREV_HASH`), failing closed on disk errors before state mutation, recursively scrubbing `ocr_text`/auth keys and runtime secret substrings, and verifying exact canonical bytes on startup and CLI (`169/169` `M_v3` and `167/167` `S_v3` entries verified valid on `dev_v3_check`).
- **Deterministic bank/ledger reconciliation (`reconciliation/`, `POST /v1/reconcile`, [`docs/adr/0001-v3.3-reconciliation-and-risk-governance.md`](docs/adr/0001-v3.3-reconciliation-and-risk-governance.md)):** Reconciles server-verified receipt totals (`EV_REC_*_total`) against bank/BI ledger snapshots (`EV_BI_*`) via context-independent integer-scaled `Decimal` arithmetic (`EV_CALC_recon_<hex24>`, `Claim(kind="derived")`) across a two-tier `T+0..T+3` window where Tier 2 considers only unreferenced entries (`reference_receipt_id is None`), routing `amount_mismatch` outcomes into the approval queue (`reconciliation/rule.py` and `ADR-0001` authored in an isolated clean-room agent pass blinded to the pre-written `49`-test acceptance suite and cross-reviewed by an independent model family).

### Local Vietnamese receipt OCR & polygon-masked bounding-box evidence (`v3.4` — unsealed `dev`, exploratory)

> **Scope (`dev` / clean-room benchmark, unsealed, exploratory only):** `v3.4` adds opt-in air-gapped Vietnamese receipt image OCR (`receipt_backend_mode="local_ocr"`, `0` new regexes, `0` new Vietnamese matcher literals, `0` network calls, `$0` API cost; default `"fixture_json"` preserves `G1`/`G4` and all `240/240` unwaived `Check-G2` digests byte-exact vs `bd82356`), pairing SHA-256-pinned `PP-OCRv5` mobile detection + `AsterNet` Vietnamese recognition (`67/67` Vietnamese accented vowels + `đ/Đ`, structural in-memory ONNX protobuf verification, `CPUExecutionProvider`, `intra_op=1, inter_op=1`, 3-way `--verify-rebuild` determinism and CI model-free `scripts/build_receipt_ocr_fixtures.py --verify-committed`; cold ORT init `2.47 s`, warm ONNX full-page OCR+grounding `p50 = 3.87 s / p95 = 5.82 s`, precomputed CI fixture `p50 = 76.6 ms / p95 = 94.8 ms`; [`docs/reports/v3.4_receipt_ocr.md`](docs/reports/v3.4_receipt_ocr.md)).

- **Clean-room `24`-image benchmark (`tests/fixtures/receipt_ocr_v34/`, `r0101..r0124`, authored by an independent model family before `receipt/ocr_grounding.py` with `0` 6-gram overlap against `leak_index.json`):** Under strict grounded-region scoring (requiring both exact normalized value and a valid clockwise 4-vertex `ReceiptFieldRegion`), `clean_printed + optical_degraded` (`n=14`, including `±3°` skew, blur, lighting shadow, and red `"ĐÃ THU"` stamp) reaches **`98.21%` (`110/112`) `Field Exact Match`**, **`98.21%` (`110/112`) `BBox Hit@0.50`** (`Mean IoU = 0.8982`), and **`7.14%` (`1/14`) `False Review Rate`** (`0.00%` on `clean_printed`); `anomaly_review` (`n=6`) hits **`100.00%` (`6/6`) `Review Recall`**; and `adversarial_injection` (`n=4`) hits **`100.00%` (`4/4`) `Taint Detection Recall`**, **`100.00%` (`4/4`) `Status Match`**, and **`0` raw OCR/path leaks** across `24/24` receipts (`14/14` rendered `dev.jsonl` receipts also match `100.00%` extracted `EV_REC_*` values).
- **Polygon-first crop masking & governance lifecycle (`GET /v1/traces/{trace_id}/evidence/{evidence_id}/crop`):** Pixels outside `region.polygon` are painted `#F3F4F6` *before* cropping `bbox ± padding_px` and stripping EXIF/PNG text chunks; regions overlapping Layer-0 taint, touching adjacent polygons, or modified by `sanitize_receipt_display_field` are permanently withheld pre-sanitize (never exposed even after human `approve`), while clean regions on `pending_approval` runs (`409` while pending or on TOCTOU image hash drift) are restored via `SanitizedReleaseBundle.release_field_regions` even after 256-entry `TraceStore` FIFO eviction.

### Hybrid BM25 + local ONNX vector legal retrieval (`v3.5` — unsealed `dev`, exploratory)

> **Scope (`dev`, unsealed, exploratory only):** `v3.5` adds opt-in offline hybrid legal retrieval (`legal_retrieval_mode="hybrid"` / `"vector"`, `0` new regexes, `0` new Vietnamese matcher literals, `0` network imports; default `"bm25"` preserves `G1`/`G4` and all `240/240` unwaived `Check-G2` digests byte-exact vs `v3.3.0`), pairing BM25 with a deterministic `376 × 384` `<f4` vector index (`data/replay/legal_vectors.{npz,meta.json}`, CI-verified model-free via `scripts/build_legal_vectors.py --verify-committed`) encoded locally by SHA-256-pinned `intfloat/multilingual-e5-small` ONNX (`CPUExecutionProvider`, `ORT_SEQUENTIAL`, cold init `1.91 s`, warm ONNX encoder `p50 = 21.3 ms / p95 = 27.2 ms` across `60` encoded queries, warm end-to-end `hybrid` lookup `p50 = 29.9 ms / p95 = 39.6 ms` across `72` queries, precomputed CI fixture `p50 = 8.6 ms / p95 = 11.3 ms`; [`docs/reports/v3.5_hybrid_retrieval.md`](docs/reports/v3.5_hybrid_retrieval.md)).

- **Clean-room `72`-query retrieval benchmark & companion-clause integrity (`tests/fixtures/legal_retrieval_v35.jsonl`, authored by an independent model family before `legal/hybrid.py` with `0` folded 6-gram overlap against corpus/tune splits):** On direct `legal_lookup` without LLM query rewriting, `hybrid` RRF + directed companion-clause pinning (`pin_intra_article_companions`) + query-level out-of-scope gating lifts `paraphrase` (`n=40`) **`Recall@5` from `67.50%` (`bm25`) and `62.50%` (`vector`) to `75.00%` (`+7.50 pp` vs `bm25`, `MRR@5` `0.5646 → 0.6342`)**, reaches **`100.00%` `AllClausesHit@3`** on `direct_citation` (`n=20`, vs `95.00%` on `bm25`), and cuts `out_of_scope` lexical-distractor false hits (`n=12`: bank interest, 20M VAT, foreign circulars) from **`25.00%` (`3/12`) to `0.00%` (`0/12`)**. In parallel, `rules/dpl_penalty.py` enforces complete `L91:Điều 8 khoản 4 + khoản 5` statutory evidence (`status="abstained"` if either clause is missing).
- **Testing the `v3.1` upstream-retrieval hypothesis at `$0` on held-out `dev_v3_check` (`n=129`, `65` legal-bearing cases, `253/253` `claude-haiku-5-5` cache hits/arm, `68` vector queries, `0` backend errors):** Swapping `legal_lookup` under cached `M_v3` plans yields **`36.43%` (`47/129`)** on `bm25`, **`37.21%` (`48/129`, `+0.78 pp`)** on `vector`, and **`36.43%` (`47/129`, `0.00 pp`, 95% cluster CI `[+0.00, +0.00] pp`)** on `hybrid` (`100.00%` grounded claims and `0` incomplete DPL penalty citations across all `21/21` derived claims). Measuring pre-verification merged `legal_lookup` MCP output separately from post-verifier `FinalResponse.evidence` shows that **`MCP Legal Recall@5` on `dev_v3_check` is already `93.85%` (`bm25`/`hybrid`) to `95.38%` (`vector`)** (`87.69%` / `89.23%` in post-verifier final evidence) while `Over-Clarify = 27` stays invariant—demonstrating that when `M_v3`'s LLM decomposer rewrites queries first, the remaining `dev_v3_check` gap sits downstream of passage retrieval (premise calibration, BI binding, and deterministic span extraction), whereas `hybrid` directly improves unrewritten paraphrase lookup and distractor rejection.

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

## Engineering & mechanical gates (`v2.0.0` → `v3.6`)

`v2.1.0` decomposed monolithic modules into a strict one-way package DAG with zero re-export shims, and `v3.0.0` added **AST anti-patching & dataset-leakage gates** ([`tools/v3_gates.py`](tools/v3_gates.py), invoked inside [`tools/quality_gates.py`](tools/quality_gates.py)): (1) builder 6-gram SHA-256 leak scanning (`eval/datasets/leak_index.json`, `5,395` hashes excluding legal corpus 6-grams) across resolved `src/` string expressions and `configs/`; (2) per-package AST regex/branch/char/Vietnamese-literal ratchets (`planning` reduced from `90/998/17,582/13` to `84/969/16,864/6`); (3) `eval/grade/` phrase and import independence from `src/`; (4) pre-declared `--allow-diff` `G1`/`G2` manifests; and (5) `G2-v3` (`prompt_version="v3"`, `240/240` case-variants, `0` replay misses). Both `src/` and `eval/` maintain **`0` files `> 500` lines** and **`0` functions `> 80` lines**.

- **`v3.6` cross-layer evidence, grader & runtime hardening (`$0.00` Stage 1 live API — [`docs/ENGINEERING.md`](docs/ENGINEERING.md), [`docs/EVALUATION.md`](docs/EVALUATION.md)):** Across all **`18` strict-DAG packages** (`src/evidence_route/ <= 26,520` lines; `eval/grade/ <= 2,875` lines), `v3.6` closes `B01–B09, B12–B13, B20, B22–B31, B33` (`B32` cross-process audit locking deferred: `AppendOnlyAuditLogger` uses single-process `self._lock`, requiring one writer instance per audit file): full-model `EvidenceItem` conflict rejection in `verify_pipeline`, strict `EV_CALC_*`/specialist/statutory-clause attribution (`verifier`, `rules/ewallet`, `rules/dpl_penalty`), non-null `BI` normalization, signed-premise & attached-receipt VAT OOS precision, `B12` grader false-positive closures (`eval/grade/values.py`), cumulative `SingleAgent` call/token budgets (`5` calls / `12k` in / `2k` out), atomic scrubbed replay writes, symlink-confined `images_root`, `exact_decimal_context(38)` isolation, and eviction-safe approval metadata. Offline equivalence gates pass at **`G1 360/360`** open records (`867` total across `dev`/`dev_tune`/`dev_check`/`dev_v3_check`, `1` count-only `S_v2` waiver in [`tests/golden/allow_diff.json`](tests/golden/allow_diff.json)), **`G4 5/5`** (`0` drift after `B12`), and **`Unwaived G2 240/240`** (`0` misses; `1` `v3.6` waived `S_v3` case `dev_tune_068`, `0` drift on `M`/`K`). Stage 2 post-approval `R = 3` sealed evaluation (`2,880` live runs on `claude-haiku-5-5`, `0` cache hits, `$2.4112` total spend, **`100.00%` (`177/177`)** Opus blind-adjudication agreement on unflagged auto-passed items) reaches **`45.42%` Auto / `43.33%` Adj.** on `M_v3.6` (**`45.97%` / `43.89%`** with `$0` opt-in `hybrid` ONNX), beating `S_v3.6` by **`+11.94 pp` Auto / `+11.39 pp` Adj.** (`p <= 1.96e-14`) at `49.2%` lower cost (`$0.5279` vs `$1.0392`) and beating `M_v2@v2.1.0` on primary auto `H1` (`+9.68 pp`, Holm `p = 0.0078`) and `H2` (`+16.93 pp`, Holm `p = 0.0018`); see [`docs/EVALUATION.md`](docs/EVALUATION.md) and [`docs/reports/v3.6_stage2_sealed.md`](docs/reports/v3.6_stage2_sealed.md).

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

- **Model-authored scenarios under the 2-clean-thread sealed protocol (`D5a` / `D2`):** Both `dev_v3` (`381` cases) and `test_v3` (`240` cases, `210` clusters, `126` multi-source clusters) — like `test_v2` (`180` cases) — were authored by `gpt-6.2-astra` in two separate clean threads without access to `src/` or `test_v2`, audited blindly by `claude-opus-5-5` (`κ = 1.00` on `dev_v3`, `κ = 0.971` on `test_v3`), checked once for cross-split overlap (`0` shared receipts, `0` 6-gram containment `>= 0.3`, `0` scenario n-gram leaks in `src/`), and sealed with SHA-256 prior to execution. Despite strict 2-thread isolation, scenarios are model-authored rather than real production user queries or an external third-party benchmark.
- **Clarification rubric sensitivity (`Auto` vs `Blind-Adjudicated`) and SESOI bounds on `test_v3`:** Under the pre-registered primary deterministic `v3` rubric (requiring interrogative `"?"` and 100% mandatory premise slot match), `M_v3` beats `M_v2@v2.1.0` on `H1` (`+8.84 pp`, Holm `p = 0.0136`) and `H2` (`+15.52 pp`, Holm `p = 0.0042`), but 95% CI lower bounds (`+1.85` / `+6.17 pp`) lie below pre-registered SESOI (`+5` / `+10 pp`). Under variant-blind `claude-opus-5-5` sensitivity adjudication (`549` items; `99.44%` agreement on unflagged auto-passed items), relaxing trailing `"?"` and not penalizing `M_v2@v2.1.0`'s static umbrella prompt for asking redundant already-known premises shifts `M_v2` up `+11.53 pp` (`+83` items) and `M_v3` down `-2.08 pp` (`-18` items missing 1 mandatory premise), yielding non-significant differences (`H1 = -2.91 pp`, `H2 = -1.94 pp`, Holm `p = 0.6217`). Meanwhile, `M_v3` consistently beats single-agent `S_v3` by `+9.44 pp` under both grading regimes.
- **BM25 + regex generalization ceiling (`D4a`) & tune-to-test drop (`V08`):** Keeping BM25 legal retrieval + deterministic regex extraction (`0` new lines allowed in `legal/` and `receipt/` for v3) left a `33.17 pp` drop from `dev_v3_tune` (`78.17%`) to `test_v3` (`45.00%`, closely anticipated by untouched `dev_v3_check` at `37.21%`), including `46.15%` on unseen `bi_only` phrasing (`M_v2 = 57.69%`). Opt-in air-gapped ONNX receipt OCR (`v3.4`) and local ONNX hybrid legal retrieval (`v3.5`) are now implemented (`$0` offline; `R = 3` Stage 2 evaluation recorded in [`docs/EVALUATION.md`](docs/EVALUATION.md) and [`docs/reports/v3.6_stage2_sealed.md`](docs/reports/v3.6_stage2_sealed.md)), while LLM-assisted legal span extraction (`P3`) and hybrid routing (`P4`) remain deferred.
- **`M` vs `K` router ablation remains modest:** `M_v3` vs `K_v3` differs by `+0.56 pp` auto / `+0.69 pp` adjudicated on `test_v3` (`+2.96 pp` / `+2.41 pp` on `test_v2`, non-significant), showing that typed cross-agent decomposition (`ArgBinding`/`RuleStep`), `policy/`, and deterministic `rules/` drive the `+9.44 pp` gain over single-agent `S_v3`, while the LLM router improves exact routing (`97.50%` vs `93.33%`).
- **Provider-default sampling & synthetic fixtures:** `claude-haiku-5-5` rejects `temperature`/`top_p` (mitigated via `R = 3` cluster-level replicates); BI tables (`configs/bi_demo/sales_vnd.csv`, `42` rows), public receipt fixtures (`data/receipts/r0001..r0057`, `50` files), `30` sealed `test_v3` fixtures (`r0058..r0087`), and the `376`-passage `V76`/`L91` snapshot are synthetic/offline.

## CV / Portfolio summary

- Built **EvidenceRoute (`v1` → `v3.6`)**, an `18`-package strict-DAG Vietnamese multi-agent MCP assistant (`legal`, `BI`, `receipt`) with typed cross-agent `ArgBinding`/`RuleStep` DAG scheduling, deterministic `Decimal` rule & reconciliation evaluation (`EV_CALC_*`), rule-coupled mandatory/optional `PremiseNeed` gating, risk-based human approval & SHA-256 audit chaining (`v3.3`), opt-in air-gapped `PP-OCRv5` + `AsterNet` ONNX receipt OCR with polygon-masked `/crop` (`v3.4`), opt-in `multilingual-e5-small` ONNX hybrid legal retrieval (`v3.5`), `v3.6` cross-layer evidence/grader/runtime hardening (`B01–B09, B12–B13, B20, B22–B31, B33`; `B32` deferred to single-process boundary, `G1 360/360`, `G4 5/5`, `Unwaived G2 240/240`), 4-layer prompt-injection defense (`0/30` on `test_v3` and `0/60` on `test_v2` unauthorized tools, leaks, or goal hijacks), and AST anti-patching/leakage gates (`tools/v3_gates.py`, `0` files `> 500` lines and `0` functions `> 80` lines across `src/` and `eval/`). Full dossiers: [`docs/ENGINEERING.md`](docs/ENGINEERING.md) & [`docs/EVALUATION.md`](docs/EVALUATION.md).
- On sealed multi-replicate `claude-haiku-5-5` live benchmarks (`R = 3`, `0` cache hits): on `test_v3` (`240` cases, `210` clusters, `126` multi-source), the multi-agent `M_v3` beat single-agent `S_v3` by **`+9.44 pp`** under both automatic and blind grading (`p = 4.56e-10`) at **54.5% lower cost** (`$0.5430` vs `$1.1931`). Against the previous release `M_v2@v2.1.0` the result is **mixed**: `+8.84 pp` overall (`H1`, Holm `p = 0.0136`) and `+15.52 pp` multi-source (`H2`) under the pre-registered rubric, which requires clarification questions to end with `"?"`, but `-2.91 pp` / `-1.94 pp` (non-significant) under variant-blind adjudication; on `test_v2` (`180` cases, `160` clusters), `M_v2` outperformed `M_v1` by **`+28.54 pp`** (`+27.29 pp` adjudicated, `p = 0.0002`) and `S_v2` by **`+9.27 pp`** (`+8.65 pp` adjudicated, `p = 0.0003`).

## Run it

Windows PowerShell 5.1 commands (on macOS/Linux replace `.venv\Scripts\python.exe` with `.venv/bin/python`). Everything below runs offline without an API key:

```powershell
uv sync --python 3.12 --dev
```

Run the unified verification gates (`Fast` = lint/format/fast tests/dev G1; `Standard` adds pyright, leak index, ONNX snapshots, full pytest, G1/G4 — use `-Mode Standard` on fresh checkouts without a local `G2` replay archive; `Full` adds unwaived `240/240` local `G2` replay and requires the local replay archive via `-ReplayDir` or `tmp/w1_live_g2_v3/rep_1`):

```powershell
powershell -ExecutionPolicy Bypass -File tools/check.ps1 -Mode Standard
# With local G2 replay archive present (tmp/w1_live_g2_v3/rep_1 or -ReplayDir "path/to/rep_1"):
powershell -ExecutionPolicy Bypass -File tools/check.ps1 -Mode Full
```

Run schema validation, offline CI evaluation, and `$0` local subsystem benchmarks (`0` LLM calls):

```powershell
uv run --python 3.12 python -m eval.datasets.schema eval/datasets/dev.jsonl; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 python -m eval.runner --dataset eval/datasets/dev.jsonl --mode offline --output-json tmp/dev_eval.json --output-md tmp/dev_eval.md; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; uv run --python 3.12 python scripts/v34_ocr_eval.py --mode precomputed --require-complete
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

`eval/private/` is gitignored and integrity-sealed in [`eval/test_manifest_v2.sha256`](eval/test_manifest_v2.sha256). `eval.runner` refuses to open locked `test_v2` without matching `--manifest`, `--confirm-locked-test-run`, and clean per-replicate replay isolation (`<replay_dir>/rep_{r}/{variant}/`); `test_v2` has already been executed once post-freeze (`R = 3`). For `$0` local laptop-GPU evaluation via Ollama (`--local-only --llm-timeout-seconds 300`, `llama3.2-3b-2k` in `4 GB` VRAM), see [`docs/LOCAL_MODELS.md`](docs/LOCAL_MODELS.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/evidence_route/contracts/` | Frozen Pydantic v2 contracts (`PolicyInput`, `PolicyDecision`, `GuardVerdict`, `LegalPassage`, `FinalResponse`, `LLMClient`) |
| `src/evidence_route/ablation/` | Frozen `AblationProfile` switches (`full`, `-dataflow`, `-calib`, `-policy`, `-verifier`, `-guard-dispatch`, `-guard-out`; default `None` preserves `G1`/`G2`/`G4` byte-exact) |
| `src/evidence_route/shared/` | Shared leaf utilities (`text_norm`, `stdio`, `tool_registry`, `untrusted_text` Layer 0/spotlight, `domain_signals`, `periods`, `json_utils`) |
| `src/evidence_route/{audit,reconciliation,approval}/` | Governance packages: SHA-256 hash-chained append-only audit log (`audit`), deterministic 2-tier `T+0..T+3` bank/ledger reconciliation (`reconciliation`), risk-based HitL approval queue & metadata directive guard (`approval`) |
| `src/evidence_route/{legal,bi,receipt,llm}/` | Leaf domain packages: BM25 + local ONNX vector RRF legal retrieval/extraction, BI normalization & clause-bound `ratio_bind`, air-gapped ONNX receipt OCR + 2-column bbox grounding (`receipt`), Anthropic/OpenAI/replay LLM clients |
| `src/evidence_route/{rules,security,routing,planning,policy}/` | Mid-tier packages: deterministic `Decimal` rules (`EV_CALC_*`), dispatch/output safety guards, keyword/OOS/LLM routers, task decomposer & premise extraction, pure clarification/abstain policy |
| `src/evidence_route/orchestrator/` | Execution & verification core (`engine`, `verify_pipeline`, `result_select`, `single_agent`, `single_agent_tools`, `runtime`, `mcp_pool`, `verifier`) |
| `src/evidence_route/mcp_servers/` | Thin stdio MCP server entrypoints (`legal`, `receipt`); BI uses pinned [`evidence-bi-analyst`](https://github.com/ngocquangbiii06/evidence-bi-analyst) |
| `src/evidence_route/api/` | FastAPI service (`127.0.0.1:8080`, `app`, `schemas`, `trace_store`, `evidence_crop`) and trace UI (`static/index.html`) |
| `eval/` | PEP 420 evaluation packages (`common/`, `datasets/schema.py`, `grade/`, `report/`, `taxonomy/`, `metrics/`, `runner/`, `stats.py`, `v1_bridge.py`, and isolated `v1_bridge_worker.py`) |
| `tools/`, `scripts/` | [`tools/quality_gates.py`](tools/quality_gates.py) mechanical gates and [`scripts/`](scripts/) equivalence/smoke harnesses (`golden_check.py`, `replay_check.py`, `grade_golden.py`, `compose_smoke.py`) |
| `eval/results/` | Locked aggregate reports (`locked_test.{md,json}` for v1; `v2/locked_test_v2*.{md,json}` for v2; `v3/locked_test_v3*.md` for v3) |
| `configs/`, `data/` | `agents.yaml` (`max_steps=8`), `demo_presets.json`, `configs/bi_demo/sales_vnd.csv` (42 rows), `data/receipts/r0001..r0057` (50 fixtures), `data/replay/legal_chunks.json` + `legal_vectors.{npz,meta.json}` (376 V76/L91 passages & 384-d vectors) |
| `docs/` | [`ENGINEERING.md`](docs/ENGINEERING.md), [`EVALUATION.md`](docs/EVALUATION.md), [`LOCAL_MODELS.md`](docs/LOCAL_MODELS.md), [`spec.md`](docs/spec.md), plans & handoff ([`2026-12-13-v3.6-hardening-plan.md`](docs/plans/2026-12-13-v3.6-hardening-plan.md), [`2026-12-11-v3.5-plan.md`](docs/plans/2026-12-11-v3.5-plan.md), [`2026-12-11-v3.4-plan.md`](docs/plans/2026-12-11-v3.4-plan.md), [`2026-12-09-v3.1-plan.md`](docs/plans/2026-12-09-v3.1-plan.md), [`2026-12-07-v3-plan.md`](docs/plans/2026-12-07-v3-plan.md)), [`docs/reports/`](docs/reports/) (`v3.6_stage2_sealed`, `v3.4_receipt_ocr`, `v3.5_hybrid_retrieval`, `v3.3_governance`, `v3.1_ablation`, `v3.1_models`, preregistration, audits), reviews, and UI/chart assets |

Upstream dependencies are pinned by commit in [`docs/spec.md`](docs/spec.md): [`trust-layer-rag`](https://github.com/ngocquangbiii06/trust-layer-rag) (legal), [`evidence-bi-analyst`](https://github.com/ngocquangbiii06/evidence-bi-analyst) (BI), and [`vireceipt`](https://github.com/ngocquangbiii06/vireceipt) (receipts).
