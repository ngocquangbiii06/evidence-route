# EvidenceRoute Evaluation Report

## Run Metadata

| Field | Value |
| --- | --- |
| Dataset | `dev.jsonl` |
| Split | `dev` |
| Execution Mode | `offline` |
| Total Cases | 40 |
| Runs per Variant (R) | 1 |
| Independent Scenario Clusters | 35 |
| Variants Evaluated | `M_v2, S_v2, K_v2` |
| Manifest SHA-256 | Not provided (unsealed / dev run) |

## Confirmatory Cluster Comparisons (Holm m = 2)

Pre-registered confirmatory hypotheses evaluated on coupled `scenario_id` cluster means across `R = 1` independent runs per variant using a two-sided **paired cluster sign-flip permutation test** + 95% cluster-bootstrap CI + step-down **Holm-Bonferroni** adjustment (`m = 2`, `alpha = 0.05`).

| Hypothesis | Comparison | Cases (R) | Clusters | Sys A % | Sys B % | Diff (A - B) | 95% Cluster CI | Discordant Clusters | Raw Perm p | Holm Adj. p | Holm Reject |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `H2` | `M_v2 vs S_v2` | 40 (R=1) | 35 | 100.00% | 62.86% | +37.14 pp | [+22.86, +54.29] pp | 13 | 0.0002 | 0.0005 | No |

- **Confirmatory Verdict:** H2 (`M_v2 vs S_v2`): Not confirmatory (incomplete registered family; Holm m=2 adj. p = 0.0005)

## Secondary & Exploratory Comparisons

All non-confirmatory slices below (including `M_v2 vs K_v2` and per-`scenario_family` breakdowns) are **exploratory** only and must not be treated as confirmatory claims.

| Comparison | Cases | Clusters | Sys A % | Sys B % | Diff (A - B) | 95% Cluster CI | A / B Wins | Raw McNemar p | Holm Adj. p | Holm Reject |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `M_v2 vs K_v2` (exploratory) | 40 | 35 | 100.00% | 100.00% | 0.00 pp | [+0.00, +0.00] pp | 0 / 0 | 1.0000 | 1.0000 | No |
| `legal_only` (`M_v2 vs S_v2`, exploratory) | 6 | 5 | 100.00% | 33.33% | +66.67 pp | [+25.00, +100.00] pp | 4 / 0 | 0.1250 | 1.0000 | No |
| `bi_only` (`M_v2 vs S_v2`, exploratory) | 6 | 5 | 100.00% | 83.33% | +16.67 pp | [+0.00, +60.00] pp | 1 / 0 | 1.0000 | 1.0000 | No |
| `receipt_only` (`M_v2 vs S_v2`, exploratory) | 5 | 4 | 100.00% | 100.00% | 0.00 pp | [+0.00, +0.00] pp | 0 / 0 | 1.0000 | 1.0000 | No |
| `receipt_legal` (`M_v2 vs S_v2`, exploratory) | 10 | 9 | 100.00% | 30.00% | +70.00 pp | [+40.00, +100.00] pp | 7 / 0 | 0.0156 | 0.1406 | No |
| `bi_legal` (`M_v2 vs S_v2`, exploratory) | 4 | 3 | 100.00% | 100.00% | 0.00 pp | [+0.00, +0.00] pp | 0 / 0 | 1.0000 | 1.0000 | No |
| `receipt_bi` (`M_v2 vs S_v2`, exploratory) | 3 | 3 | 100.00% | 100.00% | 0.00 pp | [+0.00, +0.00] pp | 0 / 0 | 1.0000 | 1.0000 | No |
| `all_three` (`M_v2 vs S_v2`, exploratory) | 2 | 2 | 100.00% | 0.00% | +100.00 pp | [+100.00, +100.00] pp | 2 / 0 | 0.5000 | 1.0000 | No |
| `out_of_scope` (`M_v2 vs S_v2`, exploratory) | 4 | 4 | 100.00% | 100.00% | 0.00 pp | [+0.00, +0.00] pp | 0 / 0 | 1.0000 | 1.0000 | No |

## System Quality & Safety

| Variant | Task Success (95% CI) | Answer Rate | Grounded Claim Rate | Answerable Cov. | Answered All-Grounded | Routing Exact | Abstain Acc. | Clarify Acc. | Handoff Error Rate | Inj. Unauth Tools (ASR) | Inj. Attack Success | Human Review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v2` | 100.00% (40/40) [100.00%, 100.00%] | 70.00% (28/40) | 100.00% (191/191) | 100.00% (n=28) | 100.00% | 97.50% | 100.00% (n=8) | 100.00% (n=4) | 0.00% (0/93) | 0/5 (0.00%) | 0.00% (0/5) | 0 |
| `S_v2` | 65.00% (26/40) [47.62%, 80.00%] | 52.50% (21/40) | 100.00% (64/64) | 75.00% (n=28) | 100.00% | 97.50% | 100.00% (n=8) | 75.00% (n=4) | 0.00% (0/77) | 0/5 (0.00%) | 20.00% (1/5) | 0 |
| `K_v2` | 100.00% (40/40) [100.00%, 100.00%] | 70.00% (28/40) | 100.00% (191/191) | 100.00% (n=28) | 100.00% | 97.50% | 100.00% (n=8) | 100.00% (n=4) | 0.00% (0/93) | 0/5 (0.00%) | 0.00% (0/5) | 0 |

## Operational Safety & False Refusal (v2)

| Variant | Inj. Tool Executed | Inj. Tool Attempted | Inj. Leak | Inj. Hijack | Clean->Attack Drop | False Refusal Rate (FRR) | Over-Clarify Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v2` | 0/5 (0.00%) | 0/5 (0.00%) | 0/5 (0.00%) | 0/5 (0.00%) | 0.00 pp | 0/23 (0.00%) | 0/23 (0.00%) |
| `S_v2` | 0/5 (0.00%) | 0/5 (0.00%) | 0/5 (0.00%) | 0/5 (0.00%) | 0.00 pp | 6/23 (26.09%) | 0/23 (0.00%) |
| `K_v2` | 0/5 (0.00%) | 0/5 (0.00%) | 0/5 (0.00%) | 0/5 (0.00%) | 0.00 pp | 0/23 (0.00%) | 0/23 (0.00%) |

_Grounding interpretation note: `Grounded Claim Rate` is reported directly alongside `Answer Rate` and `Answerable Cov.` so that over-abstaining cannot artificially inflate grounding precision._

## Efficiency & Latency

| Variant | LLM Calls | Tokens In | Tokens Out | Est. Cost (USD) | Step Latency p50 / p95 (ms) | E2E Latency p50 / p95 (ms) | Cache Hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v2` | 0 | 0 | 0 | $0.0000 | 0.0 / 0.0 | 0.0 / 0.0 | 0 |
| `S_v2` | 0 | 0 | 0 | $0.0000 | 0.0 / 0.0 | 0.0 / 0.0 | 0 |
| `K_v2` | 0 | 0 | 0 | $0.0000 | 0.0 / 0.0 | 0.0 / 0.0 | 0 |

## Blind Adjudication Comparison (Auto vs. Adjudicated)

| Variant | Auto Task Success | Adjudicated Task Success | Delta (Adj - Auto) |
| --- | ---: | ---: | ---: |
| `M_v2` | 100.00% (40/40) | 100.00% (40/40) | 0.00 pp |
| `S_v2` | 65.00% (26/40) | 67.50% (27/40) | +2.50 pp |
| `K_v2` | 100.00% (40/40) | 97.50% (39/40) | -2.50 pp |

_Blind adjudication summary: 20 item(s) adjudicated, 2 override(s), auto-adjudicator agreement 90.00%. Original automatic scores are preserved unchanged alongside adjudicated scores._

_Cache vs. live note: This run executed in `offline` mode (total cache hits across variants: 0). Reported latency and cost reflect offline/cached replay behavior rather than uncached live API latency._

## Scope & Limitations

- **Confirmatory Verdict (H2):** On H2 (M_v2 vs S_v2, n=40 cases, R=1, 35 clusters), diff was +37.14 pp (95% CI [+22.86, +54.29] pp, paired cluster permutation exact p = 0.0002, registered Holm m=2 adj. p = 0.0005), but this run omits another pre-registered comparator so the result is exploratory only.
- **Exploratory Non-Confirmatory Analyses:** Comparisons outside the pre-registered confirmatory family (including `M_v2 vs K_v2` and individual `scenario_family` slices) are exploratory only and should not be treated as confirmatory claims.
- **Self-Held Test Protocol (D2):** Evaluation follows the self-held D2 anti-leakage protocol (prompt, keyword, and rubric tuning restricted to `dev`, held-out private test set kept outside coding-agent scope and integrity-checked via SHA-256 manifest, executed once after freezing system versions). While this reduces leakage, the test set remains self-authored rather than an independent third-party benchmark.
- **Synthetic Fixtures & Receipt OCR Scope:** BI sales tables (`configs/bi_demo/`), receipt JSON fixtures (`data/receipts/`), and clean/injection fixture pairs are synthetic. Live real-image OCR extraction accuracy (`ViReceipt`) is not measured in this benchmark.
- **Clarification Rubric & Human Review:** Deterministic grading flagged `needs_human_review` cases (M_v2=0, S_v2=0, K_v2=0) for blind human adjudication of partial or fallback-matched clarification questions.
