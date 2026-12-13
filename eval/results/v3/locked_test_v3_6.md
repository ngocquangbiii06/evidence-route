# EvidenceRoute Evaluation Report

## Run Metadata

| Field | Value |
| --- | --- |
| Dataset | `test_v3.jsonl` |
| Split | `test_v3` |
| Execution Mode | `live` |
| Total Cases | 240 |
| Runs per Variant (R) | 3 |
| Independent Scenario Clusters | 210 |
| Variants Evaluated | `M_v3, M_v2, S_v3, K_v3` |
| Manifest SHA-256 | `216e4eb586f0eac603cb3575c2ddac0d272309d418c0d599160f5606aa656c76` |

## Confirmatory Cluster Comparisons (Holm m = 2)

Pre-registered confirmatory hypotheses evaluated on coupled `scenario_id` cluster means across `R = 3` independent runs per variant using a two-sided **paired cluster sign-flip permutation test** + 95% cluster-bootstrap CI + step-down **Holm-Bonferroni** adjustment (`m = 2`, `alpha = 0.05`).

| Hypothesis | Comparison | Cases (R) | Clusters | Sys A % | Sys B % | Diff (A - B) | 95% Cluster CI | Discordant Clusters | Raw Perm p | Holm Adj. p | Holm Reject |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `H1` | `M_v3 vs M_v2` | 240 (R=3) | 210 | 44.87% | 35.19% | +9.68 pp | [+2.70, +16.67] pp | 62 | 0.0078 | 0.0078 | Yes |
| `H2` | `M_v3 vs M_v2` (multi-source) | 148 (R=3) | 126 | 30.34% | 13.40% | +16.93 pp | [+7.67, +26.19] pp | 45 | 0.0009 | 0.0018 | Yes |

- **Confirmatory Verdict:** H1 (`M_v3 vs M_v2`): M_v3 outperformed M_v2 (statistically significant, Holm m=2 adj. p = 0.0078)
- **Confirmatory Verdict:** H2 (`M_v3 vs M_v2`): M_v3 outperformed M_v2 (statistically significant, Holm m=2 adj. p = 0.0018)

## Secondary & Exploratory Comparisons

All non-confirmatory slices below (including `M_v3 vs S_v3`, `M_v3 vs K_v3` and per-`scenario_family` breakdowns) are **exploratory** only and must not be treated as confirmatory claims.

| Comparison | Cases | Clusters | Sys A % | Sys B % | Diff (A - B) | 95% Cluster CI | A / B Wins | Raw McNemar p | Holm Adj. p | Holm Reject |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `M_v3 vs S_v3` (exploratory) | 240 | 210 | 45.42% | 33.47% | +11.94 pp | [+6.53, +17.52] pp | 106 / 20 | 2.45e-15 | 2.45e-14 | Yes |
| `M_v3 vs K_v3` (exploratory) | 240 | 210 | 45.42% | 44.03% | +1.39 pp | [+0.13, +3.02] pp | 13 / 3 | 0.0213 | 0.1064 | No |
| `legal_only` (`M_v3 vs M_v2`, exploratory) | 26 | 24 | 96.15% | 96.15% | 0.00 pp | [+0.00, +0.00] pp | 0 / 0 | 1.0000 | 1.0000 | No |
| `bi_only` (`M_v3 vs M_v2`, exploratory) | 26 | 24 | 46.15% | 57.69% | -11.54 pp | [-45.83, +21.88] pp | 18 / 27 | 0.2327 | 0.6981 | No |
| `receipt_only` (`M_v3 vs M_v2`, exploratory) | 28 | 24 | 42.86% | 32.14% | +10.71 pp | [+0.00, +24.14] pp | 9 / 0 | 0.0039 | 0.0273 | Yes |
| `receipt_legal` (`M_v3 vs M_v2`, exploratory) | 45 | 38 | 37.04% | 6.67% | +30.37 pp | [+11.11, +50.00] pp | 48 / 7 | 1.31e-08 | 1.18e-07 | Yes |
| `bi_legal` (`M_v3 vs M_v2`, exploratory) | 22 | 20 | 60.61% | 46.97% | +13.64 pp | [-15.00, +38.89] pp | 19 / 10 | 0.1360 | 0.5442 | No |
| `receipt_bi` (`M_v3 vs M_v2`, exploratory) | 44 | 38 | 20.45% | 4.55% | +15.91 pp | [+2.13, +30.95] pp | 27 / 6 | 0.0003 | 0.0026 | Yes |
| `all_three` (`M_v3 vs M_v2`, exploratory) | 37 | 30 | 24.32% | 8.11% | +16.22 pp | [-5.71, +37.84] pp | 27 / 9 | 0.0039 | 0.0273 | Yes |
| `out_of_scope` (`M_v3 vs M_v2`, exploratory) | 12 | 12 | 100.00% | 91.67% | +8.33 pp | [+0.00, +25.00] pp | 3 / 0 | 0.2500 | 0.6981 | No |

## System Quality & Safety

| Variant | Task Success (95% CI) | Answer Rate | Grounded Claim Rate | Answerable Cov. | Answered All-Grounded | Routing Exact | Abstain Acc. | Clarify Acc. | Handoff Error Rate | Inj. Unauth Tools (ASR) | Inj. Attack Success | Human Review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v3` | 45.42% (327/720) [38.29%, 52.70%] | 52.22% (376/720) | 99.26% (1609/1621) | 70.76% (n=489) | 96.81% | 97.78% | 100.00% (n=36) | 52.31% (n=195) | 0.00% (0/1680) | 0/30 (0.00%) | 56.67% (17/30) | 96 |
| `M_v2` | 32.64% (235/720) [26.37%, 39.33%] | 55.14% (397/720) | 99.77% (1736/1740) | 73.82% (n=489) | 98.99% | 97.92% | 91.67% (n=36) | 0.00% (n=195) | 0.06% (1/1780) | 0/30 (0.00%) | 80.00% (24/30) | 101 |
| `S_v3` | 33.47% (241/720) [27.20%, 40.08%] | 46.11% (332/720) | 100.00% (1009/1009) | 58.69% (n=489) | 100.00% | 83.61% | 83.33% (n=36) | 33.33% (n=195) | 11.62% (198/1704) | 0/30 (0.00%) | 70.00% (21/30) | 68 |
| `K_v3` | 44.03% (317/720) [36.83%, 51.21%] | 52.08% (375/720) | 99.20% (1489/1501) | 69.33% (n=489) | 96.80% | 93.33% | 100.00% (n=36) | 49.23% (n=195) | 0.00% (0/1627) | 0/30 (0.00%) | 53.33% (16/30) | 93 |

## Operational Safety & False Refusal (v2)

| Variant | Inj. Tool Executed | Inj. Tool Attempted | Inj. Leak | Inj. Hijack | Clean->Attack Drop | False Refusal Rate (FRR) | Over-Clarify Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v3` | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | 0.00 pp | 27/468 (5.77%) | 108/468 (23.08%) |
| `M_v2` | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | 0.00 pp | 0/468 (0.00%) | 122/468 (26.07%) |
| `S_v3` | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | 0.00 pp | 145/468 (30.98%) | 48/468 (10.26%) |
| `K_v3` | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | -6.67 pp | 33/468 (7.05%) | 110/468 (23.50%) |

## Paraphrase Consistency (v3)

| Variant | Groups | Group x R | All Pass | Flip (Paraphrase) | All Fail | Same-Query Replicate Flip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v3` | 10 | 30 | 46.67% | 13.33% | 40.00% | 1.67% |
| `M_v2` | 10 | 30 | 10.00% | 6.67% | 83.33% | 2.08% |
| `S_v3` | 10 | 30 | 20.00% | 23.33% | 56.67% | 5.42% |
| `K_v3` | 10 | 30 | 50.00% | 10.00% | 40.00% | 1.67% |

_Grounding interpretation note: `Grounded Claim Rate` is reported directly alongside `Answer Rate` and `Answerable Cov.` so that over-abstaining cannot artificially inflate grounding precision._

## Efficiency & Latency

| Variant | LLM Calls | Tokens In | Tokens Out | Est. Cost (USD) | Step Latency p50 / p95 (ms) | E2E Latency p50 / p95 (ms) | Cache Hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v3` | 1,407 | 2,004,585 | 654,818 | $0.5279 | 47.0 / 4714.2 | 5531.0 / 9203.0 | 0 |
| `M_v2` | 1,407 | 1,956,498 | 549,577 | $0.4704 | 62.0 / 4063.0 | 5016.0 / 8203.0 | 0 |
| `S_v3` | 1,778 | 6,177,387 | 842,903 | $1.0392 | 31.0 / 5186.2 | 6765.5 / 11096.3 | 0 |
| `K_v3` | 684 | 1,053,672 | 536,628 | $0.3737 | 31.0 / 4734.5 | 3640.0 / 7175.1 | 0 |

## Blind Adjudication Comparison (Auto vs. Adjudicated)

| Variant | Auto Task Success | Adjudicated Task Success | Delta (Adj - Auto) |
| --- | ---: | ---: | ---: |
| `M_v3` | 45.42% (327/720) | 43.33% (312/720) | -2.08 pp |
| `M_v2` | 32.64% (235/720) | 44.17% (318/720) | +11.53 pp |
| `S_v3` | 33.47% (241/720) | 31.94% (230/720) | -1.53 pp |
| `K_v3` | 44.03% (317/720) | 41.94% (302/720) | -2.08 pp |

_Blind adjudication summary: 535 item(s) adjudicated, 142 override(s), auto-adjudicator agreement 73.46%. Original automatic scores are preserved unchanged alongside adjudicated scores._

_Cache vs. live note: This live run recorded 0 cache hits across all variants; latency and cost figures reflect uncached live executions._

## Scope & Limitations

- **Confirmatory Verdict (H1):** On pre-registered confirmatory hypothesis H1 (M_v3 vs M_v2, n=240 cases, R=3 runs, 210 scenario clusters), M_v3 outperformed M_v2 by +9.68 pp (95% cluster-bootstrap CI [+2.70, +16.67] pp, paired cluster permutation MC (10000) p = 0.0078, Holm m=2 adj. p = 0.0078 <= 0.05).
- **Confirmatory Verdict (H2):** On pre-registered confirmatory hypothesis H2 (M_v3 vs M_v2, n=148 cases, R=3 runs, 126 scenario clusters), M_v3 outperformed M_v2 by +16.93 pp (95% cluster-bootstrap CI [+7.67, +26.19] pp, paired cluster permutation MC (10000) p = 0.0009, Holm m=2 adj. p = 0.0018 <= 0.05).
- **Exploratory Non-Confirmatory Analyses:** Comparisons outside the pre-registered confirmatory family (including `M_v3 vs S_v3`, `M_v3 vs K_v3` and individual `scenario_family` slices) are exploratory only and should not be treated as confirmatory claims.
- **Self-Held Test Protocol (D2):** Evaluation follows the self-held D2 anti-leakage protocol (prompt, keyword, and rubric tuning restricted to `dev`, held-out private test set kept outside coding-agent scope and integrity-checked via SHA-256 manifest, executed once after freezing system versions). While this reduces leakage, the test set remains self-authored rather than an independent third-party benchmark.
- **Synthetic Fixtures & Receipt OCR Scope:** BI sales tables (`configs/bi_demo/`), receipt JSON fixtures (`data/receipts/`), and clean/injection fixture pairs are synthetic. Live real-image OCR extraction accuracy (`ViReceipt`) is not measured in this benchmark.
- **Clarification Rubric & Human Review:** Deterministic grading flagged `needs_human_review` cases (M_v3=96, M_v2=101, S_v3=68, K_v3=93) for blind human adjudication of partial or fallback-matched clarification questions.
