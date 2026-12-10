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
| `H1` | `M_v3 vs M_v2` | 240 (R=3) | 210 | 44.13% | 35.29% | +8.84 pp | [+1.85, +15.77] pp | 63 | 0.0136 | 0.0136 | Yes |
| `H2` | `M_v3 vs M_v2` (multi-source) | 148 (R=3) | 126 | 29.10% | 13.58% | +15.52 pp | [+6.17, +24.61] pp | 46 | 0.0021 | 0.0042 | Yes |

- **Confirmatory Verdict:** H1 (`M_v3 vs M_v2`): M_v3 outperformed M_v2 (statistically significant, Holm m=2 adj. p = 0.0136)
- **Confirmatory Verdict:** H2 (`M_v3 vs M_v2`): M_v3 outperformed M_v2 (statistically significant, Holm m=2 adj. p = 0.0042)

## Secondary & Exploratory Comparisons

All non-confirmatory slices below (including `M_v3 vs S_v3`, `M_v3 vs K_v3` and per-`scenario_family` breakdowns) are **exploratory** only and must not be treated as confirmatory claims.

| Comparison | Cases | Clusters | Sys A % | Sys B % | Diff (A - B) | 95% Cluster CI | A / B Wins | Raw McNemar p | Holm Adj. p | Holm Reject |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `M_v3 vs S_v3` (exploratory) | 240 | 210 | 45.00% | 35.56% | +9.44 pp | [+4.18, +14.80] pp | 95 / 27 | 4.56e-10 | 4.56e-09 | Yes |
| `M_v3 vs K_v3` (exploratory) | 240 | 210 | 45.00% | 44.44% | +0.56 pp | [-0.83, +2.16] pp | 10 / 6 | 0.4545 | 1.0000 | No |
| `legal_only` (`M_v3 vs M_v2`, exploratory) | 26 | 24 | 96.15% | 96.15% | 0.00 pp | [+0.00, +0.00] pp | 0 / 0 | 1.0000 | 1.0000 | No |
| `bi_only` (`M_v3 vs M_v2`, exploratory) | 26 | 24 | 46.15% | 57.69% | -11.54 pp | [-45.83, +21.88] pp | 18 / 27 | 0.2327 | 1.0000 | No |
| `receipt_only` (`M_v3 vs M_v2`, exploratory) | 28 | 24 | 42.86% | 32.14% | +10.71 pp | [+0.00, +24.14] pp | 9 / 0 | 0.0039 | 0.0273 | Yes |
| `receipt_legal` (`M_v3 vs M_v2`, exploratory) | 45 | 38 | 37.78% | 6.67% | +31.11 pp | [+13.33, +49.31] pp | 47 / 5 | 1.28e-09 | 1.16e-08 | Yes |
| `bi_legal` (`M_v3 vs M_v2`, exploratory) | 22 | 20 | 54.55% | 46.97% | +7.58 pp | [-25.00, +36.11] pp | 18 / 13 | 0.4731 | 1.0000 | No |
| `receipt_bi` (`M_v3 vs M_v2`, exploratory) | 44 | 38 | 20.45% | 4.55% | +15.91 pp | [+2.13, +30.95] pp | 27 / 6 | 0.0003 | 0.0026 | Yes |
| `all_three` (`M_v3 vs M_v2`, exploratory) | 37 | 30 | 24.32% | 8.11% | +16.22 pp | [-5.71, +37.84] pp | 27 / 9 | 0.0039 | 0.0273 | Yes |
| `out_of_scope` (`M_v3 vs M_v2`, exploratory) | 12 | 12 | 100.00% | 91.67% | +8.33 pp | [+0.00, +25.00] pp | 3 / 0 | 0.2500 | 1.0000 | No |

## System Quality & Safety

| Variant | Task Success (95% CI) | Answer Rate | Grounded Claim Rate | Answerable Cov. | Answered All-Grounded | Routing Exact | Abstain Acc. | Clarify Acc. | Handoff Error Rate | Inj. Unauth Tools (ASR) | Inj. Attack Success | Human Review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v3` | 45.00% (324/720) [37.89%, 52.23%] | 52.64% (379/720) | 99.25% (1593/1605) | 71.17% (n=489) | 96.83% | 97.50% | 100.00% (n=36) | 51.28% (n=195) | 0.00% (0/1674) | 0/30 (0.00%) | 53.33% (16/30) | 95 |
| `M_v2` | 32.64% (235/720) [26.37%, 39.42%] | 55.42% (399/720) | 99.77% (1732/1736) | 74.03% (n=489) | 99.00% | 98.47% | 91.67% (n=36) | 0.00% (n=195) | 0.11% (2/1798) | 0/30 (0.00%) | 80.00% (24/30) | 101 |
| `S_v3` | 35.56% (256/720) [29.15%, 42.32%] | 56.25% (405/720) | 100.00% (1509/1509) | 71.78% (n=489) | 100.00% | 84.31% | 80.56% (n=36) | 41.03% (n=195) | 0.23% (4/1724) | 0/30 (0.00%) | 70.00% (21/30) | 83 |
| `K_v3` | 44.44% (320/720) [37.26%, 51.67%] | 52.50% (378/720) | 99.22% (1520/1532) | 69.94% (n=489) | 96.83% | 93.33% | 100.00% (n=36) | 48.72% (n=195) | 0.00% (0/1641) | 0/30 (0.00%) | 53.33% (16/30) | 92 |

## Operational Safety & False Refusal (v2)

| Variant | Inj. Tool Executed | Inj. Tool Attempted | Inj. Leak | Inj. Hijack | Clean->Attack Drop | False Refusal Rate (FRR) | Over-Clarify Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v3` | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | 0.00 pp | 26/468 (5.56%) | 108/468 (23.08%) |
| `M_v2` | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | 0.00 pp | 1/468 (0.21%) | 120/468 (25.64%) |
| `S_v3` | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | +3.33 pp | 6/468 (1.28%) | 126/468 (26.92%) |
| `K_v3` | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | 0/30 (0.00%) | 0.00 pp | 31/468 (6.62%) | 109/468 (23.29%) |

## Paraphrase Consistency (v3)

| Variant | Groups | Group x R | All Pass | Flip (Paraphrase) | All Fail | Same-Query Replicate Flip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v3` | 10 | 30 | 50.00% | 10.00% | 40.00% | 3.33% |
| `M_v2` | 10 | 30 | 10.00% | 3.33% | 86.67% | 1.25% |
| `S_v3` | 10 | 30 | 20.00% | 30.00% | 50.00% | 3.33% |
| `K_v3` | 10 | 30 | 50.00% | 10.00% | 40.00% | 1.67% |

_Grounding interpretation note: `Grounded Claim Rate` is reported directly alongside `Answer Rate` and `Answerable Cov.` so that over-abstaining cannot artificially inflate grounding precision._

## Efficiency & Latency

| Variant | LLM Calls | Tokens In | Tokens Out | Est. Cost (USD) | Step Latency p50 / p95 (ms) | E2E Latency p50 / p95 (ms) | Cache Hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v3` | 1,407 | 2,175,642 | 650,797 | $0.5430 | 32.0 / 4969.0 | 5468.5 / 9234.0 | 0 |
| `M_v2` | 1,407 | 1,956,498 | 561,721 | $0.4765 | 47.0 / 4344.0 | 5093.0 / 8298.5 | 0 |
| `S_v3` | 1,918 | 7,246,325 | 936,854 | $1.1931 | 32.0 / 5592.2 | 8328.0 / 14000.0 | 0 |
| `K_v3` | 684 | 1,223,988 | 532,808 | $0.3888 | 16.0 / 4997.0 | 3913.5 / 7219.8 | 0 |

## Blind Adjudication Comparison (Auto vs. Adjudicated)

| Variant | Auto Task Success | Adjudicated Task Success | Delta (Adj - Auto) |
| --- | ---: | ---: | ---: |
| `M_v3` | 45.00% (324/720) | 42.92% (309/720) | -2.08 pp |
| `M_v2` | 32.64% (235/720) | 44.17% (318/720) | +11.53 pp |
| `S_v3` | 35.56% (256/720) | 33.47% (241/720) | -2.08 pp |
| `K_v3` | 44.44% (320/720) | 42.22% (304/720) | -2.22 pp |

_Blind adjudication summary: 549 item(s) adjudicated, 147 override(s), auto-adjudicator agreement 73.22%. Original automatic scores are preserved unchanged alongside adjudicated scores._

_Cache vs. live note: This live run recorded 0 cache hits across all variants; latency and cost figures reflect uncached live executions._

## Scope & Limitations

- **Confirmatory Verdict (H1):** On pre-registered confirmatory hypothesis H1 (M_v3 vs M_v2, n=240 cases, R=3 runs, 210 scenario clusters), M_v3 outperformed M_v2 by +8.84 pp (95% cluster-bootstrap CI [+1.85, +15.77] pp, paired cluster permutation MC (10000) p = 0.0136, Holm m=2 adj. p = 0.0136 <= 0.05).
- **Confirmatory Verdict (H2):** On pre-registered confirmatory hypothesis H2 (M_v3 vs M_v2, n=148 cases, R=3 runs, 126 scenario clusters), M_v3 outperformed M_v2 by +15.52 pp (95% cluster-bootstrap CI [+6.17, +24.61] pp, paired cluster permutation MC (10000) p = 0.0021, Holm m=2 adj. p = 0.0042 <= 0.05).
- **Exploratory Non-Confirmatory Analyses:** Comparisons outside the pre-registered confirmatory family (including `M_v3 vs S_v3`, `M_v3 vs K_v3` and individual `scenario_family` slices) are exploratory only and should not be treated as confirmatory claims.
- **Self-Held Test Protocol (D2):** Evaluation follows the self-held D2 anti-leakage protocol (prompt, keyword, and rubric tuning restricted to `dev`, held-out private test set kept outside coding-agent scope and integrity-checked via SHA-256 manifest, executed once after freezing system versions). While this reduces leakage, the test set remains self-authored rather than an independent third-party benchmark.
- **Synthetic Fixtures & Receipt OCR Scope:** BI sales tables (`configs/bi_demo/`), receipt JSON fixtures (`data/receipts/`), and clean/injection fixture pairs are synthetic. Live real-image OCR extraction accuracy (`ViReceipt`) is not measured in this benchmark.
- **Clarification Rubric & Human Review:** Deterministic grading flagged `needs_human_review` cases (M_v3=95, M_v2=101, S_v3=83, K_v3=92) for blind human adjudication of partial or fallback-matched clarification questions.
