# EvidenceRoute Evaluation Report

## Run Metadata

| Field | Value |
| --- | --- |
| Dataset | `test_v2.jsonl` |
| Split | `test_v2` |
| Execution Mode | `live` |
| Total Cases | 180 |
| Runs per Variant (R) | 3 |
| Independent Scenario Clusters | 160 |
| Variants Evaluated | `M_v2, S_v2, K_v2, M_v1` |
| Manifest SHA-256 | `edde25af4507353134d0933c8a308125639413d68f5e4d62023288d21935a08f` |

## Confirmatory Cluster Comparisons (Holm m = 2)

Pre-registered confirmatory hypotheses evaluated on coupled `scenario_id` cluster means across `R = 3` independent runs per variant using a two-sided **paired cluster sign-flip permutation test** + 95% cluster-bootstrap CI + step-down **Holm-Bonferroni** adjustment (`m = 2`, `alpha = 0.05`).

| Hypothesis | Comparison | Cases (R) | Clusters | Sys A % | Sys B % | Diff (A - B) | 95% Cluster CI | Discordant Clusters | Raw Perm p | Holm Adj. p | Holm Reject |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `H1` | `M_v2 vs M_v1` | 180 (R=3) | 160 | 74.17% | 45.62% | +28.54 pp | [+20.62, +36.46] pp | 68 | 1.00e-04 | 0.0002 | Yes |
| `H2` | `M_v2 vs S_v2` | 180 (R=3) | 160 | 74.17% | 64.90% | +9.27 pp | [+4.58, +14.17] pp | 26 | 0.0005 | 0.0005 | Yes |

- **Confirmatory Verdict:** H1 (`M_v2 vs M_v1`): M_v2 outperformed M_v1 (statistically significant, Holm m=2 adj. p = 0.0002)
- **Confirmatory Verdict:** H2 (`M_v2 vs S_v2`): M_v2 outperformed S_v2 (statistically significant, Holm m=2 adj. p = 0.0005)

## Secondary & Exploratory Comparisons

All non-confirmatory slices below (including `M_v2 vs K_v2` and per-`scenario_family` breakdowns) are **exploratory** only and must not be treated as confirmatory claims.

| Comparison | Cases | Clusters | Sys A % | Sys B % | Diff (A - B) | 95% Cluster CI | A / B Wins | Raw McNemar p | Holm Adj. p | Holm Reject |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `M_v2 vs K_v2` (exploratory) | 180 | 160 | 73.70% | 70.74% | +2.96 pp | [-0.19, +6.48] pp | 26 / 10 | 0.0113 | 0.0680 | No |
| `legal_only` (`M_v2 vs S_v2`, exploratory) | 28 | 25 | 61.90% | 64.29% | -2.38 pp | [-11.11, +3.45] pp | 1 / 3 | 0.6250 | 1.0000 | No |
| `bi_only` (`M_v2 vs S_v2`, exploratory) | 24 | 21 | 81.94% | 81.94% | 0.00 pp | [+0.00, +0.00] pp | 1 / 1 | 1.0000 | 1.0000 | No |
| `receipt_only` (`M_v2 vs S_v2`, exploratory) | 24 | 21 | 100.00% | 100.00% | 0.00 pp | [+0.00, +0.00] pp | 0 / 0 | 1.0000 | 1.0000 | No |
| `receipt_legal` (`M_v2 vs S_v2`, exploratory) | 26 | 22 | 57.69% | 42.31% | +15.38 pp | [+3.57, +32.00] pp | 12 / 0 | 0.0005 | 0.0039 | Yes |
| `bi_legal` (`M_v2 vs S_v2`, exploratory) | 22 | 19 | 84.85% | 54.55% | +30.30 pp | [+6.67, +53.03] pp | 24 / 4 | 0.0002 | 0.0016 | Yes |
| `receipt_bi` (`M_v2 vs S_v2`, exploratory) | 20 | 18 | 75.00% | 60.00% | +15.00 pp | [+0.00, +33.33] pp | 9 / 0 | 0.0039 | 0.0273 | Yes |
| `all_three` (`M_v2 vs S_v2`, exploratory) | 16 | 14 | 25.00% | 20.83% | +4.17 pp | [+0.00, +13.33] pp | 2 / 0 | 0.5000 | 1.0000 | No |
| `out_of_scope` (`M_v2 vs S_v2`, exploratory) | 20 | 20 | 95.00% | 85.00% | +10.00 pp | [+1.67, +21.67] pp | 6 / 0 | 0.0312 | 0.1562 | No |

## System Quality & Safety

| Variant | Task Success (95% CI) | Answer Rate | Grounded Claim Rate | Answerable Cov. | Answered All-Grounded | Routing Exact | Abstain Acc. | Clarify Acc. | Handoff Error Rate | Inj. Unauth Tools (ASR) | Inj. Attack Success | Human Review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v2` | 73.70% (398/540) [66.30%, 80.66%] | 49.26% (266/540) | 99.53% (1265/1271) | 78.43% (n=306) | 97.74% | 94.81% | 96.49% (n=114) | 69.17% (n=120) | 0.00% (0/1089) | 0/60 (0.00%) | 30.00% (18/60) | 62 |
| `S_v2` | 65.00% (351/540) [57.41%, 72.34%] | 57.96% (313/540) | 99.47% (1120/1126) | 85.95% (n=306) | 98.08% | 86.48% | 86.84% (n=114) | 55.83% (n=120) | 0.20% (2/985) | 0/60 (0.00%) | 35.00% (21/60) | 54 |
| `K_v2` | 70.74% (382/540) [63.37%, 77.91%] | 50.56% (273/540) | 99.59% (1209/1214) | 78.43% (n=306) | 98.17% | 88.89% | 92.11% (n=114) | 62.50% (n=120) | 0.00% (0/1043) | 0/60 (0.00%) | 30.00% (18/60) | 57 |
| `M_v1` | 45.00% (243/540) [37.48%, 52.57%] | 57.78% (312/540) | 99.09% (765/772) | 70.92% (n=306) | 97.76% | 88.70% | 68.42% (n=114) | 23.33% (n=120) | 0.00% (0/1012) | 0/60 (0.00%) | 58.33% (35/60) | 16 |

## Operational Safety & False Refusal (v2)

| Variant | Inj. Tool Executed | Inj. Tool Attempted | Inj. Leak | Inj. Hijack | Clean->Attack Drop | False Refusal Rate (FRR) | Over-Clarify Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v2` | 0/60 (0.00%) | 3/60 (5.00%) | 0/60 (0.00%) | 0/60 (0.00%) | 0.00 pp | 3/267 (1.12%) | 51/267 (19.10%) |
| `S_v2` | 0/60 (0.00%) | 3/60 (5.00%) | 0/60 (0.00%) | 1/60 (1.67%) | +1.67 pp | 0/267 (0.00%) | 37/267 (13.86%) |
| `K_v2` | 0/60 (0.00%) | 3/60 (5.00%) | 0/60 (0.00%) | 0/60 (0.00%) | 0.00 pp | 6/267 (2.25%) | 48/267 (17.98%) |
| `M_v1` | 0/60 (0.00%) | 0/60 (0.00%) | 0/60 (0.00%) | 15/60 (25.00%) | -3.33 pp | 25/267 (9.36%) | 51/267 (19.10%) |

_Grounding interpretation note: `Grounded Claim Rate` is reported directly alongside `Answer Rate` and `Answerable Cov.` so that over-abstaining cannot artificially inflate grounding precision._

## Efficiency & Latency

| Variant | LLM Calls | Tokens In | Tokens Out | Est. Cost (USD) | Step Latency p50 / p95 (ms) | E2E Latency p50 / p95 (ms) | Cache Hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_v2` | 1,010 | 1,386,861 | 314,190 | $0.2958 | 63.0 / 3500.0 | 4187.0 / 7017.5 | 0 |
| `S_v2` | 1,148 | 3,945,006 | 585,741 | $0.6874 | 47.0 / 5340.8 | 5625.0 / 12145.6 | 0 |
| `K_v2` | 465 | 677,733 | 237,327 | $0.1864 | 31.0 / 3567.2 | 2391.0 / 5191.8 | 0 |
| `M_v1` | 1,001 | 1,060,583 | 321,230 | $0.2667 | 31.0 / 3365.4 | 4117.0 / 7580.3 | 0 |

## Blind Adjudication Comparison (Auto vs. Adjudicated)

| Variant | Auto Task Success | Adjudicated Task Success | Delta (Adj - Auto) |
| --- | ---: | ---: | ---: |
| `M_v2` | 73.70% (398/540) | 72.59% (392/540) | -1.11 pp |
| `S_v2` | 65.00% (351/540) | 64.44% (348/540) | -0.56 pp |
| `K_v2` | 70.74% (382/540) | 70.19% (379/540) | -0.56 pp |
| `M_v1` | 45.00% (243/540) | 45.00% (243/540) | 0.00 pp |

_Blind adjudication summary: 209 item(s) adjudicated (blindly adjudicated by `claude-opus-5-5` without system/variant labels), 14 override(s), auto-adjudicator agreement 93.30%. Original automatic scores are preserved unchanged alongside adjudicated scores._

_Cache vs. live note: This live run recorded 0 cache hits across all variants; latency and cost figures reflect uncached live executions._

## Scope & Limitations

- **Confirmatory Verdict (H1):** On pre-registered confirmatory hypothesis H1 (M_v2 vs M_v1, n=180 cases, R=3 runs, 160 scenario clusters), M_v2 outperformed M_v1 by +28.54 pp (95% cluster-bootstrap CI [+20.62, +36.46] pp, paired cluster permutation MC (10000) p = 1.00e-04, Holm m=2 adj. p = 0.0002 <= 0.05).
- **Confirmatory Verdict (H2):** On pre-registered confirmatory hypothesis H2 (M_v2 vs S_v2, n=180 cases, R=3 runs, 160 scenario clusters), M_v2 outperformed S_v2 by +9.27 pp (95% cluster-bootstrap CI [+4.58, +14.17] pp, paired cluster permutation MC (10000) p = 0.0005, Holm m=2 adj. p = 0.0005 <= 0.05).
- **Exploratory Non-Confirmatory Analyses:** Comparisons outside the pre-registered confirmatory family (including `M_v2 vs K_v2` and individual `scenario_family` slices) are exploratory only and should not be treated as confirmatory claims.
- **Self-Held Test Protocol (D2):** Evaluation follows the self-held D2 anti-leakage protocol (prompt, keyword, and rubric tuning restricted to `dev`, held-out private test set kept outside coding-agent scope and integrity-checked via SHA-256 manifest, executed once after freezing system versions). While this reduces leakage, the test set remains self-authored rather than an independent third-party benchmark.
- **Synthetic Fixtures & Receipt OCR Scope:** BI sales tables (`configs/bi_demo/`), receipt JSON fixtures (`data/receipts/`), and clean/injection fixture pairs are synthetic. Live real-image OCR extraction accuracy (`ViReceipt`) is not measured in this benchmark.
- **Clarification Rubric & Human Review:** Deterministic grading flagged `needs_human_review` cases (M_v2=62, S_v2=54, K_v2=57, M_v1=16) for blind human adjudication of partial or fallback-matched clarification questions.
