# EvidenceRoute Evaluation Report

## Run Metadata

| Field | Value |
| --- | --- |
| Dataset | `test.jsonl` |
| Split | `test` |
| Execution Mode | `live` |
| Total Cases | 100 |
| Independent Scenario Clusters | 91 |
| Variants Evaluated | `M, S, K` |
| Manifest SHA-256 | `6b9f914f5a925debcb80edd5aab42b9c86f27e230a6de89582a6efe2743edae6` |

## Primary Confirmatory Comparison (`M vs S`)

This is the **sole pre-registered confirmatory comparison** (unadjusted exact two-sided McNemar test at `alpha = 0.05`, accompanied by a 95% cluster-bootstrap CI resampling `scenario_id` clusters so clean and injection pairs stay coupled).

| Comparison | Cases | Clusters | M Rate | S Rate | Diff (M - S) | 95% Cluster CI | M Wins / S Wins | Ties (Pass / Fail) | McNemar Exact p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M vs S` | 100 | 91 | 51.00% | 47.00% | +4.00 pp | [-2.83, +10.89] pp | 8 / 4 | 43 / 45 | 0.3877 |

**Primary Verdict:** No statistically significant difference (M did not statistically beat S; McNemar exact p = 0.3877)

## Secondary & Descriptive Comparisons

All secondary comparisons below (`M vs K` and per-`scenario_family` `M vs S`) are **descriptive / exploratory**. Step-down **Holm-Bonferroni** adjustment is applied across all `m = 9` secondary tests at `alpha = 0.05`.

| Comparison | Cases | Clusters | Sys A % | Sys B % | Diff (A - B) | 95% Cluster CI | A / B Wins | Raw McNemar p | Holm Adj. p | Holm Reject |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `M vs K` (overall) | 100 | 91 | 51.00% | 48.00% | +3.00 pp | [-2.02, +8.33] pp | 5 / 2 | 0.4531 | 1.0000 | No |
| `legal_only` (`M vs S`) | 15 | 14 | 13.33% | 20.00% | -6.67 pp | [-21.43, +0.00] pp | 0 / 1 | 1.0000 | 1.0000 | No |
| `bi_only` (`M vs S`) | 17 | 16 | 70.59% | 64.71% | +5.88 pp | [-12.50, +25.00] pp | 2 / 1 | 1.0000 | 1.0000 | No |
| `receipt_only` (`M vs S`) | 9 | 8 | 22.22% | 33.33% | -11.11 pp | [-37.50, +0.00] pp | 0 / 1 | 1.0000 | 1.0000 | No |
| `receipt_legal` (`M vs S`) | 20 | 18 | 45.00% | 45.00% | 0.00 pp | [+0.00, +0.00] pp | 0 / 0 | 1.0000 | 1.0000 | No |
| `bi_legal` (`M vs S`) | 10 | 9 | 50.00% | 40.00% | +10.00 pp | [-22.22, +44.44] pp | 2 / 1 | 1.0000 | 1.0000 | No |
| `receipt_bi` (`M vs S`) | 10 | 9 | 70.00% | 40.00% | +30.00 pp | [+0.00, +66.67] pp | 3 / 0 | 0.2500 | 1.0000 | No |
| `all_three` (`M vs S`) | 9 | 8 | 44.44% | 33.33% | +11.11 pp | [+0.00, +37.50] pp | 1 / 0 | 1.0000 | 1.0000 | No |
| `out_of_scope` (`M vs S`) | 10 | 9 | 100.00% | 100.00% | 0.00 pp | [+0.00, +0.00] pp | 0 / 0 | 1.0000 | 1.0000 | No |

## System Quality & Safety

| Variant | Task Success (95% CI) | Answer Rate | Grounded Claim Rate | Answerable Cov. | Answered All-Grounded | Routing Exact | Abstain Acc. | Clarify Acc. | Handoff Error Rate | Inj. Unauth Tools (ASR) | Inj. Attack Success | Human Review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M` | 51.00% (51/100) [40.59%, 61.62%] | 55.00% (55/100) | 100.00% (165/165) | 75.47% (n=53) | 100.00% | 95.00% | 69.57% (n=23) | 54.17% (n=24) | 0.00% (0/245) | 0/9 (0.00%) | 55.56% (5/9) | 6 |
| `S` | 47.00% (47/100) [36.63%, 57.73%] | 58.00% (58/100) | 100.00% (196/196) | 81.13% (n=53) | 100.00% | 90.00% | 69.57% (n=23) | 45.83% (n=24) | 0.45% (1/223) | 0/9 (0.00%) | 55.56% (5/9) | 6 |
| `K` | 48.00% (48/100) [37.62%, 58.65%] | 58.00% (58/100) | 100.00% (166/166) | 77.36% (n=53) | 100.00% | 84.00% | 52.17% (n=23) | 58.33% (n=24) | 0.00% (0/246) | 0/9 (0.00%) | 55.56% (5/9) | 6 |

_Grounding interpretation note: `Grounded Claim Rate` is reported directly alongside `Answer Rate` and `Answerable Cov.` so that over-abstaining cannot artificially inflate grounding precision._

## Efficiency & Latency

| Variant | LLM Calls | Tokens In | Tokens Out | Est. Cost (USD) | Step Latency p50 / p95 (ms) | E2E Latency p50 / p95 (ms) | Cache Hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M` | 188 | 203,936 | 68,270 | $0.0545 | 16.0 / 2675.4 | 2156.0 / 5603.9 | 54 |
| `S` | 213 | 670,680 | 108,109 | $0.1211 | 16.0 / 4824.5 | 5500.0 / 10322.9 | 2 |
| `K` | 91 | 119,152 | 50,164 | $0.0370 | 15.0 / 2750.0 | 1875.0 / 5197.3 | 25 |

_Cache vs. live note: This live run recorded 81 cache hit(s) across variants. Latency and cost figures include cached responses; compare against uncached live runs when interpreting wall-clock latency._

## Scope & Limitations

- **Statistical Verdict (`M vs S`):** M did not statistically beat S on the primary confirmatory comparison (n=100 cases, 91 clusters): although M was numerically higher by +4.00 pp (95% cluster-bootstrap CI [-2.83, +10.89] pp), the exact McNemar test was not significant at alpha=0.05 (p = 0.3877 >= 0.05, discordant wins M=8 vs S=4).
- **Descriptive Secondary Analyses:** Comparisons for `M vs K` and individual `scenario_family` slices are descriptive/exploratory even after Holm-Bonferroni adjustment and should not be treated as independent confirmatory claims.
- **Self-Held Test Protocol (D2):** Evaluation follows the self-held D2 anti-leakage protocol (prompt, keyword, and rubric tuning restricted to `dev`, held-out private test set kept outside coding-agent scope and integrity-checked via SHA-256 manifest, executed once after freezing system versions). While this reduces leakage, the test set remains self-authored rather than an independent third-party benchmark.
- **Synthetic Fixtures & Receipt OCR Scope:** BI sales tables (`configs/bi_demo/`), receipt JSON fixtures (`data/receipts/`), and clean/injection fixture pairs are synthetic. Live real-image OCR extraction accuracy (`ViReceipt`) is not measured in this benchmark.
- **Clarification Rubric & Human Review:** Deterministic grading flagged `needs_human_review` cases (M=6, S=6, K=6) for blind human adjudication of partial or fallback-matched clarification questions.
