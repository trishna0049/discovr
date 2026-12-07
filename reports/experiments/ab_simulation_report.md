# DISCOVR Phase 7: offline A/B test simulation

> **Offline simulation on historical validation data with SIMULATED users. It is not an online A/B test: no real users were exposed, no behaviour was observed, and the results do not establish real-world causal effects.**

Generated 2026-12-07T17:18:14+00:00 · split: **validation** (the official test split is never read) · candidates: the cached Phase 4 hybrid top 100 of every query, re-ordered by each arm.

## 1. Objective

Show how the existing ranking systems would be compared in an A/B test, using deterministic, reproducible assignment of simulated users to arms, and contrast that with the paired offline comparison that scores every system on every query. No ranking algorithm is new: the arms are the Phase 4 / Phase 5 systems.

## 2. What is real and what is simulated

Three different things are reported and must not be conflated:

1. **Real ESCI relevance evaluation**: human relevance judgements (E 1.0, S 0.1, C 0.01, I 0.0; unjudged = 0). They are query-level, not user-level.
2. **SIMULATED preference evaluation**: the ESCI gain doubled when a product's brand is a latent brand of the session's synthetic user. It measures recovery of a signal DISCOVR generated itself, and says nothing about real users.
3. **Offline assignment simulation**: how arms would be split and compared in an A/B test, replayed on historical validation queries. No user saw any ranking.

## 3. Configuration

| Setting | Value |
|---|---|
| Assignment unit | user |
| Assignment seed | 42 |
| Assignment rule | sha256(experiment \| seed \| unit id) -> [0, 1) -> shares |
| Bootstrap resamples | 1,000 |
| Bootstrap seed | 42 |
| Between-arm interval | bootstrap resampling simulated users within each arm (cluster bootstrap) |
| Paired reference interval | paired bootstrap over queries (Phase 5 method) |

| Variant | System |
|---|---|
| hybrid_rrf | Phase 4 hybrid RRF order (baseline) |
| xgb_base | Model A: non-personalised XGBRanker |
| xgb_personalized | Model B policy: personalised XGBRanker for users with >= 3 interactions, model A otherwise |

| Experiment | Control | Allocation (traffic share) |
|---|---|---|
| three-arm-ranking | hybrid_rrf | hybrid_rrf 33.3%, xgb_base 33.3%, xgb_personalized 33.3% |
| rrf-vs-xgb-base | hybrid_rrf | hybrid_rrf 50.0%, xgb_base 50.0% |

| Model | Feature set | Target | Categories | Model SHA-256 (prefix) |
|---|---|---|---|---|
| base | base | esci_gain | on | 2e56b45d0a8c5aca |
| personalized | personalized | simulated_preference_gain | on | d11306dffddf1413 |

## 4. Data

| Locale | Validation queries | Evaluated (labelled) | Candidates | Simulated users |
|---|---|---|---|---|
| us | 7,489 | 7,489 | 748,900 | 300 |
| es | 1,133 | 1,133 | 113,300 | 100 |
| jp | 1,345 | 1,345 | 134,500 | 100 |

Each validation query is one session of the simulated user Phase 5 paired it with (deterministic). Sessions are not generated, and no interaction is written.

## 5.1 Experiment `three-arm-ranking` (control: `hybrid_rrf`)

### Assignment

| Scope | Units per arm | Sessions per arm | Sample-ratio check |
|---|---|---|---|
| us | hybrid_rrf 94, xgb_base 102, xgb_personalized 104 | hybrid_rrf 2,522, xgb_base 2,450, xgb_personalized 2,517 | chi2 0.56, p = 0.756 |
| es | hybrid_rrf 25, xgb_base 34, xgb_personalized 41 | hybrid_rrf 251, xgb_base 396, xgb_personalized 486 | chi2 3.86, p = 0.145 |
| jp | hybrid_rrf 32, xgb_base 40, xgb_personalized 28 | hybrid_rrf 412, xgb_base 533, xgb_personalized 400 | chi2 2.24, p = 0.326 |
| all locales (pooled) | hybrid_rrf 151, xgb_base 176, xgb_personalized 173 | hybrid_rrf 3,185, xgb_base 3,379, xgb_personalized 3,403 | chi2 2.24, p = 0.327 |

The sample-ratio check compares observed unit counts with the configured shares (chi-square). A small p-value would indicate a broken assignment; with a few hundred users per locale, unequal *session* counts per arm are expected because users have different numbers of sessions.

### Real ESCI relevance labels

Each arm measured on **its own** sessions only (as in an A/B test):

| Scope | Arm | Sessions | NDCG@10 | Recall@10 | MRR@10 | Hit rate@10 | Recall@100 |
|---|---|---|---|---|---|---|---|
| us | hybrid_rrf | 2,522 | 0.3810 | 0.3048 | 0.5438 | 0.7787 | 0.6330 |
| us | xgb_base | 2,450 | 0.3932 | 0.3117 | 0.5562 | 0.7878 | 0.6263 |
| us | xgb_personalized | 2,517 | 0.3996 | 0.3169 | 0.5658 | 0.7902 | 0.6342 |
| es | hybrid_rrf | 251 | 0.4180 | 0.3120 | 0.5856 | 0.8406 | 0.6357 |
| es | xgb_base | 396 | 0.4327 | 0.3185 | 0.6122 | 0.8636 | 0.6608 |
| es | xgb_personalized | 486 | 0.4469 | 0.3293 | 0.6158 | 0.8436 | 0.6477 |
| jp | hybrid_rrf | 412 | 0.4815 | 0.3576 | 0.6451 | 0.8471 | 0.6731 |
| jp | xgb_base | 533 | 0.4476 | 0.3195 | 0.5993 | 0.8105 | 0.6371 |
| jp | xgb_personalized | 400 | 0.5013 | 0.3716 | 0.6674 | 0.8625 | 0.6762 |
| all locales (pooled) | hybrid_rrf | 3,185 | 0.3969 | 0.3122 | 0.5602 | 0.7925 | 0.6384 |
| all locales (pooled) | xgb_base | 3,379 | 0.4064 | 0.3137 | 0.5695 | 0.8002 | 0.6320 |
| all locales (pooled) | xgb_personalized | 3,403 | 0.4183 | 0.3251 | 0.5849 | 0.8063 | 0.6411 |

Differences (treatment - control). *Between arms*: the simulated A/B estimate with a unit-level bootstrap interval. *Paired reference*: both systems scored on every session (possible only offline). *Width ratio*: between-arm interval width / paired interval width.

| Scope | Comparison | Metric | Between arms [95% CI] | Verdict | Paired reference [95% CI] | Verdict | Width ratio |
|---|---|---|---|---|---|---|---|
| us | xgb_base - hybrid_rrf | NDCG@10 | +0.0122 [-0.0048, +0.0292] | no detectable difference | +0.0172 [+0.0152, +0.0192] | higher | 8.5x |
| us | xgb_base - hybrid_rrf | Recall@10 | +0.0069 [-0.0118, +0.0241] | no detectable difference | +0.0154 [+0.0135, +0.0174] | higher | 9.2x |
| us | xgb_base - hybrid_rrf | MRR@10 | +0.0124 [-0.0106, +0.0354] | no detectable difference | +0.0137 [+0.0088, +0.0190] | higher | 4.5x |
| us | xgb_base - hybrid_rrf | Hit rate@10 | +0.0090 [-0.0150, +0.0318] | no detectable difference | +0.0134 [+0.0080, +0.0187] | higher | 4.4x |
| us | xgb_base - hybrid_rrf | Recall@100 | -0.0068 [-0.0271, +0.0129] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| us | xgb_personalized - hybrid_rrf | NDCG@10 | +0.0186 [-0.0011, +0.0401] | no detectable difference | +0.0171 [+0.0152, +0.0192] | higher | 10.3x |
| us | xgb_personalized - hybrid_rrf | Recall@10 | +0.0121 [-0.0076, +0.0337] | no detectable difference | +0.0151 [+0.0132, +0.0172] | higher | 10.3x |
| us | xgb_personalized - hybrid_rrf | MRR@10 | +0.0221 [-0.0022, +0.0481] | no detectable difference | +0.0141 [+0.0095, +0.0193] | higher | 5.1x |
| us | xgb_personalized - hybrid_rrf | Hit rate@10 | +0.0115 [-0.0128, +0.0359] | no detectable difference | +0.0122 [+0.0067, +0.0174] | higher | 4.6x |
| us | xgb_personalized - hybrid_rrf | Recall@100 | +0.0012 [-0.0188, +0.0211] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| es | xgb_base - hybrid_rrf | NDCG@10 | +0.0147 [-0.0325, +0.0637] | no detectable difference | +0.0274 [+0.0221, +0.0329] | higher | 8.9x |
| es | xgb_base - hybrid_rrf | Recall@10 | +0.0065 [-0.0362, +0.0516] | no detectable difference | +0.0202 [+0.0155, +0.0255] | higher | 8.8x |
| es | xgb_base - hybrid_rrf | MRR@10 | +0.0267 [-0.0338, +0.0887] | no detectable difference | +0.0329 [+0.0202, +0.0453] | higher | 4.9x |
| es | xgb_base - hybrid_rrf | Hit rate@10 | +0.0230 [-0.0242, +0.0685] | no detectable difference | +0.0229 [+0.0097, +0.0362] | higher | 3.5x |
| es | xgb_base - hybrid_rrf | Recall@100 | +0.0252 [-0.0272, +0.0785] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| es | xgb_personalized - hybrid_rrf | NDCG@10 | +0.0289 [-0.0184, +0.0795] | no detectable difference | +0.0257 [+0.0206, +0.0311] | higher | 9.3x |
| es | xgb_personalized - hybrid_rrf | Recall@10 | +0.0172 [-0.0284, +0.0617] | no detectable difference | +0.0189 [+0.0142, +0.0244] | higher | 8.8x |
| es | xgb_personalized - hybrid_rrf | MRR@10 | +0.0302 [-0.0308, +0.0911] | no detectable difference | +0.0299 [+0.0174, +0.0418] | higher | 5.0x |
| es | xgb_personalized - hybrid_rrf | Hit rate@10 | +0.0030 [-0.0510, +0.0530] | no detectable difference | +0.0194 [+0.0062, +0.0335] | higher | 3.8x |
| es | xgb_personalized - hybrid_rrf | Recall@100 | +0.0121 [-0.0410, +0.0604] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| jp | xgb_base - hybrid_rrf | NDCG@10 | -0.0339 [-0.0760, +0.0089] | no detectable difference | +0.0127 [+0.0090, +0.0166] | higher | 11.2x |
| jp | xgb_base - hybrid_rrf | Recall@10 | -0.0381 [-0.0881, +0.0057] | no detectable difference | +0.0100 [+0.0063, +0.0139] | higher | 12.3x |
| jp | xgb_base - hybrid_rrf | MRR@10 | -0.0458 [-0.0907, -0.0031] | lower | +0.0042 [-0.0059, +0.0144] | no detectable difference | 4.3x |
| jp | xgb_base - hybrid_rrf | Hit rate@10 | -0.0366 [-0.0823, +0.0090] | no detectable difference | +0.0074 [-0.0015, +0.0164] | no detectable difference | 5.1x |
| jp | xgb_base - hybrid_rrf | Recall@100 | -0.0360 [-0.0783, +0.0032] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| jp | xgb_personalized - hybrid_rrf | NDCG@10 | +0.0197 [-0.0278, +0.0686] | no detectable difference | +0.0132 [+0.0094, +0.0174] | higher | 12.1x |
| jp | xgb_personalized - hybrid_rrf | Recall@10 | +0.0140 [-0.0354, +0.0603] | no detectable difference | +0.0107 [+0.0071, +0.0145] | higher | 12.9x |
| jp | xgb_personalized - hybrid_rrf | MRR@10 | +0.0223 [-0.0289, +0.0709] | no detectable difference | +0.0068 [-0.0033, +0.0172] | no detectable difference | 4.9x |
| jp | xgb_personalized - hybrid_rrf | Hit rate@10 | +0.0154 [-0.0285, +0.0632] | no detectable difference | +0.0074 [-0.0022, +0.0178] | no detectable difference | 4.6x |
| jp | xgb_personalized - hybrid_rrf | Recall@100 | +0.0031 [-0.0420, +0.0511] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| all locales (pooled) | xgb_base - hybrid_rrf | NDCG@10 | +0.0095 [-0.0067, +0.0267] | no detectable difference | +0.0177 [+0.0160, +0.0194] | higher | 9.8x |
| all locales (pooled) | xgb_base - hybrid_rrf | Recall@10 | +0.0015 [-0.0124, +0.0169] | no detectable difference | +0.0152 [+0.0134, +0.0168] | higher | 8.6x |
| all locales (pooled) | xgb_base - hybrid_rrf | MRR@10 | +0.0094 [-0.0112, +0.0299] | no detectable difference | +0.0146 [+0.0104, +0.0187] | higher | 5.0x |
| all locales (pooled) | xgb_base - hybrid_rrf | Hit rate@10 | +0.0078 [-0.0126, +0.0280] | no detectable difference | +0.0136 [+0.0094, +0.0182] | higher | 4.6x |
| all locales (pooled) | xgb_base - hybrid_rrf | Recall@100 | -0.0064 [-0.0237, +0.0108] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| all locales (pooled) | xgb_personalized - hybrid_rrf | NDCG@10 | +0.0214 [+0.0033, +0.0410] | higher | +0.0176 [+0.0160, +0.0192] | higher | 11.8x |
| all locales (pooled) | xgb_personalized - hybrid_rrf | Recall@10 | +0.0129 [-0.0042, +0.0305] | no detectable difference | +0.0150 [+0.0134, +0.0167] | higher | 10.5x |
| all locales (pooled) | xgb_personalized - hybrid_rrf | MRR@10 | +0.0247 [+0.0032, +0.0482] | higher | +0.0149 [+0.0109, +0.0188] | higher | 5.7x |
| all locales (pooled) | xgb_personalized - hybrid_rrf | Hit rate@10 | +0.0139 [-0.0071, +0.0342] | no detectable difference | +0.0123 [+0.0080, +0.0168] | higher | 4.7x |
| all locales (pooled) | xgb_personalized - hybrid_rrf | Recall@100 | +0.0027 [-0.0139, +0.0211] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |

### SIMULATED preference target (synthetic users)

Each arm measured on **its own** sessions only (as in an A/B test):

| Scope | Arm | Sessions | NDCG@10 | Recall@10 | MRR@10 | Hit rate@10 | Recall@100 |
|---|---|---|---|---|---|---|---|
| us | hybrid_rrf | 2,522 | 0.3793 | 0.3048 | 0.5438 | 0.7787 | 0.6330 |
| us | xgb_base | 2,450 | 0.3925 | 0.3117 | 0.5562 | 0.7878 | 0.6263 |
| us | xgb_personalized | 2,517 | 0.3971 | 0.3169 | 0.5658 | 0.7902 | 0.6342 |
| es | hybrid_rrf | 251 | 0.4167 | 0.3120 | 0.5856 | 0.8406 | 0.6357 |
| es | xgb_base | 396 | 0.4321 | 0.3185 | 0.6122 | 0.8636 | 0.6608 |
| es | xgb_personalized | 486 | 0.4448 | 0.3293 | 0.6158 | 0.8436 | 0.6477 |
| jp | hybrid_rrf | 412 | 0.4798 | 0.3576 | 0.6451 | 0.8471 | 0.6731 |
| jp | xgb_base | 533 | 0.4456 | 0.3195 | 0.5993 | 0.8105 | 0.6371 |
| jp | xgb_personalized | 400 | 0.4972 | 0.3716 | 0.6674 | 0.8625 | 0.6762 |
| all locales (pooled) | hybrid_rrf | 3,185 | 0.3953 | 0.3122 | 0.5602 | 0.7925 | 0.6384 |
| all locales (pooled) | xgb_base | 3,379 | 0.4055 | 0.3137 | 0.5695 | 0.8002 | 0.6320 |
| all locales (pooled) | xgb_personalized | 3,403 | 0.4157 | 0.3251 | 0.5849 | 0.8063 | 0.6411 |

Differences (treatment - control). *Between arms*: the simulated A/B estimate with a unit-level bootstrap interval. *Paired reference*: both systems scored on every session (possible only offline). *Width ratio*: between-arm interval width / paired interval width.

| Scope | Comparison | Metric | Between arms [95% CI] | Verdict | Paired reference [95% CI] | Verdict | Width ratio |
|---|---|---|---|---|---|---|---|
| us | xgb_base - hybrid_rrf | NDCG@10 | +0.0132 [-0.0041, +0.0300] | no detectable difference | +0.0172 [+0.0153, +0.0192] | higher | 8.7x |
| us | xgb_base - hybrid_rrf | Recall@10 | +0.0069 [-0.0118, +0.0241] | no detectable difference | +0.0154 [+0.0135, +0.0174] | higher | 9.2x |
| us | xgb_base - hybrid_rrf | MRR@10 | +0.0124 [-0.0106, +0.0354] | no detectable difference | +0.0137 [+0.0088, +0.0190] | higher | 4.5x |
| us | xgb_base - hybrid_rrf | Hit rate@10 | +0.0090 [-0.0150, +0.0318] | no detectable difference | +0.0134 [+0.0080, +0.0187] | higher | 4.4x |
| us | xgb_base - hybrid_rrf | Recall@100 | -0.0068 [-0.0271, +0.0129] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| us | xgb_personalized - hybrid_rrf | NDCG@10 | +0.0178 [-0.0018, +0.0391] | no detectable difference | +0.0172 [+0.0153, +0.0192] | higher | 10.5x |
| us | xgb_personalized - hybrid_rrf | Recall@10 | +0.0121 [-0.0076, +0.0337] | no detectable difference | +0.0151 [+0.0132, +0.0172] | higher | 10.3x |
| us | xgb_personalized - hybrid_rrf | MRR@10 | +0.0221 [-0.0022, +0.0481] | no detectable difference | +0.0141 [+0.0095, +0.0193] | higher | 5.1x |
| us | xgb_personalized - hybrid_rrf | Hit rate@10 | +0.0115 [-0.0128, +0.0359] | no detectable difference | +0.0122 [+0.0067, +0.0174] | higher | 4.6x |
| us | xgb_personalized - hybrid_rrf | Recall@100 | +0.0012 [-0.0188, +0.0211] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| es | xgb_base - hybrid_rrf | NDCG@10 | +0.0155 [-0.0320, +0.0648] | no detectable difference | +0.0274 [+0.0220, +0.0328] | higher | 9.0x |
| es | xgb_base - hybrid_rrf | Recall@10 | +0.0065 [-0.0362, +0.0516] | no detectable difference | +0.0202 [+0.0155, +0.0255] | higher | 8.8x |
| es | xgb_base - hybrid_rrf | MRR@10 | +0.0267 [-0.0338, +0.0887] | no detectable difference | +0.0329 [+0.0202, +0.0453] | higher | 4.9x |
| es | xgb_base - hybrid_rrf | Hit rate@10 | +0.0230 [-0.0242, +0.0685] | no detectable difference | +0.0229 [+0.0097, +0.0362] | higher | 3.5x |
| es | xgb_base - hybrid_rrf | Recall@100 | +0.0252 [-0.0272, +0.0785] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| es | xgb_personalized - hybrid_rrf | NDCG@10 | +0.0282 [-0.0178, +0.0787] | no detectable difference | +0.0256 [+0.0206, +0.0309] | higher | 9.4x |
| es | xgb_personalized - hybrid_rrf | Recall@10 | +0.0172 [-0.0284, +0.0617] | no detectable difference | +0.0189 [+0.0142, +0.0244] | higher | 8.8x |
| es | xgb_personalized - hybrid_rrf | MRR@10 | +0.0302 [-0.0308, +0.0911] | no detectable difference | +0.0299 [+0.0174, +0.0418] | higher | 5.0x |
| es | xgb_personalized - hybrid_rrf | Hit rate@10 | +0.0030 [-0.0510, +0.0530] | no detectable difference | +0.0194 [+0.0062, +0.0335] | higher | 3.8x |
| es | xgb_personalized - hybrid_rrf | Recall@100 | +0.0121 [-0.0410, +0.0604] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| jp | xgb_base - hybrid_rrf | NDCG@10 | -0.0342 [-0.0764, +0.0088] | no detectable difference | +0.0129 [+0.0091, +0.0168] | higher | 11.1x |
| jp | xgb_base - hybrid_rrf | Recall@10 | -0.0381 [-0.0881, +0.0057] | no detectable difference | +0.0100 [+0.0063, +0.0139] | higher | 12.3x |
| jp | xgb_base - hybrid_rrf | MRR@10 | -0.0458 [-0.0907, -0.0031] | lower | +0.0042 [-0.0059, +0.0144] | no detectable difference | 4.3x |
| jp | xgb_base - hybrid_rrf | Hit rate@10 | -0.0366 [-0.0823, +0.0090] | no detectable difference | +0.0074 [-0.0015, +0.0164] | no detectable difference | 5.1x |
| jp | xgb_base - hybrid_rrf | Recall@100 | -0.0360 [-0.0783, +0.0032] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| jp | xgb_personalized - hybrid_rrf | NDCG@10 | +0.0174 [-0.0297, +0.0668] | no detectable difference | +0.0135 [+0.0097, +0.0177] | higher | 12.1x |
| jp | xgb_personalized - hybrid_rrf | Recall@10 | +0.0140 [-0.0354, +0.0603] | no detectable difference | +0.0107 [+0.0071, +0.0145] | higher | 12.9x |
| jp | xgb_personalized - hybrid_rrf | MRR@10 | +0.0223 [-0.0289, +0.0709] | no detectable difference | +0.0068 [-0.0033, +0.0172] | no detectable difference | 4.9x |
| jp | xgb_personalized - hybrid_rrf | Hit rate@10 | +0.0154 [-0.0285, +0.0632] | no detectable difference | +0.0074 [-0.0022, +0.0178] | no detectable difference | 4.6x |
| jp | xgb_personalized - hybrid_rrf | Recall@100 | +0.0031 [-0.0420, +0.0511] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| all locales (pooled) | xgb_base - hybrid_rrf | NDCG@10 | +0.0102 [-0.0059, +0.0279] | no detectable difference | +0.0178 [+0.0161, +0.0195] | higher | 9.9x |
| all locales (pooled) | xgb_base - hybrid_rrf | Recall@10 | +0.0015 [-0.0124, +0.0169] | no detectable difference | +0.0152 [+0.0134, +0.0168] | higher | 8.6x |
| all locales (pooled) | xgb_base - hybrid_rrf | MRR@10 | +0.0094 [-0.0112, +0.0299] | no detectable difference | +0.0146 [+0.0104, +0.0187] | higher | 5.0x |
| all locales (pooled) | xgb_base - hybrid_rrf | Hit rate@10 | +0.0078 [-0.0126, +0.0280] | no detectable difference | +0.0136 [+0.0094, +0.0182] | higher | 4.6x |
| all locales (pooled) | xgb_base - hybrid_rrf | Recall@100 | -0.0064 [-0.0237, +0.0108] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| all locales (pooled) | xgb_personalized - hybrid_rrf | NDCG@10 | +0.0204 [+0.0023, +0.0400] | higher | +0.0177 [+0.0161, +0.0193] | higher | 11.8x |
| all locales (pooled) | xgb_personalized - hybrid_rrf | Recall@10 | +0.0129 [-0.0042, +0.0305] | no detectable difference | +0.0150 [+0.0134, +0.0167] | higher | 10.5x |
| all locales (pooled) | xgb_personalized - hybrid_rrf | MRR@10 | +0.0247 [+0.0032, +0.0482] | higher | +0.0149 [+0.0109, +0.0188] | higher | 5.7x |
| all locales (pooled) | xgb_personalized - hybrid_rrf | Hit rate@10 | +0.0139 [-0.0071, +0.0342] | no detectable difference | +0.0123 [+0.0080, +0.0168] | higher | 4.7x |
| all locales (pooled) | xgb_personalized - hybrid_rrf | Recall@100 | +0.0027 [-0.0139, +0.0211] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |

MRR@10, Recall@10 and Hit rate@10 are identical in the real-ESCI and simulated-preference tables by construction: both use Exact (E) as the binary relevance criterion. Only NDCG@10 reflects the different graded relevance targets (real ESCI gains vs. the simulated preference gains).

## 5.2 Experiment `rrf-vs-xgb-base` (control: `hybrid_rrf`)

### Assignment

| Scope | Units per arm | Sessions per arm | Sample-ratio check |
|---|---|---|---|
| us | hybrid_rrf 150, xgb_base 150 | hybrid_rrf 3,822, xgb_base 3,667 | chi2 0.00, p = 1.000 |
| es | hybrid_rrf 49, xgb_base 51 | hybrid_rrf 580, xgb_base 553 | chi2 0.04, p = 0.842 |
| jp | hybrid_rrf 48, xgb_base 52 | hybrid_rrf 676, xgb_base 669 | chi2 0.16, p = 0.689 |
| all locales (pooled) | hybrid_rrf 247, xgb_base 253 | hybrid_rrf 5,078, xgb_base 4,889 | chi2 0.07, p = 0.788 |

The sample-ratio check compares observed unit counts with the configured shares (chi-square). A small p-value would indicate a broken assignment; with a few hundred users per locale, unequal *session* counts per arm are expected because users have different numbers of sessions.

### Real ESCI relevance labels

Each arm measured on **its own** sessions only (as in an A/B test):

| Scope | Arm | Sessions | NDCG@10 | Recall@10 | MRR@10 | Hit rate@10 | Recall@100 |
|---|---|---|---|---|---|---|---|
| us | hybrid_rrf | 3,822 | 0.3838 | 0.3013 | 0.5533 | 0.7784 | 0.6321 |
| us | xgb_base | 3,667 | 0.3944 | 0.3178 | 0.5554 | 0.7906 | 0.6303 |
| es | hybrid_rrf | 580 | 0.4058 | 0.2870 | 0.5840 | 0.8293 | 0.6307 |
| es | xgb_base | 553 | 0.4585 | 0.3489 | 0.6397 | 0.8590 | 0.6695 |
| jp | hybrid_rrf | 676 | 0.4490 | 0.3269 | 0.6066 | 0.8195 | 0.6384 |
| jp | xgb_base | 669 | 0.4909 | 0.3606 | 0.6511 | 0.8505 | 0.6812 |
| all locales (pooled) | hybrid_rrf | 5,078 | 0.3950 | 0.3031 | 0.5639 | 0.7897 | 0.6328 |
| all locales (pooled) | xgb_base | 4,889 | 0.4148 | 0.3271 | 0.5780 | 0.8065 | 0.6417 |

Differences (treatment - control). *Between arms*: the simulated A/B estimate with a unit-level bootstrap interval. *Paired reference*: both systems scored on every session (possible only offline). *Width ratio*: between-arm interval width / paired interval width.

| Scope | Comparison | Metric | Between arms [95% CI] | Verdict | Paired reference [95% CI] | Verdict | Width ratio |
|---|---|---|---|---|---|---|---|
| us | xgb_base - hybrid_rrf | NDCG@10 | +0.0106 [-0.0061, +0.0279] | no detectable difference | +0.0172 [+0.0152, +0.0192] | higher | 8.5x |
| us | xgb_base - hybrid_rrf | Recall@10 | +0.0165 [+0.0016, +0.0319] | higher | +0.0154 [+0.0135, +0.0174] | higher | 7.8x |
| us | xgb_base - hybrid_rrf | MRR@10 | +0.0021 [-0.0192, +0.0236] | no detectable difference | +0.0137 [+0.0088, +0.0190] | higher | 4.2x |
| us | xgb_base - hybrid_rrf | Hit rate@10 | +0.0122 [-0.0067, +0.0327] | no detectable difference | +0.0134 [+0.0080, +0.0187] | higher | 3.7x |
| us | xgb_base - hybrid_rrf | Recall@100 | -0.0018 [-0.0175, +0.0154] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| es | xgb_base - hybrid_rrf | NDCG@10 | +0.0528 [+0.0147, +0.0909] | higher | +0.0274 [+0.0221, +0.0329] | higher | 7.1x |
| es | xgb_base - hybrid_rrf | Recall@10 | +0.0619 [+0.0283, +0.0967] | higher | +0.0202 [+0.0155, +0.0255] | higher | 6.8x |
| es | xgb_base - hybrid_rrf | MRR@10 | +0.0557 [+0.0116, +0.0979] | higher | +0.0329 [+0.0202, +0.0453] | higher | 3.4x |
| es | xgb_base - hybrid_rrf | Hit rate@10 | +0.0296 [-0.0113, +0.0734] | no detectable difference | +0.0229 [+0.0097, +0.0362] | higher | 3.2x |
| es | xgb_base - hybrid_rrf | Recall@100 | +0.0388 [+0.0043, +0.0746] | higher | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| jp | xgb_base - hybrid_rrf | NDCG@10 | +0.0420 [+0.0041, +0.0803] | higher | +0.0127 [+0.0090, +0.0166] | higher | 10.0x |
| jp | xgb_base - hybrid_rrf | Recall@10 | +0.0337 [-0.0032, +0.0701] | no detectable difference | +0.0100 [+0.0063, +0.0139] | higher | 9.6x |
| jp | xgb_base - hybrid_rrf | MRR@10 | +0.0445 [+0.0070, +0.0906] | higher | +0.0042 [-0.0059, +0.0144] | no detectable difference | 4.1x |
| jp | xgb_base - hybrid_rrf | Hit rate@10 | +0.0310 [-0.0058, +0.0753] | no detectable difference | +0.0074 [-0.0015, +0.0164] | no detectable difference | 4.5x |
| jp | xgb_base - hybrid_rrf | Recall@100 | +0.0428 [+0.0087, +0.0787] | higher | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| all locales (pooled) | xgb_base - hybrid_rrf | NDCG@10 | +0.0199 [+0.0056, +0.0355] | higher | +0.0177 [+0.0160, +0.0194] | higher | 8.8x |
| all locales (pooled) | xgb_base - hybrid_rrf | Recall@10 | +0.0241 [+0.0113, +0.0377] | higher | +0.0152 [+0.0134, +0.0168] | higher | 7.8x |
| all locales (pooled) | xgb_base - hybrid_rrf | MRR@10 | +0.0142 [-0.0038, +0.0316] | no detectable difference | +0.0146 [+0.0104, +0.0187] | higher | 4.3x |
| all locales (pooled) | xgb_base - hybrid_rrf | Hit rate@10 | +0.0168 [-0.0002, +0.0326] | no detectable difference | +0.0136 [+0.0094, +0.0182] | higher | 3.7x |
| all locales (pooled) | xgb_base - hybrid_rrf | Recall@100 | +0.0089 [-0.0046, +0.0243] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |

### SIMULATED preference target (synthetic users)

Each arm measured on **its own** sessions only (as in an A/B test):

| Scope | Arm | Sessions | NDCG@10 | Recall@10 | MRR@10 | Hit rate@10 | Recall@100 |
|---|---|---|---|---|---|---|---|
| us | hybrid_rrf | 3,822 | 0.3814 | 0.3013 | 0.5533 | 0.7784 | 0.6321 |
| us | xgb_base | 3,667 | 0.3933 | 0.3178 | 0.5554 | 0.7906 | 0.6303 |
| es | hybrid_rrf | 580 | 0.4042 | 0.2870 | 0.5840 | 0.8293 | 0.6307 |
| es | xgb_base | 553 | 0.4576 | 0.3489 | 0.6397 | 0.8590 | 0.6695 |
| jp | hybrid_rrf | 676 | 0.4456 | 0.3269 | 0.6066 | 0.8195 | 0.6384 |
| jp | xgb_base | 669 | 0.4890 | 0.3606 | 0.6511 | 0.8505 | 0.6812 |
| all locales (pooled) | hybrid_rrf | 5,078 | 0.3925 | 0.3031 | 0.5639 | 0.7897 | 0.6328 |
| all locales (pooled) | xgb_base | 4,889 | 0.4137 | 0.3271 | 0.5780 | 0.8065 | 0.6417 |

Differences (treatment - control). *Between arms*: the simulated A/B estimate with a unit-level bootstrap interval. *Paired reference*: both systems scored on every session (possible only offline). *Width ratio*: between-arm interval width / paired interval width.

| Scope | Comparison | Metric | Between arms [95% CI] | Verdict | Paired reference [95% CI] | Verdict | Width ratio |
|---|---|---|---|---|---|---|---|
| us | xgb_base - hybrid_rrf | NDCG@10 | +0.0119 [-0.0047, +0.0289] | no detectable difference | +0.0172 [+0.0153, +0.0192] | higher | 8.6x |
| us | xgb_base - hybrid_rrf | Recall@10 | +0.0165 [+0.0016, +0.0319] | higher | +0.0154 [+0.0135, +0.0174] | higher | 7.8x |
| us | xgb_base - hybrid_rrf | MRR@10 | +0.0021 [-0.0192, +0.0236] | no detectable difference | +0.0137 [+0.0088, +0.0190] | higher | 4.2x |
| us | xgb_base - hybrid_rrf | Hit rate@10 | +0.0122 [-0.0067, +0.0327] | no detectable difference | +0.0134 [+0.0080, +0.0187] | higher | 3.7x |
| us | xgb_base - hybrid_rrf | Recall@100 | -0.0018 [-0.0175, +0.0154] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| es | xgb_base - hybrid_rrf | NDCG@10 | +0.0534 [+0.0159, +0.0913] | higher | +0.0274 [+0.0220, +0.0328] | higher | 7.0x |
| es | xgb_base - hybrid_rrf | Recall@10 | +0.0619 [+0.0283, +0.0967] | higher | +0.0202 [+0.0155, +0.0255] | higher | 6.8x |
| es | xgb_base - hybrid_rrf | MRR@10 | +0.0557 [+0.0116, +0.0979] | higher | +0.0329 [+0.0202, +0.0453] | higher | 3.4x |
| es | xgb_base - hybrid_rrf | Hit rate@10 | +0.0296 [-0.0113, +0.0734] | no detectable difference | +0.0229 [+0.0097, +0.0362] | higher | 3.2x |
| es | xgb_base - hybrid_rrf | Recall@100 | +0.0388 [+0.0043, +0.0746] | higher | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| jp | xgb_base - hybrid_rrf | NDCG@10 | +0.0435 [+0.0057, +0.0824] | higher | +0.0129 [+0.0091, +0.0168] | higher | 10.0x |
| jp | xgb_base - hybrid_rrf | Recall@10 | +0.0337 [-0.0032, +0.0701] | no detectable difference | +0.0100 [+0.0063, +0.0139] | higher | 9.6x |
| jp | xgb_base - hybrid_rrf | MRR@10 | +0.0445 [+0.0070, +0.0906] | higher | +0.0042 [-0.0059, +0.0144] | no detectable difference | 4.1x |
| jp | xgb_base - hybrid_rrf | Hit rate@10 | +0.0310 [-0.0058, +0.0753] | no detectable difference | +0.0074 [-0.0015, +0.0164] | no detectable difference | 4.5x |
| jp | xgb_base - hybrid_rrf | Recall@100 | +0.0428 [+0.0087, +0.0787] | higher | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |
| all locales (pooled) | xgb_base - hybrid_rrf | NDCG@10 | +0.0211 [+0.0064, +0.0364] | higher | +0.0178 [+0.0161, +0.0195] | higher | 8.8x |
| all locales (pooled) | xgb_base - hybrid_rrf | Recall@10 | +0.0241 [+0.0113, +0.0377] | higher | +0.0152 [+0.0134, +0.0168] | higher | 7.8x |
| all locales (pooled) | xgb_base - hybrid_rrf | MRR@10 | +0.0142 [-0.0038, +0.0316] | no detectable difference | +0.0146 [+0.0104, +0.0187] | higher | 4.3x |
| all locales (pooled) | xgb_base - hybrid_rrf | Hit rate@10 | +0.0168 [-0.0002, +0.0326] | no detectable difference | +0.0136 [+0.0094, +0.0182] | higher | 3.7x |
| all locales (pooled) | xgb_base - hybrid_rrf | Recall@100 | +0.0089 [-0.0046, +0.0243] | no detectable difference | +0.0000 [+0.0000, +0.0000] | no detectable difference | - |

MRR@10, Recall@10 and Hit rate@10 are identical in the real-ESCI and simulated-preference tables by construction: both use Exact (E) as the binary relevance criterion. Only NDCG@10 reflects the different graded relevance targets (real ESCI gains vs. the simulated preference gains).

## 6. Interpretation

**`three-arm-ranking`** (real ESCI labels, NDCG@10):

- The simulated A/B interval excluded zero in 1 of 8 comparisons (locales and pooled); the paired reference did in 8 of 8.
- Between-arm intervals were 8.5x to 12.1x as wide as the paired intervals: splitting traffic leaves each system fewer sessions, and sessions of one user are correlated.
- Recall@100 is identical for every arm on any given query, so its between-arm differences (up to 0.0360 in absolute value) are pure assignment noise: a built-in A/A check.
- The between-arm estimate has the opposite sign to a paired difference whose interval excludes zero in: jp xgb_base - hybrid_rrf (between arms -0.0339 [-0.0760, +0.0089], paired +0.0127 [+0.0090, +0.0166]).

**`rrf-vs-xgb-base`** (real ESCI labels, NDCG@10):

- The simulated A/B interval excluded zero in 3 of 4 comparisons (locales and pooled); the paired reference did in 4 of 4.
- Between-arm intervals were 7.1x to 10.0x as wide as the paired intervals: splitting traffic leaves each system fewer sessions, and sessions of one user are correlated.
- Recall@100 is identical for every arm on any given query, so its between-arm differences (up to 0.0428 in absolute value) are pure assignment noise: a built-in A/A check.
- The A/A check failed (Recall@100 interval excludes zero) in 2 of 4 checks: es xgb_base - hybrid_rrf (Recall@100 +0.0388 [+0.0043, +0.0746]; sample-ratio p = 0.84); jp xgb_base - hybrid_rrf (Recall@100 +0.0428 [+0.0087, +0.0787]; sample-ratio p = 0.69). Every arm re-ranks the same cached candidates, so this is a difference between the assigned query populations, not in retrieval: by chance, one arm's sessions had candidate pools holding a larger share of their Exact-labelled products. The unit counts match the allocation (sample-ratio p above), so the assignment itself is not broken; a 95% interval excludes zero by chance in about 1 of 20 checks. Between-arm differences in those scopes mix the ranking effect with this imbalance.

- The paired reference reproduces the Phase 5 comparison (same models, candidates and labels). The simulation adds the experiment mechanics (assignment, allocation check, between-arm intervals), not new evidence about ranking quality.
- Differences on the SIMULATED preference target only show how well a system recovers a synthetic signal; they are not evidence about real users.

## 7. Limitations

- Not an online test: no exposure, no behaviour, no novelty or position effects, no interference between users. Offline metrics on historical labels stand in for outcomes an online test would measure (clicks, purchases).
- All users and their histories are SIMULATED; each validation query is paired with one synthetic user deterministically. Real-user effects are unknown.
- ESCI labels are query-level and incomplete (about 20 judged products per query; unjudged = not relevant), so absolute values are lower bounds.
- Few units: 300 / 100 / 100 simulated users per locale. User-level assignment therefore gives wide intervals; this is a property of the simulated population, not of the method.
- One fixed assignment seed is reported; a different seed gives a different split and different between-arm estimates (that variability is what the between-arm intervals describe).
- No sequential testing, power analysis or multiple-comparison correction is applied; intervals are per comparison.

## 8. Reproduce

```powershell
python scripts/run_ab_simulation.py            # writes reports/experiments/ and logs to MLflow
python scripts/run_ab_simulation.py --no-mlflow
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # browse runs locally
```

Inputs are the cached Phase 5 candidates, the saved models and the simulated interaction files; the run never retrieves, rebuilds or writes them. The same configuration and inputs give the same results.
