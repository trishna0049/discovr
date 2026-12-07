# DISCOVR Phase 7: metadata ablation (Phase 1 decision A3)

Generated 2026-12-07T17:18:59+00:00 · evaluation split: **validation** · training: the Phase 5 training sample · the official test split is never read.

## 1. Objective

Phase 1 decision A3 allows Amazon-metadata categories as optional features and asks for every model to be compared with and without them. Question: does the sparse category information (us only) add measurable ranking value?

## 2. Design

- `categories_on`: the Phase 5 setting. `categories_off`: the same cached candidate sets with every product's category path removed in memory.
- Off means: `product_has_category` = 0 for every product (an availability indicator: *no metadata available*, not *no category*), and `category_match` and `user_category_affinity` missing (NaN). Missing values stay missing; no product, candidate or query is removed; the feature list and order are unchanged.
- Both models (A: non-personalised; B: personalised, simulated target) are retrained per configuration on the same training queries, candidates, labels, parameters, seed and early-stopping split. Evaluation uses all validation queries and the same candidates; differences are paired by query (bootstrap, 95%).
- The Phase 5 models and reports are not modified; ablation models are saved under `models/experiments/metadata_ablation`.

Three different things are reported and must not be conflated:

1. **Real ESCI relevance evaluation**: human relevance judgements (E 1.0, S 0.1, C 0.01, I 0.0; unjudged = 0). They are query-level, not user-level.
2. **SIMULATED preference evaluation**: the ESCI gain doubled when a product's brand is a latent brand of the session's synthetic user. It measures recovery of a signal DISCOVR generated itself, and says nothing about real users.
3. **Offline assignment simulation**: how arms would be split and compared in an A/B test, replayed on historical validation queries. No user saw any ranking.

## 3. Category coverage

| Locale | Split | Candidate products with category | Candidate products | Candidate rows with category | Row share | Queries with a query category | Queries | Rows where category_match is defined | Exact (E) candidates with category |
|---|---|---|---|---|---|---|---|---|---|
| us | train | 3,778 | 135,227 | 4,232 | 0.0282 | 275 | 1,500 | 2,524 | 306 |
| us | validation | 12,197 | 498,719 | 18,776 | 0.0251 | 1,331 | 7,489 | 11,543 | 1,385 |
| es | train | 0 | 59,042 | 0 | 0.0000 | 0 | 750 | 0 | 0 |
| es | validation | 0 | 83,159 | 0 | 0.0000 | 0 | 1,133 | 0 | 0 |
| jp | train | 0 | 62,016 | 0 | 0.0000 | 0 | 750 | 0 | 0 |
| jp | validation | 0 | 98,680 | 0 | 0.0000 | 0 | 1,345 | 0 | 0 |

Catalogue: 26,437 us products have a category path (28,497 title-consistent ID matches, decision A3). es and jp have none.

## 4. Training

| Configuration | Model | Best iteration | Early-stopping NDCG@10 | Category features' gain share | SHA-256 (prefix) |
|---|---|---|---|---|---|
| categories_off | base | 249 | 0.5387 | 0.0000% | 1e6327dbd0fae666 |
| categories_off | personalized | 69 | 0.5263 | 0.0000% | 3d7246f095e37f0b |
| categories_on | base | 44 | 0.5279 | 0.0250% | 2e56b45d0a8c5aca |
| categories_on | personalized | 37 | 0.5229 | 0.0256% | d11306dffddf1413 |

Reproducibility: retraining `categories_on` reproduced the saved Phase 5 models bit for bit (identical model checksums).

## 5. Results (all validation queries)

### Real ESCI relevance labels

| Scope | System | Metric | Off | On | On - off [95% CI] | Verdict |
|---|---|---|---|---|---|---|
| us | xgb_base | NDCG@10 | 0.4048 | 0.3973 | -0.0075 [-0.0091, -0.0060] | lower |
| us | xgb_base | Recall@10 | 0.3216 | 0.3170 | -0.0046 [-0.0060, -0.0032] | lower |
| us | xgb_base | MRR@10 | 0.5694 | 0.5594 | -0.0100 [-0.0142, -0.0060] | lower |
| us | xgb_base | Hit rate@10 | 0.7952 | 0.7910 | -0.0041 [-0.0085, +0.0001] | no detectable difference |
| us | xgb_base | Recall@100 | 0.6312 | 0.6312 | +0.0000 [+0.0000, +0.0000] | no detectable difference |
| us | xgb_personalized | NDCG@10 | 0.4006 | 0.3972 | -0.0033 [-0.0044, -0.0024] | lower |
| us | xgb_personalized | Recall@10 | 0.3188 | 0.3168 | -0.0020 [-0.0031, -0.0010] | lower |
| us | xgb_personalized | MRR@10 | 0.5639 | 0.5598 | -0.0041 [-0.0071, -0.0010] | lower |
| us | xgb_personalized | Hit rate@10 | 0.7920 | 0.7898 | -0.0021 [-0.0056, +0.0016] | no detectable difference |
| us | xgb_personalized | Recall@100 | 0.6312 | 0.6312 | +0.0000 [+0.0000, +0.0000] | no detectable difference |
| es | xgb_base | NDCG@10 | 0.4510 | 0.4438 | -0.0072 [-0.0114, -0.0035] | lower |
| es | xgb_base | Recall@10 | 0.3281 | 0.3264 | -0.0017 [-0.0050, +0.0015] | no detectable difference |
| es | xgb_base | MRR@10 | 0.6379 | 0.6217 | -0.0161 [-0.0275, -0.0055] | lower |
| es | xgb_base | Hit rate@10 | 0.8605 | 0.8561 | -0.0044 [-0.0159, +0.0071] | no detectable difference |
| es | xgb_base | Recall@100 | 0.6496 | 0.6496 | +0.0000 [+0.0000, +0.0000] | no detectable difference |
| es | xgb_personalized | NDCG@10 | 0.4489 | 0.4420 | -0.0069 [-0.0101, -0.0039] | lower |
| es | xgb_personalized | Recall@10 | 0.3285 | 0.3251 | -0.0034 [-0.0056, -0.0010] | lower |
| es | xgb_personalized | MRR@10 | 0.6323 | 0.6187 | -0.0136 [-0.0226, -0.0056] | lower |
| es | xgb_personalized | Hit rate@10 | 0.8570 | 0.8526 | -0.0044 [-0.0124, +0.0035] | no detectable difference |
| es | xgb_personalized | Recall@100 | 0.6496 | 0.6496 | +0.0000 [+0.0000, +0.0000] | no detectable difference |
| jp | xgb_base | NDCG@10 | 0.4853 | 0.4770 | -0.0082 [-0.0117, -0.0047] | lower |
| jp | xgb_base | Recall@10 | 0.3580 | 0.3501 | -0.0079 [-0.0114, -0.0044] | lower |
| jp | xgb_base | MRR@10 | 0.6432 | 0.6320 | -0.0112 [-0.0202, -0.0029] | lower |
| jp | xgb_base | Hit rate@10 | 0.8483 | 0.8379 | -0.0104 [-0.0208, -0.0015] | lower |
| jp | xgb_base | Recall@100 | 0.6597 | 0.6597 | +0.0000 [+0.0000, +0.0000] | no detectable difference |
| jp | xgb_personalized | NDCG@10 | 0.4812 | 0.4775 | -0.0036 [-0.0062, -0.0012] | lower |
| jp | xgb_personalized | Recall@10 | 0.3545 | 0.3508 | -0.0037 [-0.0064, -0.0012] | lower |
| jp | xgb_personalized | MRR@10 | 0.6403 | 0.6346 | -0.0057 [-0.0131, +0.0017] | no detectable difference |
| jp | xgb_personalized | Hit rate@10 | 0.8491 | 0.8379 | -0.0112 [-0.0201, -0.0037] | lower |
| jp | xgb_personalized | Recall@100 | 0.6597 | 0.6597 | +0.0000 [+0.0000, +0.0000] | no detectable difference |
| all locales (pooled) | xgb_base | NDCG@10 | 0.4209 | 0.4133 | -0.0076 [-0.0088, -0.0063] | lower |
| all locales (pooled) | xgb_base | Recall@10 | 0.3273 | 0.3225 | -0.0047 [-0.0060, -0.0035] | lower |
| all locales (pooled) | xgb_base | MRR@10 | 0.5871 | 0.5763 | -0.0109 [-0.0140, -0.0073] | lower |
| all locales (pooled) | xgb_base | Hit rate@10 | 0.8098 | 0.8048 | -0.0050 [-0.0089, -0.0011] | lower |
| all locales (pooled) | xgb_base | Recall@100 | 0.6372 | 0.6372 | +0.0000 [+0.0000, +0.0000] | no detectable difference |
| all locales (pooled) | xgb_personalized | NDCG@10 | 0.4169 | 0.4132 | -0.0038 [-0.0047, -0.0028] | lower |
| all locales (pooled) | xgb_personalized | Recall@10 | 0.3247 | 0.3223 | -0.0024 [-0.0033, -0.0015] | lower |
| all locales (pooled) | xgb_personalized | MRR@10 | 0.5820 | 0.5766 | -0.0054 [-0.0078, -0.0028] | lower |
| all locales (pooled) | xgb_personalized | Hit rate@10 | 0.8071 | 0.8035 | -0.0036 [-0.0067, -0.0005] | lower |
| all locales (pooled) | xgb_personalized | Recall@100 | 0.6372 | 0.6372 | +0.0000 [+0.0000, +0.0000] | no detectable difference |

### SIMULATED preference target (synthetic users)

| Scope | System | Metric | Off | On | On - off [95% CI] | Verdict |
|---|---|---|---|---|---|---|
| us | xgb_base | NDCG@10 | 0.4031 | 0.3956 | -0.0075 [-0.0091, -0.0060] | lower |
| us | xgb_base | Recall@10 | 0.3216 | 0.3170 | -0.0046 [-0.0060, -0.0032] | lower |
| us | xgb_base | MRR@10 | 0.5694 | 0.5594 | -0.0100 [-0.0142, -0.0060] | lower |
| us | xgb_base | Hit rate@10 | 0.7952 | 0.7910 | -0.0041 [-0.0085, +0.0001] | no detectable difference |
| us | xgb_base | Recall@100 | 0.6312 | 0.6312 | +0.0000 [+0.0000, +0.0000] | no detectable difference |
| us | xgb_personalized | NDCG@10 | 0.3989 | 0.3956 | -0.0033 [-0.0043, -0.0023] | lower |
| us | xgb_personalized | Recall@10 | 0.3188 | 0.3168 | -0.0020 [-0.0031, -0.0010] | lower |
| us | xgb_personalized | MRR@10 | 0.5639 | 0.5598 | -0.0041 [-0.0071, -0.0010] | lower |
| us | xgb_personalized | Hit rate@10 | 0.7920 | 0.7898 | -0.0021 [-0.0056, +0.0016] | no detectable difference |
| us | xgb_personalized | Recall@100 | 0.6312 | 0.6312 | +0.0000 [+0.0000, +0.0000] | no detectable difference |
| es | xgb_base | NDCG@10 | 0.4497 | 0.4424 | -0.0073 [-0.0115, -0.0036] | lower |
| es | xgb_base | Recall@10 | 0.3281 | 0.3264 | -0.0017 [-0.0050, +0.0015] | no detectable difference |
| es | xgb_base | MRR@10 | 0.6379 | 0.6217 | -0.0161 [-0.0275, -0.0055] | lower |
| es | xgb_base | Hit rate@10 | 0.8605 | 0.8561 | -0.0044 [-0.0159, +0.0071] | no detectable difference |
| es | xgb_base | Recall@100 | 0.6496 | 0.6496 | +0.0000 [+0.0000, +0.0000] | no detectable difference |
| es | xgb_personalized | NDCG@10 | 0.4476 | 0.4407 | -0.0070 [-0.0101, -0.0039] | lower |
| es | xgb_personalized | Recall@10 | 0.3285 | 0.3251 | -0.0034 [-0.0056, -0.0010] | lower |
| es | xgb_personalized | MRR@10 | 0.6323 | 0.6187 | -0.0136 [-0.0226, -0.0056] | lower |
| es | xgb_personalized | Hit rate@10 | 0.8570 | 0.8526 | -0.0044 [-0.0124, +0.0035] | no detectable difference |
| es | xgb_personalized | Recall@100 | 0.6496 | 0.6496 | +0.0000 [+0.0000, +0.0000] | no detectable difference |
| jp | xgb_base | NDCG@10 | 0.4829 | 0.4746 | -0.0083 [-0.0119, -0.0048] | lower |
| jp | xgb_base | Recall@10 | 0.3580 | 0.3501 | -0.0079 [-0.0114, -0.0044] | lower |
| jp | xgb_base | MRR@10 | 0.6432 | 0.6320 | -0.0112 [-0.0202, -0.0029] | lower |
| jp | xgb_base | Hit rate@10 | 0.8483 | 0.8379 | -0.0104 [-0.0208, -0.0015] | lower |
| jp | xgb_base | Recall@100 | 0.6597 | 0.6597 | +0.0000 [+0.0000, +0.0000] | no detectable difference |
| jp | xgb_personalized | NDCG@10 | 0.4788 | 0.4751 | -0.0036 [-0.0063, -0.0011] | lower |
| jp | xgb_personalized | Recall@10 | 0.3545 | 0.3508 | -0.0037 [-0.0064, -0.0012] | lower |
| jp | xgb_personalized | MRR@10 | 0.6403 | 0.6346 | -0.0057 [-0.0131, +0.0017] | no detectable difference |
| jp | xgb_personalized | Hit rate@10 | 0.8491 | 0.8379 | -0.0112 [-0.0201, -0.0037] | lower |
| jp | xgb_personalized | Recall@100 | 0.6597 | 0.6597 | +0.0000 [+0.0000, +0.0000] | no detectable difference |
| all locales (pooled) | xgb_base | NDCG@10 | 0.4191 | 0.4116 | -0.0076 [-0.0088, -0.0063] | lower |
| all locales (pooled) | xgb_base | Recall@10 | 0.3273 | 0.3225 | -0.0047 [-0.0060, -0.0035] | lower |
| all locales (pooled) | xgb_base | MRR@10 | 0.5871 | 0.5763 | -0.0109 [-0.0140, -0.0073] | lower |
| all locales (pooled) | xgb_base | Hit rate@10 | 0.8098 | 0.8048 | -0.0050 [-0.0089, -0.0011] | lower |
| all locales (pooled) | xgb_base | Recall@100 | 0.6372 | 0.6372 | +0.0000 [+0.0000, +0.0000] | no detectable difference |
| all locales (pooled) | xgb_personalized | NDCG@10 | 0.4152 | 0.4114 | -0.0037 [-0.0046, -0.0028] | lower |
| all locales (pooled) | xgb_personalized | Recall@10 | 0.3247 | 0.3223 | -0.0024 [-0.0033, -0.0015] | lower |
| all locales (pooled) | xgb_personalized | MRR@10 | 0.5820 | 0.5766 | -0.0054 [-0.0078, -0.0028] | lower |
| all locales (pooled) | xgb_personalized | Hit rate@10 | 0.8071 | 0.8035 | -0.0036 [-0.0067, -0.0005] | lower |
| all locales (pooled) | xgb_personalized | Recall@100 | 0.6372 | 0.6372 | +0.0000 [+0.0000, +0.0000] | no detectable difference |

MRR@10, Recall@10 and Hit rate@10 are identical in the real-ESCI and simulated-preference tables by construction: both use Exact (E) as the binary relevance criterion. Only NDCG@10 reflects the different graded relevance targets (real ESCI gains vs. the simulated preference gains).

## 6. Queries where categories can matter (us)

| Subset | Queries | System | NDCG@10 on - off [95% CI] | Verdict |
|---|---|---|---|---|
| with_categorised_candidate | 1,775 | xgb_base | -0.0102 [-0.0134, -0.0072] | lower |
| with_categorised_candidate | 1,775 | xgb_personalized | -0.0042 [-0.0065, -0.0020] | lower |
| with_category_match_signal | 650 | xgb_base | -0.0067 [-0.0121, -0.0011] | lower |
| with_category_match_signal | 650 | xgb_personalized | -0.0022 [-0.0059, +0.0014] | no detectable difference |

`with_categorised_candidate`: at least one candidate has a category path. `with_category_match_signal`: additionally, Phase 2 detected a query category, so `category_match` can be defined. Real ESCI labels.

## 7. Robustness: training seeds

The primary comparison trains with seed 42. Both configurations were retrained with seeds 1, 2, 3, 4, 5: same training data and parameters; only XGBoost's random state and the early-stopping query split change. Nothing is selected or tuned from these runs. Mean NDCG@10, real ESCI labels, all validation queries:

| Scope | System | On - off per seed (1, 2, 3, 4, 5, 42) | Mean | Range | Seeds: on higher / off higher |
|---|---|---|---|---|---|
| us | xgb_base | -0.0012 / -0.0011 / -0.0064 / +0.0016 / -0.0002 / -0.0075 | -0.0025 | -0.0075 to +0.0016 | 1 / 5 of 6 |
| us | xgb_personalized | -0.0008 / +0.0022 / +0.0019 / +0.0028 / +0.0046 / -0.0034 | +0.0012 | -0.0034 to +0.0046 | 4 / 2 of 6 |
| es | xgb_base | -0.0020 / -0.0001 / -0.0081 / +0.0006 / -0.0006 / -0.0072 | -0.0029 | -0.0081 to +0.0006 | 1 / 5 of 6 |
| es | xgb_personalized | -0.0015 / +0.0021 / -0.0016 / +0.0015 / +0.0046 / -0.0069 | -0.0003 | -0.0069 to +0.0046 | 3 / 3 of 6 |
| jp | xgb_base | -0.0045 / -0.0023 / -0.0042 / +0.0011 / -0.0015 / -0.0083 | -0.0033 | -0.0083 to +0.0011 | 1 / 5 of 6 |
| jp | xgb_personalized | -0.0008 / +0.0014 / +0.0009 / +0.0013 / +0.0026 / -0.0037 | +0.0003 | -0.0037 to +0.0026 | 4 / 2 of 6 |
| all locales (pooled) | xgb_base | -0.0017 / -0.0012 / -0.0063 / +0.0014 / -0.0005 / -0.0076 | -0.0026 | -0.0076 to +0.0014 | 1 / 5 of 6 |
| all locales (pooled) | xgb_personalized | -0.0008 / +0.0021 / +0.0014 / +0.0024 / +0.0042 / -0.0037 | +0.0009 | -0.0037 to +0.0042 | 4 / 2 of 6 |

| Seed | Best iteration off (A / B) | Best iteration on (A / B) |
|---|---|---|
| 1 | 278 / 237 | 149 / 238 |
| 2 | 307 / 70 | 167 / 136 |
| 3 | 139 / 48 | 45 / 135 |
| 4 | 147 / 80 | 214 / 132 |
| 5 | 215 / 18 | 181 / 102 |

## 8. Interpretation

- Primary seed, NDCG@10 (real ESCI labels): the on - off interval excluded zero in 8 of 8 comparisons: us xgb_base (-0.0075 [-0.0091, -0.0060]); us xgb_personalized (-0.0033 [-0.0044, -0.0024]); es xgb_base (-0.0072 [-0.0114, -0.0035]); es xgb_personalized (-0.0069 [-0.0101, -0.0039]); jp xgb_base (-0.0082 [-0.0117, -0.0047]); jp xgb_personalized (-0.0036 [-0.0062, -0.0012]); all locales (pooled) xgb_base (-0.0076 [-0.0088, -0.0063]); all locales (pooled) xgb_personalized (-0.0038 [-0.0047, -0.0028]). These intervals cover query sampling only, not the randomness of model training.
- es and jp have **no** category data, so the features cannot act there. One XGBoost model scores all locales, so masking the us category values changes the shared trees for every locale: the category columns stay in the feature list but become constant or missing, a few split choices change, boosting compounds them, and early stopping picks a different iteration (base model best iteration: off 249, on 44). Their model A differences (es -0.0072 [-0.0114, -0.0035]; jp -0.0082 [-0.0117, -0.0047]) show how large a difference this training sensitivity alone produces.
- `xgb_base`, mean on - off NDCG@10 over all seeds: us -0.0025, where the category features can act, vs es -0.0029, jp -0.0033, where they cannot. A category effect would show up as a us difference beyond the es/jp one.
- `xgb_personalized`, mean on - off NDCG@10 over all seeds: us +0.0012, where the category features can act, vs es -0.0003, jp +0.0003, where they cannot. A category effect would show up as a us difference beyond the es/jp one.
- Training variance alone: pooled `xgb_base` with categories on scored NDCG@10 0.4129 to 0.4206 across seeds; the Phase 5 model (seed 42) scored 0.4133, one draw from that range.
- Training variance alone: pooled `xgb_personalized` with categories on scored NDCG@10 0.4132 to 0.4208 across seeds; the Phase 5 model (seed 42) scored 0.4132, one draw from that range.
- Pooled `xgb_base`: on - off NDCG@10 ranged from -0.0076 to +0.0014 over 6 training seeds (mean -0.0026; on higher in 1, off higher in 5); the difference changes sign across seeds.
- Pooled `xgb_personalized`: on - off NDCG@10 ranged from -0.0037 to +0.0042 over 6 training seeds (mean +0.0009; on higher in 4, off higher in 2); the difference changes sign across seeds.
- In the primary `categories_on` models the three category features carry 0.0250% to 0.0256% of the total gain.
- A difference that also appears where no category data exists, or whose sign depends on the training seed, is not evidence of value either way.

**Conclusion:** a ranking benefit of the sparse category features is **not robustly established**. This does not show that they have zero value: an effect smaller than the training-seed variation (pooled model A NDCG@10 varied by 0.0077 across seeds) cannot be resolved with this design. It concerns *this* coverage (about 2% of us products) and these three features, not richer category data.

## 9. Limitations

- Category metadata covers only us products with a title-consistent Amazon Reviews 2023 ID match; es and jp have none, by decision A3.
- Only the Phase 2 product-role query category (us) and the product's category path are used; no other metadata field is tested.
- One training sample (3,000 queries); parameters were fixed a priori and not re-tuned for either configuration. The seed replicates are few and measure training variance only; the bootstrap intervals measure query sampling only.
- ESCI labels are incomplete (unjudged = not relevant), so absolute values are lower bounds; model B's target and user features are SIMULATED.

## 10. Reproduce

```powershell
python scripts/run_metadata_ablation.py            # writes reports/experiments/ and logs to MLflow
python scripts/run_metadata_ablation.py --no-mlflow
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db   # browse runs locally
```

Inputs are the cached Phase 5 candidates, the saved models and the simulated interaction files; the run never retrieves, rebuilds or writes them. The same configuration and inputs give the same results.
