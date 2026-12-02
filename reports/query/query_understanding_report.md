# DISCovr — Phase 2 query understanding: evaluation report

Generated 2026-12-02T14:39:13+00:00 by `scripts/evaluate_query_understanding.py` (vocabulary `0bd40595ddfc4712`). All numbers below are produced by that script; the subjective typo review is in [`manual_review.md`](manual_review.md) and the Phase 2 review corrections in [`phase2_review_corrections.md`](phase2_review_corrections.md).

> **Development-set results.** Every validation-split number in this report is a *development-set* result: rules were adjusted after inspecting validation output, so these numbers are optimistic and must not be read as held-out performance. Silver agreement is **not precision**. The official test split is not read by Phase 2.

## 1. Methodology

* **Data.** Vocabularies come from the processed product catalogue (brands, title words), the Amazon Electronics metadata (category tree) and **official-train queries only** (`query.vocabulary_query_splits = ['train']`). Evaluation uses the **validation split** (9,967 queries: es 1,133, jp 1,345, us 7,489; small-version subset 3,380). **The official test split is never read.**
* **Development caveat.** Validation output was inspected while building Phase 2 (typo guards, category rules and colour handling were refined after reviewing it). The validation split is therefore a *development set*; held-out evaluation is deferred to a later phase.
* **Controlled cases** (`src/query/evaluation_cases.py`): hand-labelled with the *intended* interpretation (not the current output). Known weaknesses are kept and reported as failures. Exact-match accuracy is reported only for these.
* **Silver-standard agreement** (no human labels exist for query intent): brands are compared with the brands of the query's Exact-labelled products; categories (US) with the Amazon-metadata categories of Exact products that have a title-consistent metadata match. This is agreement with weak labels, **not precision**.
* **Typo correction** is measured with a seeded perturbation experiment (one random edit injected into frequent, correctly spelled words of validation queries) and a **subjective review** of a sample of real corrections. That review was performed by the AI assistant that built Phase 2 (not by a human annotator) and should be spot-checked by a person.
* **Coverage** (share of queries with an extraction) is reported everywhere else.

## 2. Summary (controlled cases: hand-labelled; all other rows: development set)

| component | evidence | result |
|---|---|---|
| normalisation | controlled cases (10/10) | 100.0% |
| price | controlled cases (44/44) | 100.0% |
| attributes | controlled cases (32/32) | 100.0% |
| typo | controlled cases (22/24) | 91.7% |
| brand | controlled cases (18/18) | 100.0% |
| category | controlled cases (13/14) | 92.9% |
| brand (us) | silver agreement / explicit-brand recall | 72.2% / 95.8% |
| brand (es) | silver agreement / explicit-brand recall | 81.8% / 96.6% |
| brand (jp) | silver agreement / explicit-brand recall | 79.8% / 95.9% |
| category (us) | silver agreement strict / lenient | 50.5% / 58.9% (n=297) |
| typo (us) | perturbation: restored / wrong / unchanged | 90.3% / 0.9% / 8.8% |

## 3. Vocabularies

| locale | catalogue brands | with ≥ min products | accepted surfaces | rejected: common word | rejected: low query support | training queries |
|---|---|---|---|---|---|---|
| es | 56,917 | 18,266 | 18,070 | 136 | 14 | 10,203 |
| jp | 57,189 | 19,044 | 26,154 | 173 | 17 | 12,112 |
| us | 206,172 | 71,397 | 70,196 | 528 | 400 | 67,398 |

Category vocabulary (us): 1,642 phrases from 1,381 metadata category nodes; 14 promotional/internal nodes excluded; 17 synonyms applied, 0 skipped (target missing). es/jp have **no category vocabulary** (the metadata is US/English only), so they never receive a category.

## 4. Controlled test cases

### Normalisation — 10/10 (100.0%)

| # | query | expected | observed | result |
|---|---|---|---|---|
| 1 | `  Apple   iPhone  ` | apple iphone | apple iphone | pass |
| 2 | `ｆｉｔｂｉｔ` | fitbit | fitbit | pass |
| 3 | `ﾊﾞﾀｰｹｰｽ` | バターケース | バターケース | pass |
| 4 | `bowers &amp; wilkins` | bowers & wilkins | bowers & wilkins | pass |
| 5 | `Algodón ORGÁNICO` | algodón orgánico | algodón orgánico | pass |
| 6 | `iPhone８ ケース` | iphone8 ケース | iphone8 ケース | pass |
| 7 | `WH-1000XM4` | wh-1000xm4 | wh-1000xm4 | pass |
| 8 | `​Sony﻿` | sony | sony | pass |
| 9 | `Zapatillas Niño` | zapatillas niño | zapatillas niño | pass |
| 10 | `` |  |  | pass |

### Price intent — 44/44 (100.0%)

| # | locale | query | expected | observed | result |
|---|---|---|---|---|---|
| 1 | us | `laptop under 20000` | –; 20000.0; –; < | –; 20000.0; –; < | pass |
| 2 | us | `phone below ₹20,000` | –; 20000.0; INR; < | –; 20000.0; INR; < | pass |
| 3 | us | `headphones less than 500` | –; 500.0; –; < | –; 500.0; –; < | pass |
| 4 | us | `watch above $100` | 100.0; –; USD; > | 100.0; –; USD; > | pass |
| 5 | us | `tv over 1000` | 1000.0; –; –; > | 1000.0; –; –; > | pass |
| 6 | us | `speaker between 500 and 1000` | 500.0; 1000.0; –; between | 500.0; 1000.0; –; between | pass |
| 7 | us | `phone ₹15000 to ₹25000` | 15000.0; 25000.0; INR; between | 15000.0; 25000.0; INR; between | pass |
| 8 | us | `shoes at least 500` | 500.0; –; –; >= | 500.0; –; –; >= | pass |
| 9 | us | `bag maximum 3000` | –; 3000.0; –; <= | –; 3000.0; –; <= | pass |
| 10 | us | `camera minimum 1000` | 1000.0; –; –; >= | 1000.0; –; –; >= | pass |
| 11 | us | `earbuds under $49.99` | –; 49.99; USD; < | –; 49.99; USD; < | pass |
| 12 | us | `tablet under 1,00,000 rs` | –; 100000.0; INR; < | –; 100000.0; INR; < | pass |
| 13 | us | `gift under 20k` | –; 20000.0; –; < | –; 20000.0; –; < | pass |
| 14 | us | `monitor from $150 to $300` | 150.0; 300.0; USD; between | 150.0; 300.0; USD; between | pass |
| 15 | us | `chair $50-$100` | 50.0; 100.0; USD; between | 50.0; 100.0; USD; between | pass |
| 16 | us | `toys under 10 dollars` | –; 10.0; USD; < | –; 10.0; USD; < | pass |
| 17 | us | `jacket up to 2000 inr` | –; 2000.0; INR; <= | –; 2000.0; INR; <= | pass |
| 18 | us | `ring under £200` | –; 200.0; GBP; < | –; 200.0; GBP; < | pass |
| 19 | us | `laptop price 500-800` | 500.0; 800.0; –; between | 500.0; 800.0; –; between | pass |
| 20 | us | `bike over €300` | 300.0; –; EUR; > | 300.0; –; EUR; > | pass |
| 21 | us | `under 500 over 100` | 100.0; 500.0; –; between | 100.0; 500.0; –; between | pass |
| 22 | us | `air max 90` | – | – | pass |
| 23 | us | `multivitamin for men over 50` | – | – | pass |
| 24 | us | `toys for kids under 5` | – | – | pass |
| 25 | us | `laptop under 5 lbs` | – | – | pass |
| 26 | us | `led bulbs over 100 watts` | – | – | pass |
| 27 | us | `10-20 gauge wire` | – | – | pass |
| 28 | us | `$25 gift card` | – | – | pass |
| 29 | us | `under armour hoodie` | – | – | pass |
| 30 | us | `between 900 and 500 dollars` | – | – | pass |
| 31 | us | `between $10 and €20` | – | – | pass |
| 32 | us | `over 50% off` | – | – | pass |
| 33 | es | `zapatillas menos de 50€` | –; 50.0; EUR; < | –; 50.0; EUR; < | pass |
| 34 | es | `auriculares por menos de 30 euros` | –; 30.0; EUR; < | –; 30.0; EUR; < | pass |
| 35 | es | `móvil entre 100 y 200 euros` | 100.0; 200.0; EUR; between | 100.0; 200.0; EUR; between | pass |
| 36 | es | `reloj hasta 1.000 €` | –; 1000.0; EUR; <= | –; 1000.0; EUR; <= | pass |
| 37 | es | `funda más de 19,99€` | 19.99; –; EUR; > | 19.99; –; EUR; > | pass |
| 38 | es | `mochila desde 20` | – | – | pass |
| 39 | jp | `イヤホン 3000円以下` | –; 3000.0; JPY; <= | –; 3000.0; JPY; <= | pass |
| 40 | jp | `ケース 1000円未満` | –; 1000.0; JPY; < | –; 1000.0; JPY; < | pass |
| 41 | jp | `財布 5000円以上` | 5000.0; –; JPY; >= | 5000.0; –; JPY; >= | pass |
| 42 | jp | `時計 1000円~3000円` | 1000.0; 3000.0; JPY; between | 1000.0; 3000.0; JPY; between | pass |
| 43 | jp | `¥2000以下 充電器` | –; 2000.0; JPY; <= | –; 2000.0; JPY; <= | pass |
| 44 | jp | `マウス 2000以下` | – | – | pass |

### Attributes — 32/32 (100.0%)

| # | locale | query | expected | observed | result |
|---|---|---|---|---|---|
| 1 | us | `apple iphone 16 black 256gb` | colour; black; model_identifier; iphone 16; storage; 256gb | colour; black; model_identifier; iphone 16; storage; 256gb | pass |
| 2 | us | `laptop 16gb ram 512gb ssd` | ram; 16gb; storage; 512gb | ram; 16gb; storage; 512gb | pass |
| 3 | us | `8gb ram` | ram; 8gb | ram; 8gb | pass |
| 4 | us | `ram 8gb laptop` | ram; 8gb | ram; 8gb | pass |
| 5 | us | `laptop with 8 gb of ram and 256 gb storage` | ram; 8gb; storage; 256gb | ram; 8gb; storage; 256gb | pass |
| 6 | us | `32gb micro sd card` | storage; 32gb | storage; 32gb | pass |
| 7 | us | `1tb external hard drive` | storage; 1tb | storage; 1tb | pass |
| 8 | us | `16gb usb flash drive` | storage; 16gb | storage; 16gb | pass |
| 9 | us | `8gb` | capacity; 8gb | capacity; 8gb | pass |
| 10 | us | `galaxy s25 ultra` | model_identifier; galaxy s25 ultra | model_identifier; galaxy s25 ultra | pass |
| 11 | us | `rtx 4070 graphics card` | model_identifier; rtx 4070 | model_identifier; rtx 4070 | pass |
| 12 | us | `sony wh-1000xm4` | model_identifier; wh-1000xm4 | model_identifier; wh-1000xm4 | pass |
| 13 | us | `42 inch tv` | size; 42inch | size; 42inch | pass |
| 14 | us | `15.6-inch laptop sleeve` | size; 15.6-inch | size; 15.6-inch | pass |
| 15 | us | `5000mah power bank` | battery_capacity; 5000mah | battery_capacity; 5000mah | pass |
| 16 | us | `rose gold watch` | colour; rose gold | colour; rose gold | pass |
| 17 | us | `5 in 1 usb hub` | (none) | (none) | pass |
| 18 | us | `4k tv` | (none) | (none) | pass |
| 19 | us | `mp3 player` | (none) | (none) | pass |
| 20 | us | `black panther figure` | (none) | (none) | pass |
| 21 | us | `white noise machine` | (none) | (none) | pass |
| 22 | us | `white noise` | (none) | (none) | pass |
| 23 | us | `blue yeti microphone` | (none) | (none) | pass |
| 24 | us | `black panther costume black` | colour; black | colour; black | pass |
| 25 | us | `white noise machine white` | colour; white | colour; white | pass |
| 26 | us | `black iphone case` | colour; black | colour; black | pass |
| 27 | es | `pantera negra disfraz` | (none) | (none) | pass |
| 28 | es | `funda negra iphone 12` | colour; negra; model_identifier; iphone 12 | colour; negra; model_identifier; iphone 12 | pass |
| 29 | es | `televisor 55 pulgadas` | size; 55pulgadas | size; 55pulgadas | pass |
| 30 | jp | `ブラック イヤホン` | colour; ブラック | colour; ブラック | pass |
| 31 | jp | `テレビ 32インチ` | size; 32インチ | size; 32インチ | pass |
| 32 | jp | `iphone8用ケース` | model_identifier; iphone8 | model_identifier; iphone8 | pass |

### Typo correction — 22/24 (91.7%)

| # | locale | query | expected | observed | result |
|---|---|---|---|---|---|
| 1 | us | `bluetoth speaker` | bluetoth→bluetooth | bluetoth→bluetooth | pass |
| 2 | us | `samsnug tv` | samsnug→samsung | samsnug→samsung | pass |
| 3 | us | `wireles mouse` | wireles→wireless | (no change) | FAIL |
| 4 | us | `headphnoes` | headphnoes→headphones | headphnoes→headphones | pass |
| 5 | us | `keybaord` | keybaord→keyboard | keybaord→keyboard | pass |
| 6 | us | `backpak` | backpak→backpack | backpak→backpack | pass |
| 7 | us | `sunglases` | sunglases→sunglasses | sunglases→sunglasses | pass |
| 8 | us | `microphne` | microphne→microphone | microphne→microphone | pass |
| 9 | us | `umbrela` | umbrela→umbrella | umbrela→umbrella | pass |
| 10 | us | `jewlery box` | jewlery→jewelry | (no change) | FAIL |
| 11 | us | `iphone 15 pro` | (no change) | (no change) | pass |
| 12 | us | `sony wh-1000xm4` | (no change) | (no change) | pass |
| 13 | us | `fujifilm x100f` | (no change) | (no change) | pass |
| 14 | us | `kitchenaid mixer` | (no change) | (no change) | pass |
| 15 | us | `skullcandy earbuds` | (no change) | (no change) | pass |
| 16 | us | `oneplus nord` | (no change) | (no change) | pass |
| 17 | us | `bose qc45` | (no change) | (no change) | pass |
| 18 | us | `hdmi` | (no change) | (no change) | pass |
| 19 | us | `usb c` | (no change) | (no change) | pass |
| 20 | us | `lenovo thinkpad` | (no change) | (no change) | pass |
| 21 | es | `zapatillas runing` | (no change) | (no change) | pass |
| 22 | es | `auriculres inalambricos` | (no change) | (no change) | pass |
| 23 | jp | `ヘッドホン` | (no change) | (no change) | pass |
| 24 | jp | `iphnoe ケース` | (no change) | (no change) | pass |

### Brands (real vocabulary) — 18/18 (100.0%)

| # | locale | query | expected | observed | result |
|---|---|---|---|---|---|
| 1 | us | `apple iphone 16` | apple | Apple | pass |
| 2 | us | `under armour hoodie` | under armour | Under Armour | pass |
| 3 | us | `otterbox case for samsung galaxy s21` | otterbox | OtterBox | pass |
| 4 | us | `nike air max` | nike | Nike | pass |
| 5 | us | `new balance 574` | new balance | New Balance | pass |
| 6 | us | `hp laptop` | hp | HP | pass |
| 7 | us | `levi's jeans` | levi's | Levi's | pass |
| 8 | us | `amazon basics hdmi cable` | amazon basics | Amazon Basics | pass |
| 9 | us | `avengers lego set` | lego | LEGO | pass |
| 10 | us | `case for iphone` | – | – | pass |
| 11 | us | `gap filler foam` | – | – | pass |
| 12 | us | `batman toys` | – | – | pass |
| 13 | us | `black dress` | – | – | pass |
| 14 | es | `zapatillas adidas` | adidas | adidas | pass |
| 15 | es | `funda para samsung` | – | – | pass |
| 16 | jp | `パナソニック ドライヤー` | パナソニック | パナソニック(Panasonic) | pass |
| 17 | jp | `ソニー イヤホン` | ソニー | ソニー(SONY) | pass |
| 18 | jp | `fitbit バンド` | fitbit | Fitbit(フィットビット) | pass |

### Categories (real vocabulary) — 13/14 (92.9%)

| # | locale | query | expected | observed | result |
|---|---|---|---|---|---|
| 1 | us | `wireless earbuds` | Earbud Headphones | Earbud Headphones | pass |
| 2 | us | `gaming laptop` | Laptops | Laptops | pass |
| 3 | us | `55 inch tv` | Televisions | Televisions | pass |
| 4 | us | `webcam for pc` | Webcams | Webcams | pass |
| 5 | us | `usb flash drive` | USB Flash Drives | USB Flash Drives | pass |
| 6 | us | `computer mouse` | Mice | Mice | pass |
| 7 | us | `monitor arm` | Monitor Arms | Monitor Arms | pass |
| 8 | us | `memory card 64gb` | Memory Cards | Memory Cards | pass |
| 9 | us | `running shoes` | – | – | pass |
| 10 | us | `memory foam pillow` | – | – | pass |
| 11 | us | `memory foam mattress topper` | – | – | pass |
| 12 | us | `nintendo switch` | – | Switches | FAIL |
| 13 | es | `auriculares bluetooth` | – | – | pass |
| 14 | jp | `ワイヤレスイヤホン` | – | – | pass |

## 5. Coverage on validation queries (development set)

Share of queries with each extraction. *full* = all validation queries; *small* = validation queries with at least one small-version row (reported separately).

**full** (us n=7,489, es n=1,133, jp n=1,345, all n=9,967)

| metric | us | es | jp | all |
|---|---|---|---|---|
| normalised = Phase 1 `query_normalized` | 100.0% | 100.0% | 100.0% | 100.0% |
| language confident | 100.0% | 100.0% | 92.5% | 99.0% |
| ≥1 typo correction | 2.3% | 0.0% | 0.0% | 1.7% |
| product brand | 22.8% | 23.4% | 17.5% | 22.2% |
| compatibility brand | 0.3% | 0.1% | 0.0% | 0.2% |
| category | 13.4% | 0.0% | 0.0% | 10.0% |
| price intent | 0.1% | 0.0% | 0.0% | 0.1% |
| any attribute | 11.5% | 8.8% | 6.7% | 10.5% |
| colour | 6.2% | 2.8% | 1.3% | 5.2% |
| model identifier | 4.1% | 4.8% | 5.1% | 4.3% |
| storage | 0.2% | 0.5% | 0.0% | 0.2% |
| RAM | 0.0% | 0.1% | 0.0% | 0.0% |
| capacity (RAM/storage ambiguous) | 0.0% | 0.0% | 0.1% | 0.0% |
| size (inch) | 1.3% | 0.7% | 0.2% | 1.1% |
| battery capacity | 0.0% | 0.0% | 0.0% | 0.0% |
| retrieval query ≠ normalised (price removed) | 0.1% | 0.0% | 0.0% | 0.1% |
| corrected query variant created | 2.3% | 0.0% | 0.0% | 1.7% |

**small** (us n=2,089, es n=563, jp n=728, all n=3,380)

| metric | us | es | jp | all |
|---|---|---|---|---|
| normalised = Phase 1 `query_normalized` | 100.0% | 100.0% | 100.0% | 100.0% |
| language confident | 100.0% | 100.0% | 94.1% | 98.7% |
| ≥1 typo correction | 2.8% | 0.0% | 0.0% | 1.8% |
| product brand | 23.3% | 22.7% | 16.6% | 21.8% |
| compatibility brand | 0.4% | 0.2% | 0.0% | 0.3% |
| category | 12.5% | 0.0% | 0.0% | 7.7% |
| price intent | 0.1% | 0.0% | 0.0% | 0.1% |
| any attribute | 15.6% | 13.1% | 7.4% | 13.4% |
| colour | 8.9% | 4.6% | 1.8% | 6.7% |
| model identifier | 5.0% | 6.9% | 5.1% | 5.4% |
| storage | 0.3% | 0.5% | 0.0% | 0.3% |
| RAM | 0.1% | 0.2% | 0.0% | 0.1% |
| capacity (RAM/storage ambiguous) | 0.0% | 0.0% | 0.1% | 0.0% |
| size (inch) | 1.8% | 1.1% | 0.4% | 1.4% |
| battery capacity | 0.0% | 0.0% | 0.0% | 0.0% |
| retrieval query ≠ normalised (price removed) | 0.1% | 0.0% | 0.0% | 0.1% |
| corrected query variant created | 2.8% | 0.0% | 0.0% | 1.8% |

Normalisation steps applied (full validation set):

| step | us | es | jp |
|---|---|---|---|
| case_folding | 0.2% | 0.0% | 0.0% |
| unicode_nfkc | 0.0% | 0.0% | 1.9% |
| whitespace | 0.0% | 0.0% | 0.0% |

## 6. Brand extraction — silver agreement (development set; not precision)

* *silver agreement*: among queries with an extracted product brand and at least one Exact product with a known brand, the share where the extracted brand is the brand of an Exact product. Disagreement is not always an error (e.g. "apple watch band": the Exact products are third-party bands).
* *explicit-brand recall*: among queries whose Exact products all share one brand that is written in the query, the share where that brand is extracted (any role).

**full**

| locale | queries w/ Exact brand | brand extracted | silver agreement | explicit-brand queries | explicit-brand recall |
|---|---|---|---|---|---|
| es | 1,125 | 264 | 81.8% | 118 | 96.6% |
| jp | 1,247 | 228 | 79.8% | 97 | 95.9% |
| us | 7,337 | 1,678 | 72.2% | 670 | 95.8% |

**small**

| locale | queries w/ Exact brand | brand extracted | silver agreement | explicit-brand queries | explicit-brand recall |
|---|---|---|---|---|---|
| es | 560 | 128 | 76.6% | 48 | 95.8% |
| jp | 681 | 118 | 77.1% | 39 | 97.4% |
| us | 2,040 | 477 | 63.3% | 163 | 96.9% |

## 7. Category extraction — silver agreement (US; development set; not precision)

Evaluable validation queries (an Exact product has a title-consistent metadata match with a non-empty category path): **573** of 7,489 US queries. Category extracted for 297 (51.8%).

| agreement | definition | value |
|---|---|---|
| strict | extracted node name occurs in the product's category path | 50.5% |
| lenient | head word of the matched phrase occurs in a node name of the path | 58.9% |

The evaluable subset is biased towards electronics (only products with metadata matches qualify), so these numbers do not describe non-electronics queries, where the correct behaviour is usually *no category*.

## 8. Typo correction (development set)

Perturbation experiment (seed 42, 1,000 words; each a frequent, correctly spelled word from a US validation query with one injected edit):

| edit type | restored | wrong correction | not corrected | restored rate | wrong rate |
|---|---|---|---|---|---|
| all | 903 | 9 | 88 | 90.3% | 0.9% |
| delete | 198 | 0 | 50 | 79.8% | 0.0% |
| insert | 245 | 2 | 13 | 94.2% | 0.8% |
| substitute | 230 | 1 | 13 | 94.3% | 0.4% |
| transpose | 230 | 6 | 12 | 92.7% | 2.4% |

Wrong corrections in the experiment (sample):

| original | typo | corrected to |
|---|---|---|
| chopper | cdopper | copper |
| sleeves | sleevse | sleeve |
| sponges | spongse | sponge |
| cleanser | cleanesr | cleaner |
| chairs | chaisr | chair |
| steering | stereing | sterling |
| winding | winnding | winning |
| wiring | wirting | writing |
| bearded | beraded | beaded |

On real US validation queries 2.3% of queries received an applied correction (174 corrections). Every proposal is kept in `processing_metadata.typo_proposals`. **Corrections never change the primary `retrieval_query`**: `applied` ones only build the optional additional `corrected_query_variant` (all applied corrections, left to right — one variant per query). Proposal decisions:

| decision | proposals |
|---|---|
| ambiguous | 49 |
| applied | 174 |
| below_min_similarity | 101 |
| target_looks_misspelled | 9 |

Sample of abstained proposals (these appear in neither query):

| query | token | candidate | runner-up | confidence | decision |
|---|---|---|---|---|---|
| `+proofer for yogourt -brod and not frozen and not automatic` | proofer | proof | trooper | 0.9563 | below_min_similarity |
| `A lightweight one with long battery life and quick processor with adequate storage. One that can be transported easily with at least a 13 inch screen and backlit keyboard.` | adequate | equate | – | 1 | below_min_similarity |
| `A lightweight one with long battery life and quick processor with adequate storage. One that can be transported easily with at least a 13 inch screen and backlit keyboard.` | transported | transporter | transport | 0.1435 | ambiguous |
| `I need to buy a thin, lightweat laptop, with good storage and battery life, it needs to have a webcam and charge using USBC.` | lightweat | nightwear | lightyear | 0.702 | below_min_similarity |
| `blacknight stands` | blacknight | blacklight | backlight | 0.277 | ambiguous |
| `blichmann burner` | blichmann | bachmann | – | 1 | below_min_similarity |
| `borsin cheese` | borsin | torsion | brain | 0.0413 | below_min_similarity |
| `brithest led h11` | brithest | brightest | richest | 0.7288 | below_min_similarity |
| `cosby show` | cosby | crosby | cosy | 0.2281 | ambiguous |
| `damian lillard 4` | lillard | billiard | pillar | 0.3682 | below_min_similarity |
| `delie fajas colombianas` | delie | deli | decline | 0.6387 | ambiguous |
| `erogan books` | erogan | roman | argan | 0.5268 | below_min_similarity |
| `food grade ductir` | ductir | ducting | doctor | 0.0528 | below_min_similarity |
| `forlash` | forlash | flash | karlash | 0.9928 | below_min_similarity |
| `fortnite ikonik costume for boys` | ikonik | ionic | iconic | 0.6027 | below_min_similarity |
| `fusion pro glode refill` | glode | glove | globe | 0.6432 | ambiguous |
| `gel kayano 26 men` | kayano | kayak | katana | 0.7577 | below_min_similarity |
| `haiwain shirt for men` | haiwain | hawaii | hairpin | 0.6689 | below_min_similarity |
| `hand held vacumn cleaners` | vacumn | vacuums | vaccum | 0.7966 | below_min_similarity |
| `laser ingravor, cutter` | ingravor | engraver | – | 1 | below_min_similarity |
| `nate berkus curtains` | berkus | versus | berets | 0.618 | below_min_similarity |
| `naveen jain` | naveen | sateen | raven | 0.6385 | below_min_similarity |
| `polystar embroidery thread` | polystar | polyester | joystar | 0.974 | below_min_similarity |
| `she's not there by jennifer finney boylan` | boylan | poulan | dylan | 0.7328 | below_min_similarity |
| `snaple` | snaple | snapple | staple | 0.0785 | ambiguous |
| `squirell cage` | squirell | squirrels | squirtle | 0.6735 | below_min_similarity |
| `trainnimg wheels for adults` | trainnimg | trainning | – | 1 | target_looks_misspelled |
| `wahoo tickrx` | tickrx | tick | ticket | 0.6163 | below_min_similarity |
| `water glass stainer` | stainer | strainer | stained | 0.701 | ambiguous |
| `zaterans seasoning` | zaterans | veterans | – | 1 | below_min_similarity |

A subjectively reviewed random sample of applied corrections is in [`manual_review.md`](manual_review.md) (AI-assistant review, not a human annotation).

## 9. Price intent on real queries

Price expressions are rare in ESCI. All 8 detected validation-query price intents:

| locale | query | operator | min | max | currency | expression |
|---|---|---|---|---|---|---|
| us | `I would choose a reasonably-priced (under $50) short trenchcoat as a replacement.` | < | – | 50.0 | USD | `under $50` |
| us | `butter slime under 1dollar` | < | – | 1.0 | USD | `under 1dollar` |
| us | `cheap shell necklaces under 2 dollars` | < | – | 2.0 | USD | `under 2 dollars` |
| us | `cheap wireless earbuds under 10 dollars` | < | – | 10.0 | USD | `under 10 dollars` |
| us | `high back chair under 100` | < | – | 100.0 | – | `under 100` |
| us | `incubator for chicks under 50 dollars` | < | – | 50.0 | USD | `under 50 dollars` |
| us | `magazine file holder under 10` | < | – | 10.0 | – | `under 10` |
| us | `purses under 15 dollars for women` | < | – | 15.0 | USD | `under 15 dollars` |

Expressions rejected by a guard:

| locale | query | reason |
|---|---|---|
| es | `protector pantalla mi max 2 xiaomi` | price:rejected:weak_operator_without_currency:max 2 |

## 10. Example structured outputs (validation queries)

| locale | original | retrieval query (primary) | corrected variant | brand(s) | category | price | attributes | corrections |
|---|---|---|---|---|---|---|---|---|
| es | `abrigo azul marino mujer invierno rebajas` | `abrigo azul marino mujer invierno rebajas` | – | (none) | – | – | colour=azul marino | (none) |
| es | `carcasa apple watch 44mm serie 4` | `carcasa apple watch 44mm serie 4` | – | Apple (product) | – | – | (none) | (none) |
| es | `funda ipad air` | `funda ipad air` | – | (none) | – | – | (none) | (none) |
| es | `hand lettering` | `hand lettering` | – | (none) | – | – | (none) | (none) |
| es | `hp ips` | `hp ips` | – | HP (product) | – | – | (none) | (none) |
| es | `zapatilla adidas niño` | `zapatilla adidas niño` | – | adidas (product) | – | – | (none) | (none) |
| jp | `galaxy note3 バッテリー` | `galaxy note3 バッテリー` | – | (none) | – | – | model_identifier=galaxy note3 | (none) |
| jp | `i7 16gb ノート` | `i7 16gb ノート` | – | (none) | – | – | capacity=16gb | (none) |
| jp | `leeko` | `leeko` | – | Leeko (product) | – | – | (none) | (none) |
| jp | `リュック 40l` | `リュック 40l` | – | (none) | – | – | (none) | (none) |
| jp | `咲-saki-` | `咲-saki-` | – | サキ(Saki) (product) | – | – | (none) | (none) |
| jp | `肘 なし そふぁーカバー` | `肘 なし そふぁーカバー` | – | (none) | – | – | (none) | (none) |
| us | `3d chess set star trek` | `3d chess set star trek` | – | Star Trek (product) | – | – | (none) | (none) |
| us | `3x5 flags` | `3x5 flags` | – | (none) | – | – | model_identifier=3x5 | (none) |
| us | `baxter of california` | `baxter of california` | – | Baxter of California (product) | – | – | (none) | (none) |
| us | `cubcoats` | `cubcoats` | – | Cubcoats (product) | – | – | (none) | (none) |
| us | `dog food bowls with stand` | `dog food bowls with stand` | – | (none) | Stands | – | (none) | (none) |
| us | `low profileadjustable bed frame` | `low profileadjustable bed frame` | – | (none) | – | – | (none) | (none) |

## 11. Runtime

| measure | value |
|---|---|
| vocabulary load (cached) | 1.03 s |
| validation queries processed | 9,967 in 2.93 s |
| mean time per query | 0.294 ms |
| process peak memory | 1101 MiB (includes evaluation data loading) |

## 12. Known limitations

* **Colour words inside names** are suppressed only for configured fixed expressions (`black panther`, `white noise`, `blue yeti`, ...) and inside matched brand names; unlisted names containing colour words still yield a colour.
* **Category phrases are not query-validated**; a single-word category used as a modifier (`memory foam pillow`) is now down-weighted, but a single word in head position is still trusted (`nintendo switch` → *Switches*, strict xfail). Category is a soft ranking hint (`hints`), never a filter.
* **Categories exist only for US/English Electronics**: es/jp queries and non-electronics US queries get no category by design.
* **Typo correction** is enabled for US/English only. It cannot fix misspellings that are themselves frequent in product titles (`wireles`, `jewlery` are protected as known words), sometimes corrects into a frequent misspelling (`vaccumm`→`vaccum`), into a different real word (`havic`→`mavic`), or over-corrects a rare correct brand spelling (`thorlo`→`thorlos`); the confidence margin and misspelled-target checks now abstain on ambiguous cases (`adress`, `gater`, `vaccumm`, `havic`), but single-candidate errors on rare proper names remain (`saltana`→`santana`, `chuckie`→`chuckit`, `loxon`→`loxton`). There is no general dictionary; the vocabulary is the catalogue.
* **Japanese has no word segmentation**: brands and colours match only whole kana/kanji runs (`ソニー` matches, `ソニーテレビ` does not). A dictionary-based prefix split was measured on training queries and rejected as unreliable (see [`phase2_review_corrections.md`](phase2_review_corrections.md)). Latin-script tokens inside Japanese text are handled.
* **Brand surfaces inside longer names**: `blue yeti microphone` yields the brand YETI (the cooler brand); the colour is correctly suppressed.
* **Brand roles**: "samsung galaxy s21 case" yields Samsung as the *product* brand; only explicit cues (`for`, `compatible with`, `para`, `用`) mark compatibility.
* **RAM vs storage** without a cue is decided by a value threshold (≥ 64 GB → storage); smaller values stay `capacity` (ambiguous) instead of guessing.
* **Price**: bare numbers are accepted only with an operator and pass unit/age guards; currency is never inferred from the locale; `$` is mapped to USD.
* **Silver labels** are weak: Exact products reflect what annotators accepted, not the user's stated intent.
