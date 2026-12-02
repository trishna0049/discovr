# Phase 2 — subjective review of real typo corrections

**Reviewer: Claude (the AI assistant that built Phase 2), 2026-12-02. This is a
subjective review by an AI model, not a human annotation.** Labels are judgement calls
about the most likely intended word; please have a person spot-check them.

**Data:** US *validation* queries (the development set). The official test split was not
used. **Labels:** ✓ correct · ✗ wrong · ? uncertain.

## A. Fresh sample under the final rules (primary result)

The 40 queries in `review.corrected_query_sample` of `evaluation_results.json`: a seeded
(seed 42) random sample of US validation queries with at least one *applied* correction
(174 applied corrections in the final run). Rows marked † were also in the earlier sample
(part B).

| # | query | correction | label | note |
|---|---|---|---|---|
| 1 | `08 silverado headloght bulb` † | headloght → headlight | ✓ | |
| 2 | `aethetic rings` † | aethetic → aesthetic | ✓ | |
| 3 | `aladdin loxon mantle` † | loxon → loxton | ✗ | "Lox-On" mantle |
| 4 | `anaversary gift for her` | anaversary → anniversary | ✓ | |
| 5 | `breastfeedinf shirts` | breastfeedinf → breastfeeding | ✓ | |
| 6 | `bts atickers` † | atickers → stickers | ✓ | |
| 7 | `buddah statute` | buddah → buddha; statute → statue | ✓ | |
| 8 | `carabine` | carabine → carabiner | ✓ | |
| 9 | `catherdral veil` | catherdral → cathedral | ✓ | |
| 10 | `coble, colleen` | coble → cable | ✗ | author name (Colleen Coble) |
| 11 | `cottenlle toilet paper` | cottenlle → cottonelle | ✓ | |
| 12 | `crystal bracelet bkack quartz` | bkack → black | ✓ | |
| 13 | `ecovac` † | ecovac → ecovacs | ✓ | |
| 14 | `everthing an argument reading 8th edition` | everthing → everything | ✓ | |
| 15 | `exteranl dvd case` | exteranl → external | ✓ | |
| 16 | `eye showdow palettes` | showdow → showdown | ✗ | "eye shadow" intended |
| 17 | `fathes` | fathes → fathers | ? | intent unclear |
| 18 | `ford ranger tailgate emblem adheisive` † | adheisive → adhesive | ✓ | |
| 19 | `grinking glasses` | grinking → drinking | ✓ | |
| 20 | `halo mythus book` | mythus → myths | ✗ | "Halo: Mythos" intended |
| 21 | `large candel` | candel → candle | ✓ | |
| 22 | `laudry room sign` | laudry → laundry | ✓ | |
| 23 | `laundrey sorter` | laundrey → laundry | ✓ | |
| 24 | `lionel rackng 1:24` | rackng → racing | ✓ | Lionel Racing diecast |
| 25 | `mocus relief` | mocus → focus | ✗ | "mucus relief" intended |
| 26 | `plain beenie` | beenie → beanie | ✓ | |
| 27 | `plantar fasciatis brace` | fasciatis → fasciitis | ✓ | |
| 28 | `posturpedic king mattresses` | posturpedic → posturepedic | ✓ | |
| 29 | `sanrio pirse` | pirse → purse | ✓ | |
| 30 | `small cancvas` | cancvas → canvas | ✓ | |
| 31 | `staium chairs` † | staium → stadium | ✓ | |
| 32 | `steevia` † | steevia → stevia | ✓ | |
| 33 | `thredripper` | thredripper → threadripper | ✓ | |
| 34 | `twitting jigs` | twitting → twisting | ✗ | "twitching jigs" intended |
| 35 | `underpents gril` | underpents → underpants | ✓ | |
| 36 | `vakentines decor` | vakentines → valentines | ✓ | |
| 37 | `wakboard life jacket` † | wakboard → wakeboard | ✓ | |
| 38 | `wax stris` | stris → strips | ✓ | |
| 39 | `youga suit` † | youga → yoga | ✓ | |
| 40 | `“patho made incredibly easy”` | patho → patio | ✗ | "Pathophysiology Made Incredibly Easy" |

**Result A:** 32 correct (80.0%), 7 wrong (17.5%), 1 uncertain (2.5%).

## B. The earlier sample re-run under the final rules

The 40 corrections reviewed before the review corrections (82.5% ✓ / 15% ✗ / 2.5% ?),
re-processed once with the final rules; labels are unchanged from that earlier review.

| earlier label | still applied | now abstained |
|---|---|---|
| ✓ (33) | 32 | 1 (`srting` → best candidate was `sorting`) |
| ✗ (6) | 3 (`loxon`, `chuckie`, `thorlo`) | 3 (`havic`, `vaccumm`, `trainnimg`) |
| ? (1) | 0 | 1 (`blacknight`) |

Among the 35 still-applied corrections, 32 are correct (91.4%). **This sample informed the
review corrections, so B is not an independent measurement; A is the primary result.**

## Interpretation

* The new confidence-margin and misspelled-target checks abstain on *ambiguous* cases
  (`adress`, `gater`, `vaccumm`, `havic`); all such proposals are kept in
  `processing_metadata.typo_proposals` and never change `retrieval_query`.
* On a fresh sample the share of correct applied corrections (80%) is not measurably
  different from before (82.5%); with n = 40 the uncertainty is roughly ±12 points.
* The dominant remaining error is a rare word or proper name whose only close catalogue
  word is unrelated (`coble`→`cable`, `mocus`→`focus`, `patho`→`patio`). No margin rule can
  detect this, because there is no competing candidate.

**Price intents:** all validation-query price intents listed in section 9 of the evaluation
report were checked and are correct readings of the query.
