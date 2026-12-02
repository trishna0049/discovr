# DISCovr — Raw data profile (Phase 1)

Generated 2026-12-02T07:59:49+00:00 by `scripts/profile_raw_data.py` (runtime 134.8 s, peak memory 997.0 MiB). All figures are computed from the raw files; nothing is assumed.

## 1. Amazon ESCI — examples

`shopping_queries_dataset_examples.parquet` — 48.91 MiB, 2,621,288 rows × 10 columns, 1 row group(s).

| column | type | nulls | nulls % | empty str/list | missing total % |
|---|---|---|---|---|---|
| example_id | int64 | 0 | 0 | - | 0 |
| query | string | 0 | 0 | 0 | 0 |
| query_id | int64 | 0 | 0 | - | 0 |
| product_id | string | 0 | 0 | 0 | 0 |
| product_locale | string | 0 | 0 | 0 | 0 |
| esci_label | string | 0 | 0 | 0 | 0 |
| small_version | int64 | 0 | 0 | - | 0 |
| large_version | int64 | 0 | 0 | - | 0 |
| split | string | 0 | 0 | 0 | 0 |
| __index_level_0__ | int64 | 0 | 0 | - | 0 |

- `__index_level_0__` equals the row position: **True** (pandas index artefact; dropped).

**Uniqueness and duplicates**

| metric | value |
|---|---|
| query_ids | 130,652 |
| query_strings | 130,193 |
| product_ids | 1,802,772 |
| product_locale_pairs | 1,814,883 |
| exact_duplicate_rows_excluding_index_column | 0 |
| duplicate_example_id | 0 |
| duplicate_query_product_pairs | 0 |

**Value counts**

| column | value | rows |
|---|---|---|
| product_locale | es | 356,410 |
| product_locale | jp | 446,053 |
| product_locale | us | 1,818,825 |
| esci_label | C | 75,652 |
| esci_label | E | 1,708,158 |
| esci_label | I | 263,165 |
| esci_label | S | 574,313 |
| split | test | 638,016 |
| split | train | 1,983,272 |
| small_version | 0 | 1,503,277 |
| small_version | 1 | 1,118,011 |
| large_version | 1 | 2,621,288 |

**Relevance-label distribution (rows)**

| subset | E | S | C | I |
|---|---|---|---|---|
| overall | 1,708,158 (65.1648%) | 574,313 (21.9096%) | 75,652 (2.8861%) | 263,165 (10.0395%) |
| split=test | 393,363 (61.6541%) | 153,357 (24.0365%) | 20,856 (3.2689%) | 70,440 (11.0405%) |
| split=train | 1,314,795 (66.2942%) | 420,956 (21.2253%) | 54,796 (2.7629%) | 192,725 (9.7175%) |
| locale=es | 202,066 (56.6948%) | 89,059 (24.9878%) | 20,503 (5.7526%) | 44,782 (12.5647%) |
| locale=jp | 258,534 (57.9604%) | 115,941 (25.9927%) | 15,100 (3.3852%) | 56,478 (12.6617%) |
| locale=us | 1,247,558 (68.5914%) | 369,313 (20.305%) | 40,049 (2.2019%) | 161,905 (8.9016%) |
| small_version=1 | 489,499 (43.783%) | 383,504 (34.3023%) | 57,582 (5.1504%) | 187,426 (16.7642%) |

**Queries by locale and official split**

| locale/split | queries |
|---|---|
| es/test | 3,844 |
| es/train | 11,336 |
| jp/test | 4,667 |
| jp/train | 13,460 |
| us/test | 22,458 |
| us/train | 74,887 |

**Examples per query**

| metric | count | mean | p1 | p5 | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|---|---|
| examples/query | 130,652 | 20.0631 | 11 | 15 | 16 | 40 | 48 | 198 |

**Anomalies**

| check | result |
|---|---|
| query_ids_in_both_official_splits | [79706] |
| query_ids_with_mixed_small_version | [694, 26525, 46791, 79706, 91973, 98413, 114163, 114203] |
| queries_with_untrimmed_or_repeated_whitespace | 57 |
| queries_with_replacement_char | 1 |

Small version: 1,118,011 rows; 48,300 queries have at least one small-version row. Filter rule: rows where small_version == 1 (row-level flag).

### Query sources CSV

`shopping_queries_dataset_sources.csv` — 1.60 MiB, 130,652 rows; columns `query_id` (int64), `source` (str).

| metric | value |
|---|---|
| source=other | 113,656 |
| source=negations | 6,964 |
| source=parse_pattern | 6,083 |
| source=behavioral | 3,780 |
| source=nlqec | 169 |
| missing query_id | 0 |
| missing source | 0 |
| duplicate query_id | 0 |
| example query_ids missing from sources | 0 |
| source query_ids missing from examples | 0 |

## 2. Amazon ESCI — products

`shopping_queries_dataset_products.parquet` — 1.03 GiB, 1,814,924 rows × 7 columns, 1 row group(s) (streamed in batches).

| column | type | nulls | nulls % | empty str/list | missing total % |
|---|---|---|---|---|---|
| product_id | string | 0 | 0 | 0 | 0 |
| product_title | string | 0 | 0 | 0 | 0 |
| product_description | string | 877,799 | 48.3656 | 6 | 48.3659 |
| product_bullet_point | string | 304,116 | 16.7564 | 4 | 16.7566 |
| product_brand | string | 142,756 | 7.8657 | 0 | 7.8657 |
| product_color | string | 691,001 | 38.0733 | 19 | 38.0743 |
| product_locale | string | 0 | 0 | 0 | 0 |

| metric | value |
|---|---|
| locale=es | 260,011 |
| locale=jp | 339,059 |
| locale=us | 1,215,854 |
| product_ids | 1,802,772 |
| product_locale_pairs | 1,814,924 |
| exact_duplicate_rows | 0 |
| duplicate_product_locale_keys | 0 |
| product_ids_listed_in_multiple_locales | 11,567 |
| rows_sharing_identical_title_within_locale | 55,400 |
| products_not_referenced_by_examples | 41 |
| example_keys_missing_from_products | 0 |

**Text length (characters)**

| column | non-null | mean | p1 | p5 | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|---|---|
| product_title | 1,814,924 | 98.9796 | 11 | 25 | 89 | 194 | 200 | 400 |
| product_description | 937,125 | 779.3235 | 9 | 47 | 650 | 1,886 | 1,995 | 8,640 |
| product_bullet_point | 1,510,808 | 610.0014 | 13 | 45 | 485 | 1,578 | 2,099 | 2,503 |

**Markup and encoding issues (rows affected)**

| column | HTML tags | HTML entities | U+FFFD replacement char |
|---|---|---|---|
| product_title | 144 | 1,346 | 85 |
| product_description | 535,595 | 4,439 | 482 |
| product_bullet_point | 11,185 | 10,222 | 308 |
| product_brand | 2 | 100 | 5 |

**Brand** — 305,018 distinct values (excluding placeholders); 10,497 rows hold a placeholder brand.

| locale | missing brand | missing % |
|---|---|---|
| es | 12,020 | 4.6229 |
| jp | 58,401 | 17.2244 |
| us | 72,335 | 5.9493 |

Placeholder values found:

| value | count | % of rows |
|---|---|---|
| ノーブランド品 | 5,415 | 0.2984 |
| Generic | 2,028 | 0.1117 |
| Unknown | 1,850 | 0.1019 |
| Desconocido | 684 | 0.0377 |
| 不明 | 200 | 0.011 |
| ノーブランド | 88 | 0.0048 |
| Genérico | 41 | 0.0023 |
| Unbranded | 38 | 0.0021 |
| None | 37 | 0.002 |
| Generico | 31 | 0.0017 |
| NO BRAND | 30 | 0.0017 |
| generic | 21 | 0.0012 |
| Sin marca | 9 | 0.0005 |
| Na | 8 | 0.0004 |
| - | 3 | 0.0002 |
| N/Ａ | 3 | 0.0002 |
| no brand | 2 | 0.0001 |
| . | 2 | 0.0001 |
| na | 2 | 0.0001 |
| NONE | 1 | 0.0001 |
| No Brand | 1 | 0.0001 |
| N／A | 1 | 0.0001 |
| ﾉｰﾌﾞﾗﾝﾄﾞ | 1 | 0.0001 |
| UNKNOWN | 1 | 0.0001 |

Top brands (all locales, placeholders excluded):

| brand | count | % of rows |
|---|---|---|
| Nike | 6,160 | 0.3394 |
| adidas | 5,842 | 0.3219 |
| Amazon Essentials | 4,657 | 0.2566 |
| Under Armour | 3,431 | 0.189 |
| Amazon Basics | 3,430 | 0.189 |
| Disney | 3,417 | 0.1883 |
| Hanes | 2,785 | 0.1534 |
| Skechers | 2,617 | 0.1442 |
| Columbia | 2,144 | 0.1181 |
| LEGO | 2,052 | 0.1131 |
| HP | 2,050 | 0.113 |
| Apple | 2,009 | 0.1107 |
| Calvin Klein | 1,997 | 0.11 |
| PUMA | 1,949 | 0.1074 |
| Levi's | 1,941 | 0.1069 |
| Champion | 1,857 | 0.1023 |
| Rubie's | 1,777 | 0.0979 |
| パナソニック(Panasonic) | 1,767 | 0.0974 |
| Sony | 1,715 | 0.0945 |
| New Balance | 1,680 | 0.0926 |
| Carhartt | 1,649 | 0.0909 |
| Funko | 1,647 | 0.0907 |
| Independently Published | 1,526 | 0.0841 |
| Tommy Hilfiger | 1,523 | 0.0839 |
| SAMSUNG | 1,486 | 0.0819 |

- Category: not present: the ESCI products schema has no category column.
- Price: not present: the ESCI products schema has no price column.

## 3. Amazon Reviews 2023 — Electronics metadata

10 shards, 1.82 GiB, 1,610,012 rows × 16 top-level columns (21 physical Parquet leaf columns, because `images` and `videos` are structs). Schemas identical across shards: **True**.

| shard | size | rows | row groups |
|---|---|---|---|
| full-00000-of-00010.parquet | 209.73 MiB | 161,002 | 162 |
| full-00001-of-00010.parquet | 204.18 MiB | 161,002 | 162 |
| full-00002-of-00010.parquet | 200.03 MiB | 161,001 | 162 |
| full-00003-of-00010.parquet | 196.99 MiB | 161,001 | 162 |
| full-00004-of-00010.parquet | 192.93 MiB | 161,001 | 162 |
| full-00005-of-00010.parquet | 183.99 MiB | 161,001 | 162 |
| full-00006-of-00010.parquet | 182.88 MiB | 161,001 | 162 |
| full-00007-of-00010.parquet | 174.94 MiB | 161,001 | 162 |
| full-00008-of-00010.parquet | 162.41 MiB | 161,001 | 162 |
| full-00009-of-00010.parquet | 156.36 MiB | 161,001 | 162 |

| column | type | nulls | nulls % | empty str/list | missing total % |
|---|---|---|---|---|---|
| main_category | string | 106,334 | 6.6045 | 0 | 6.6045 |
| title | string | 0 | 0 | 94 | 0.0058 |
| average_rating | double | 0 | 0 | - | 0 |
| rating_number | int64 | 0 | 0 | - | 0 |
| features | list<element: string> | 0 | 0 | 423,041 | 26.2756 |
| description | list<element: string> | 0 | 0 | 682,748 | 42.4064 |
| price | string | 0 | 0 | 0 | 0 |
| images | struct<hi_res: list<element: string>, large: list<element: string>, thumb: list<element: string>, variant: list<element: string>> | 0 | 0 | - | 0 |
| videos | struct<title: list<element: string>, url: list<element: string>, user_id: list<element: string>> | 0 | 0 | - | 0 |
| store | string | 9,520 | 0.5913 | 2 | 0.5914 |
| categories | list<element: string> | 0 | 0 | 128,442 | 7.9777 |
| details | string | 0 | 0 | 0 | 0 |
| parent_asin | string | 0 | 0 | 0 | 0 |
| bought_together | string | 1,610,012 | 100 | 0 | 100 |
| subtitle | string | 1,609,161 | 99.9471 | 0 | 99.9471 |
| author | string | 1,609,536 | 99.9704 | 0 | 99.9704 |

| metric | value |
|---|---|
| distinct parent_asin | 1,610,012 |
| duplicate_parent_asin | 0 |
| exact_duplicate_rows | 0 (implied: parent_asin is unique, so no two rows can be identical) |
| rows_sharing_identical_title | 97,225 |
| parent_asin length=10 | 1,610,012 |
| parent_asin starting with B0 | 1,608,281 |
| rows with no large images | 369 |

**Price** (raw column is a string)

| status | rows | % |
|---|---|---|
| valid | 526,439 | 32.6978 |
| missing | 1,083,247 | 67.2819 |
| placeholder | 266 | 0.0165 |
| lower_bound_only | 50 | 0.0031 |
| non_positive | 10 | 0.0006 |
| unparseable | 0 | 0 |

| metric | count | mean | p1 | p5 | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|---|---|
| valid price (USD) | 526,439 | 96.4595 | 4.49 | 6.95 | 22.9 | 399.95 | 1,290.9962 | 44,630 |

Valid prices > 1,000: 7,490; > 10,000: 45. Ten highest: 44,630, 30,999, 26,888, 24,996.99, 24,995, 23,390.12, 21,111.35, 19,974, 19,458.93, 17,999.99.

Non-numeric raw price values (most common):

| raw price | count | % of rows |
|---|---|---|
| from 4.95 | 2 | 0.0001 |
| from 19.95 | 2 | 0.0001 |
| from 9.95 | 2 | 0.0001 |
| from 32.95 | 1 | 0.0001 |
| from 29.29 | 1 | 0.0001 |
| from 16.20 | 1 | 0.0001 |
| from 44.84 | 1 | 0.0001 |
| from 55.95 | 1 | 0.0001 |
| from 16.59 | 1 | 0.0001 |
| from 43.00 | 1 | 0.0001 |
| from 21.97 | 1 | 0.0001 |
| from 135.51 | 1 | 0.0001 |
| from 29.99 | 1 | 0.0001 |
| from 13.29 | 1 | 0.0001 |
| from 55.99 | 1 | 0.0001 |

**Ratings**

| metric | count | mean | p1 | p5 | p50 | p95 | p99 | max |
|---|---|---|---|---|---|---|---|---|
| average_rating | 1,610,012 | 4.0085 | 1 | 2.5 | 4.2 | 5 | 5 | 5 |
| rating_number | 1,610,012 | 180.4833 | 1 | 1 | 12 | 485 | 2,633 | 1,034,896 |

average_rating outside [1, 5]: 0; rating_number = 0: 0; negative: 0.

**Brand** — rule: details.Brand if present, else store.

| metric | value |
|---|---|
| source=store | 446,656 |
| source=details.Brand | 1,153,897 |
| source=None | 9,459 |
| details.Brand vs store: agree | 1,110,814 |
| details.Brand vs store: disagree | 43,020 |
| details JSON parse errors | 0 |
| placeholder rows | 16,840 |
| distinct brands | 147,081 |

| brand | count | % of rows |
|---|---|---|
| HP | 21,058 | 1.3079 |
| Sony | 14,856 | 0.9227 |
| SAMSUNG | 12,784 | 0.794 |
| Dell | 10,971 | 0.6814 |
| Lenovo | 10,372 | 0.6442 |
| ASUS | 7,527 | 0.4675 |
| Neewer | 6,748 | 0.4191 |
| Canon | 5,586 | 0.347 |
| Fintie | 5,363 | 0.3331 |
| UPBRIGHT | 4,574 | 0.2841 |
| Panasonic | 4,195 | 0.2606 |
| Garmin | 4,028 | 0.2502 |
| Apple | 3,991 | 0.2479 |
| Kastar | 3,685 | 0.2289 |
| Nikon | 3,483 | 0.2163 |
| LG | 3,462 | 0.215 |
| Belkin | 3,360 | 0.2087 |
| Acer | 3,248 | 0.2017 |
| uxcell | 3,150 | 0.1957 |
| Synergy Digital | 3,132 | 0.1945 |
| HQRP | 3,074 | 0.1909 |
| MSI | 3,029 | 0.1881 |
| Logitech | 3,028 | 0.1881 |
| Monoprice | 2,966 | 0.1842 |
| Intel | 2,950 | 0.1832 |

**Category** — 43 distinct `main_category` values; 1,124 distinct leaf categories.

| main_category | count | % of rows |
|---|---|---|
| Computers | 418,868 | 26.0165 |
| All Electronics | 376,435 | 23.3809 |
| Camera & Photo | 223,690 | 13.8937 |
| Cell Phones & Accessories | 138,237 | 8.5861 |
| Home Audio & Theater | 106,516 | 6.6159 |
| <null> | 106,334 | 6.6045 |
| Industrial & Scientific | 50,555 | 3.14 |
| Car Electronics | 27,332 | 1.6976 |
| Tools & Home Improvement | 24,042 | 1.4933 |
| Amazon Home | 21,299 | 1.3229 |
| Office Products | 21,250 | 1.3199 |
| AMAZON FASHION | 18,391 | 1.1423 |
| Sports & Outdoors | 14,581 | 0.9056 |
| Automotive | 13,956 | 0.8668 |
| GPS & Navigation | 9,339 | 0.5801 |
| Amazon Devices | 8,484 | 0.527 |
| Portable Audio & Accessories | 8,050 | 0.5 |
| Musical Instruments | 6,668 | 0.4142 |
| Toys & Games | 3,944 | 0.245 |
| Health & Personal Care | 3,073 | 0.1909 |
| All Beauty | 1,848 | 0.1148 |
| Arts, Crafts & Sewing | 1,496 | 0.0929 |
| Apple Products | 1,078 | 0.067 |
| Video Games | 1,042 | 0.0647 |
| Books | 994 | 0.0617 |
| Baby | 797 | 0.0495 |
| Pet Supplies | 415 | 0.0258 |
| Software | 388 | 0.0241 |
| Amazon Fire TV | 248 | 0.0154 |
| Appliances | 236 | 0.0147 |

| categories depth | rows |
|---|---|
| 0 | 128,442 |
| 2 | 39,564 |
| 3 | 200,216 |
| 4 | 518,124 |
| 5 | 581,834 |
| 6 | 133,297 |
| 7 | 8,535 |

Top second-level categories:

| category level 2 | count | % of rows |
|---|---|---|
| Computers & Accessories | 647,666 | 40.2274 |
| Camera & Photo | 252,668 | 15.6935 |
| Television & Video | 113,956 | 7.078 |
| Headphones, Earbuds & Accessories | 101,853 | 6.3262 |
| Car & Vehicle Electronics | 69,006 | 4.2861 |
| Portable Audio & Video | 62,449 | 3.8788 |
| Home Audio | 62,214 | 3.8642 |
| Accessories & Supplies | 38,431 | 2.387 |
| Wearable Technology | 30,797 | 1.9128 |
| Power Accessories | 26,655 | 1.6556 |
| Security & Surveillance | 22,334 | 1.3872 |
| GPS, Finders & Accessories | 20,960 | 1.3019 |
| eBook Readers & Accessories | 8,874 | 0.5512 |
| Video Projectors | 5,903 | 0.3666 |
| Electronics Warranties | 5,736 | 0.3563 |
| Household Batteries, Chargers & Accessories | 4,573 | 0.284 |
| samsung_tradein | 1,628 | 0.1011 |
| Vehicle Electronics Accessories | 1,593 | 0.0989 |
| Amazon Device Accessories | 232 | 0.0144 |
| Service Plans | 229 | 0.0142 |
| 3P ASINs 1500 | 154 | 0.0096 |
| Adzinia CE Node | 153 | 0.0095 |
| Electronics & Wireless Outlet | 147 | 0.0091 |
| Bluetooth | 142 | 0.0088 |
| Canon | 138 | 0.0086 |
