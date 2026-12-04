# Data audit

Findings from profiling the raw Digikala products and reviews, and the decision each one led to. Counts are from the project's own queries over the pinned dataset revision.

## Dataset

- 1,283,496 product rows (12 columns) and 6,156,289 review rows (15 columns), joined on product id with no orphan reviews.
- Six verticals: clothing (the dataset labels it `clothe`), books and stationery, beauty, toys and kids, rural goods, travel. There is no electronics.
- Reviews are Persian and carry Jalali dates.

## Findings and decisions

| # | Finding | Evidence | Decision |
|---|---|---|---|
| 1 | Missing values are stored as the text `nan` | 46.5% of review titles, 88.5% of pros, 93.3% of cons, 14.5% of recommendation labels | Read every column as text, convert to NULL during cleaning |
| 2 | Duplicate product rows | 323,129 exact copies (25.2%); 11,785 ids still appear with differing rows, mostly price and seller | Exact dedup gives an offers table (960,367 rows); one canonical row per id (948,352) |
| 3 | Duplicate reviews | 1,318 exact copies; 1,911 ids with conflicting copies, mostly differing like counts | Keep the copy with the most likes |
| 4 | A zero rating means unrated | About 62% of product rows have rating 0 with count 0; 8.6% of reviews have rate 0.0, and about 85% of the labeled ones are `recommended` | Zeros become NULL |
| 5 | Class imbalance | Labeled reviews split about 79% / 11% / 10% (recommended / no_idea / not_recommended) | Use macro-F1; always predicting the majority class scores about 0.29 |
| 6 | Rating and label are strongly linked | Among labeled one-star reviews, 88% are `not_recommended`; among five-star, 99% are `recommended`; about 62% of `no_idea` rows have exactly 3.0 | Main classifier is text-only; a rating ablation is planned to measure what text alone misses |
| 7 | Short, repeated review text | Median body is 29 characters; 10.9% are under 10; 37.5% share their exact body with another review; labeled rows whose body appears 50+ times are 89.6% `recommended` against 79.1% overall | Product-grouped split; remove validation/test texts from training; cap repeated training texts at 5; report macro-F1 on unique-text test rows |
| 8 | Pros and cons are serialized lists, with "none" placeholders | Lists plus a few dicts; the 13 most frequent "none" variants alone cover about 110,000 of 411,862 cons fields | Parse; drop placeholders and praise listed as cons; about 114,000 reviews lost their cons field |
| 9 | Jalali dates | All reviews parse; 86% are from years 1400 to 1402 | Parse into year, month, day |
| 10 | Fractional ratings | 3.7% of reviews overall, falling from 55% in 1395 to 0.02% in 1402 | Keep as floats; the cause is not confirmed |
| 11 | Limited review coverage | 331,599 of 948,352 products have any review; 147,739 have at least 5; the maximum per product is exactly 400, which may be a scraping cap | Popularity comes from the product table's rating count; the index sample requires at least 5 informative reviews per product |
| 12 | Extreme prices are real | Hand-woven carpets and luxury watches reach billions | Keep them; price rules use the percentile within a category |

## Open questions

- **Price unit.** The price column is stored as `price_rial` in the data layer, but the unit (rial or toman) is not verified. Price rules use within-category percentiles and a unitless ratio, so they do not depend on it. The name will be fixed once the unit is confirmed.
- **Why ratings are fractional** in earlier years is a hypothesis only.
- **Whether 400 reviews per product** is a scraping cap is a hypothesis only.
- **Missing category.** 16.4% of the raw product rows have no second-level category, which excludes those products from category-based evaluation items.
