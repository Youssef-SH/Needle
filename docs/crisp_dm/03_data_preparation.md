# Data Preparation

## Cleaning and transformation

Preparation uses the complete primary transaction table.

| Decision | Reason |
|---|---|
| Remove one balanced pair of surrounding single quotes | Serialization wrappers in seven string fields |
| Drop `zipcodeOri` and `zipMerchant` after checking constancy | Neither field varies |
| Retain customer and merchant IDs | Required for historical features and identifier comparisons |
| Keep category codes as strings | Avoid assigning undocumented meanings |
| Use `int64` for `step`, `float64` for `amount`, and `int8` for `fraud` | Explicit numeric types |
| Retain zero and extreme amounts | No evidence that they are invalid |
| Apply no row deletion or raw-value imputation | No missing cells or exact duplicates in the primary table |

[`prepare_transactions`](../../src/needle/data.py) validates schema, categorical levels, identifiers and numeric ranges before returning 594,643 rows and eight columns: `step`, `customer`, `age`, `gender`, `merchant`, `category`, `amount`, `fraud`. It preserves row order, all 7,200 fraud labels and the raw input. Invalid inputs raise errors instead of silently dropping or repairing rows.

Amounts remain unscaled and categories unencoded at this stage. Model-specific preprocessing is fitted only on training data, as described in the [protocol](../ml/protocol.md).

## Integration

The network CSV is an exact projection of five primary-table fields, adds no information, and lacks a unique transaction key and `step`. It has 4,028 exact duplicates. Joining on its five values would create 602,747 rows instead of 594,643. The raw network file is retained for provenance but is not merged into the analytical table.

## Enrichment

`enrich_transactions` adds customer, merchant and customer-merchant transaction counts, producing eleven columns. [`build_features`](../../src/needle/features.py) adds historical means and dispersion, amount deviations, recent counts and spending, and recency. The modeling frame contains 22 columns: eight prepared fields and fourteen historical features. The [data dictionary](../../references/data_dictionary.md#historical-features) is the authoritative definition of all fourteen.

Every historical aggregation uses `step < current_step`. Same-step transactions do not count one another, and labels never enter history. Unsorted input and duplicate index labels are supported; input values and row order are preserved. Empty histories have zero counts and sums. Undefined statistics remain missing until model preprocessing.

The [preparation notebook](../../notebooks/03_data_preparation.ipynb) demonstrates cleaning and count enrichment. The [modeling notebook](../../notebooks/04_modeling.ipynb) describes the full feature set. [Unit tests](../../tests/test_data.py) cover preparation and count boundaries; [modeling tests](../../tests/test_modeling.py) check all historical formulas and preprocessing. Full-data and model validations compare the real dataset against independent calculations.
