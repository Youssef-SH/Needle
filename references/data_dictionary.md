# Data dictionary

## Raw and prepared fields

The primary BankSim CSV has ten fields. Preparation removes two constant ZIP fields and normalizes surrounding string quotes.

| Field | Meaning | Prepared type | Details |
|---|---|---|---|
| `step` | Simulation step | int64 | 0–179; physical unit and within-step order are unknown; excluded from model predictors |
| `customer` | Synthetic customer ID | string | Prefix `C` |
| `age` | Age category | string | Codes 0–6 and U; boundaries and U meaning are unknown |
| `gender` | Gender category | string | Codes E/F/M/U; exact mappings are unknown |
| `zipcodeOri` | Origin ZIP | removed | Constant 28007 |
| `merchant` | Synthetic merchant ID | string | Prefix `M` |
| `zipMerchant` | Merchant ZIP | removed | Constant 28007 |
| `category` | Transaction category | string | Original `es_...` labels |
| `amount` | Transaction amount | float64 | Currency unknown; zero and extreme amounts retained |
| `fraud` | Synthetic fraud label | int8 | 0 legitimate, 1 fraudulent; target only |

Special codes including U and E remain categories, not missing values.

## Network fields

`bsNET140513_032310.csv` is a redundant row-wise projection of the primary file.

| Network field | Observed type | Primary field |
|---|---|---|
| `Source` | string | `customer` |
| `Target` | string | `merchant` |
| `Weight` | float64 | `amount` |
| `typeTrans` | string | `category` |
| `fraud` | int64 | `fraud` |

## Historical features

For a row at step t, history contains only rows at steps strictly less than t. All rows for the same entity in one step share a history. No fraud labels enter any calculation. Windows include the lower bound and exclude t; units are simulation steps.

| Feature | Definition | Purpose |
|---|---|---|
| `customer_prior_tx_count` | Customer transactions before t | History depth |
| `merchant_prior_tx_count` | Merchant transactions before t | Merchant activity |
| `customer_merchant_prior_tx_count` | Pair transactions before t | Prior relationship activity |
| `customer_prior_mean_amount` | Mean customer amount before t | Spending level |
| `customer_prior_std_amount` | Sample standard deviation of customer amounts before t, denominator n − 1 | Spending dispersion |
| `amount_to_customer_prior_mean` | Current amount / historical customer mean, when mean > 0 | Relative amount deviation |
| `amount_customer_prior_zscore` | (Current amount − historical customer mean) / historical sample SD, when SD > 0 | Standardized amount deviation |
| `customer_count_last_5` | Customer transaction count in [t − 5, t) | Recent activity |
| `customer_spend_last_5` | Customer amount sum in [t − 5, t) | Recent spending |
| `customer_count_last_20` | Customer transaction count in [t − 20, t) | Longer-window activity |
| `customer_spend_last_20` | Customer amount sum in [t − 20, t) | Longer-window spending |
| `customer_steps_since_previous` | t minus the customer's latest earlier step | Customer recency |
| `pair_steps_since_previous` | t minus the pair's latest earlier step | Relationship recency |
| `merchant_prior_mean_amount` | Mean merchant amount before t | Merchant amount context |

Counts are `int64`; the remaining historical fields are floating point. Empty histories produce zero counts and sums. Means without history, sample SD with fewer than two observations, and recencies without a predecessor remain missing. Ratios with zero mean and z-scores with zero dispersion are missing. No infinite values are allowed.

The prepared table has eight columns; count enrichment adds three; full enrichment adds fourteen, giving 22 columns. Histories continue across partition boundaries using earlier observed transactions, never their labels. Model inputs are explicitly selected by E1–E5 in the [protocol](../docs/ml/protocol.md#feature-comparison).
