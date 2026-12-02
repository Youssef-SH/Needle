# Data Understanding

## Initial Data Collection

BankSim was introduced by Edgar A. López-Rojas and Stefan Axelsson in [BankSim: A Bank Payments Simulator for Fraud Detection Research](https://www.diva-portal.org/smash/get/diva2%3A865409/FULLTEXT01.pdf), EMSS 2014, pp. 144–152. It generates synthetic transactions informed by aggregated Spanish-bank transaction data. Further background is available in the [original proceedings](https://www.msc-les.org/proceedings/emss/2014/EMSS2014.pdf) and the author's [2016 thesis, §4.1](https://bth.diva-portal.org/smash/get/diva2%3A955852/FULLTEXT06.pdf).

The files were downloaded from [Kaggle `ealaxi/banksim1`](https://www.kaggle.com/datasets/ealaxi/banksim1) using the Kaggle CLI, which reported the license as [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The exact original command and download date were not recorded. The README provides an acquisition command for reproducing the local layout.

| File in `data/raw/` | Role | Rows | SHA-256 |
|---|---|---:|---|
| `bs140513_032310.csv` | Primary transaction table | 594,643 | `e37006f76d993bfaec3a02d717b4f0bdc1ebfa5d36449e91fb7c07e225278377` |
| `bsNET140513_032310.csv` | Redundant network representation | 594,643 | `4c4d0eb4183d217c6a3ed77d601ff948fddadc9a9bcfa46798361fd0e6146b3b` |

Raw files remain unchanged and are Git-ignored.

## Description

The primary table has ten fields, 180 simulation steps, 4,112 customers, 50 merchants and 15 categories. There are 587,443 legitimate transactions and 7,200 fraud labels, a prevalence of 1.21%. The [data dictionary](../../references/data_dictionary.md) defines the fields and unresolved meanings. The [exploration notebook](../../notebooks/02_data_understanding.ipynb) contains the tables and seven figures.

The network table has five fields and is an exact row-wise projection: `Source = customer`, `Target = merchant`, `Weight = amount`, `typeTrans = category`, and `fraud = fraud`. It omits `step`, `age` and `gender` and contributes no additional attributes.

## Data quality

The primary table contains no missing cells or exact duplicate rows. Both ZIP fields contain only `'28007'`. All seven string columns have serialization quotes; removing the wrappers preserves cardinality. Amounts are finite and nonnegative, including 52 zeros. Steps are nonnegative integers.

The network projection contains 4,028 exact duplicates: transactions can become indistinguishable when step and demographic attributes are omitted. A join on the five shared values would produce 602,747 rows instead of 594,643. This many-to-many join would inflate the data and is not performed.

## Distributions

Amounts range from 0 to 8,329.96, with median 26.90 and mean 37.89. Legitimate and fraudulent medians are 26.610 and 319.175. Their ranges overlap: legitimate amounts reach 2,144.86, while fraudulent amounts start at 0.03. Differences persist within mixed categories: legitimate/fraudulent medians are 601.885/2,432.650 for travel, 78.735/311.420 for sports and toys, and 89.110/353.365 for health.

Transportation contains 505,119 transactions without fraud. Sports and toys has 1,982 frauds among 4,002 transactions, and health 1,696 among 16,133. Leisure and travel have high rates: 474/499 (94.99%) and 578/728 (79.40%). Rates must be read alongside counts.

Each step contains exactly 40 fraudulent transactions. Total volume ranges from 2,424 to 3,774, explaining the fraud-rate variation from 1.06% to 1.65%. Category shares and some within-category fraud rates change between steps 0–89 and 90–179.

Customer activity ranges from 5 to 265 transactions (median 165); merchant activity ranges from 3 to 299,693 (median 603.5).

## Relationships and synthetic shortcuts

There are 47,132 customer-merchant pairs: 42,592 legitimate-only, 3,432 fraud-only and 1,108 mixed. Across the full dataset, 99.31% of transactions belong to a single-class pair. This is an exploratory diagnostic using all labels, never a predictor.

Every merchant belongs to one category. Twenty merchants without fraud cover 557,934 transactions (93.83%). Three fraud-free categories, transportation, food and contents, cover 532,258 transactions (89.51%). Models may memorize these simulator-specific structures.

There are 20,971 customer-step groups with multiple rows, covering 43,481 transactions, with at most five transactions per customer and step. A merchant can appear 2,481 times in one step. Row order within a step does not establish chronology; history must exclude the entire current step.

## Split diagnostics

A seeded random 80/20 split exposes 95.70% of test rows to a pair already present in training. The exploratory temporal split, steps 0–143/144–179, reduces this to 90.16%. For pairs with one class in training, that class agrees with the test label in about 99.8% of cases.

These are descriptive diagnostics, not model results. The [modeling protocol](../ml/protocol.md) separately reserves steps 120–143 for validation, so its training-pair membership differs. Temporal splitting retains repeated entities and simulator artifacts.

## Limits of the exploration

BankSim is synthetic. Class prevalence, merchant-category associations, pair purity, amount differences and fixed fraud counts may reflect its generator rather than real banking behavior. The physical time-step unit, currency and some categorical meanings are unknown.

This full-dataset exploration preceded modeling and includes the later test interval. Feature design was therefore informed by exploratory access to the complete export. The test is temporally held out from fitting and threshold selection, but is not an entirely untouched source of evidence.
