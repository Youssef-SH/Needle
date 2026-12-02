# Needle

Needle studies transaction-level fraud detection on BankSim using a reproducible CRISP-DM workflow. The objective is to detect rare fraud while limiting unnecessary alerts, with chronological evaluation and explicit checks for synthetic-data shortcuts.

## Data and provenance

BankSim is synthetic payment data introduced by López-Rojas and Axelsson, informed by aggregated Spanish-bank transactions. The two CSV files were downloaded from [Kaggle `ealaxi/banksim1`](https://www.kaggle.com/datasets/ealaxi/banksim1) using the Kaggle CLI, which reported [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

The primary table contains 594,643 transactions, 7,200 frauds (1.21%), 4,112 customers and 50 merchants across 180 simulation steps. The network CSV is a redundant projection and is not joined. [Collection and exploration](docs/crisp_dm/02_data_understanding.md) record provenance, raw hashes and findings; the [dictionary](references/data_dictionary.md) defines raw fields and fourteen historical features.

## Workflow

| CRISP-DM stage | Evidence |
|---|---|
| Business Understanding | [Problem, objectives and constraints](docs/crisp_dm/01_business_understanding.md) |
| Data Understanding | [Exploration notebook](notebooks/02_data_understanding.ipynb) |
| Data Preparation | [Preparation decisions](docs/crisp_dm/03_data_preparation.md), [notebook](notebooks/03_data_preparation.ipynb) |
| Modeling | [Protocol](docs/ml/protocol.md), [notebook](notebooks/04_modeling.ipynb) |
| Evaluation | [Results](docs/ml/results.md), [notebook](notebooks/05_evaluation.ipynb) |
| Deployment | Outside scope |

Cleaning retains every row, normalizes string wrappers and removes two constant ZIP fields. Historical features use strictly earlier steps and no labels. Training uses steps 0–119, validation 120–143, and test 144–179. Preprocessing is fitted on training only.

Eighteen candidates compare Logistic Regression, Random Forest and LightGBM. Validation Average Precision selects the family and E1–E5 feature configuration; validation F1 fixes the decision threshold. Test evaluation includes seen/unseen pairs, category errors and global/local explanations.

## Main results

Random Forest E4 is selected with 120 trees and threshold 0.5277786058389146.

| Temporal test metric | Result |
|---|---:|
| Average Precision | 0.947815 |
| ROC-AUC | 0.998784 |
| Precision / Recall / F1 | 93.28% / 83.89% / 88.34% |
| True positives / false positives / false negatives | 1,208 / 87 / 232 |
| Alerts per 1,000 transactions | 9.72 |

The constant-score baseline has AP 0.010808. E3 without explicit IDs reaches AP 0.946936; the E4 improvement is small. Detailed comparisons and limitations are in [results](docs/ml/results.md).

## Repository layout

```text
data/raw/                       Original CSVs (local, ignored)
src/needle/                     Loading, preparation, features, models and evaluation
notebooks/                      Four CRISP-DM notebooks
docs/crisp_dm/                  Business, data and preparation decisions
docs/ml/                        Experimental protocol and results
references/data_dictionary.md   Field and historical-feature definitions
reports/figures/                Seven exploration figures
reports/ml/                     Result tables, provenance and evaluation figures
artifacts/ml/                   Fitted models and test scores (local, ignored)
tests/                          Unit and full-data/model validation
pyproject.toml / uv.lock         Dependency configuration
```

## Setup and acquisition

Use Python 3.13 and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync --locked
mkdir -p data/raw
uv run kaggle datasets download -d ealaxi/banksim1 -p data/raw --unzip
```

Configure Kaggle authentication outside the repository before downloading. Keep credentials private. The expected files are `data/raw/bs140513_032310.csv` and `data/raw/bsNET140513_032310.csv`. Raw data are never rewritten by the pipeline; full-data validation checks their recorded hashes.

## Run and inspect

Run the fixed experiment from the repository root:

```bash
PYTHONPATH=src uv run python -m needle.experiment --threads 4
```

This trains the predefined candidates, freezes validation decisions, saves model artifacts, evaluates test rows and generates explanation figures. It replaces the previous run. `execution.json` marks outputs incomplete until the entire run succeeds; after interruption, rerun before using the artifacts. Do not run concurrent writers. `reports/ml/test_results.json` is the canonical overall result.

Open notebooks with `uv run jupyter lab`. All four find the repository from either its root or `notebooks/`. The first two execute exploration and preparation; Modeling and Evaluation inspect completed experiment artifacts and verify their provenance rather than retraining models on every notebook execution.

To refresh all notebooks from the root after the experiment:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 notebooks/02_data_understanding.ipynb notebooks/03_data_preparation.ipynb notebooks/04_modeling.ipynb notebooks/05_evaluation.ipynb
```

## Validation

```bash
uv run python -m unittest discover -s tests -v
uv run python tests/full_data_validation.py
uv run python tests/full_model_validation.py
```

Checks cover schema and row preservation, strict temporal histories, unseen categories, training-only preprocessing, raw/source/output hashes, saved metrics, row alignment, and reloaded-model predictions. Full-model validation requires a completed experiment.

## Limits

BankSim's synthetic categories, recurring pairs and fixed fraud counts create shortcuts; historical features can proxy identity. Full-dataset exploration preceded modeling, and one validation interval supports all selection. Fixed hyperparameters do not make feature comparisons causal, and the Random Forest/LightGBM difference is small. Scores are uncalibrated; the F1 threshold has no operational cost or capacity basis. Aggregated SHAP contributions describe model behavior, not causes. No external validation or production-readiness claim is made.
