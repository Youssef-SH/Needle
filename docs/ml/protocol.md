# Modeling and evaluation protocol

The pipeline prepares the primary BankSim table, builds historical features, partitions it chronologically, selects models on validation data and evaluates frozen choices on the temporal test. The redundant network projection is excluded.

## Partitions and available information

Training uses steps 0–119, validation 120–143, and test 144–179. There is no random shuffle. `fraud` supplies the target; `step` controls history and partitioning. Neither is a predictor.

For a transaction at step t, history uses only steps strictly before t. Same-step file order creates no chronology. Earlier validation and test transactions can contribute observed amounts and identifiers to later histories, never labels. This evaluates sequential prediction with observed history updates, not simultaneous prediction of the entire test from step 119. Rows and their indices remain aligned.

The [data dictionary](../../references/data_dictionary.md#historical-features) defines all fourteen historical features, exact window boundaries and missing-value rules. Undefined statistics remain missing until preprocessing; history is not reset at partition boundaries.

## Training-only preprocessing

Logistic Regression and Random Forest use one-hot encoding fitted on training categories; unseen categories produce zero indicators. Missing numeric values use training medians and missingness indicators. Entirely missing training columns remain present with zero replacement and an indicator; this is not interpreted as an observed history. Logistic Regression additionally standardizes numeric fields using training statistics.

LightGBM receives unordered pandas categories with a training-only vocabulary. Unknown categories become missing, and numeric missing values are handled natively. IDs receive no arbitrary numeric ordering. Output scores are uncalibrated.

## Bounded search and selection

The seed is 42. Each family first uses E3 and evaluates six candidates: three predefined complexity settings, each unweighted and class-weighted. Weights are derived from training data. There is no SMOTE.

| Family | Candidate settings |
|---|---|
| Logistic Regression | C = 0.1, 1, 10; `class_weight=None` or `balanced`; lbfgs, maximum 1,500 iterations, tolerance 1e-5 |
| Random Forest | 120 trees; (maximum depth, minimum leaf size, max features) = (12, 10, sqrt), (20, 5, 0.7), (unlimited, 20, 0.7); `None` or `balanced_subsample` |
| LightGBM | (learning rate, leaves, minimum child samples, L2) = (0.05, 15, 40, 2), (0.05, 31, 80, 5), (0.1, 31, 40, 2); L1 = 0.1; `None` or `balanced` |

LightGBM permits up to 600 trees with early stopping after 40 iterations without improvement in validation Average Precision (AP). Its deterministic column-wise training uses full row and column sampling. These eighteen candidates are a bounded search, not an exhaustive grid. AP measures ranking independently of the decision threshold.

## Feature comparison

The family with highest validation AP is compared across five configurations using its selected E3 hyperparameters. E3 reuses the fitted model; the selected tree count is fixed for the other configurations, with no separate early-stopping search.

| Configuration | Predictors |
|---|---|
| E1 | amount, category |
| E2 | E1 + age, gender |
| E3 | E2 + fourteen historical features |
| E4 | E3 + customer, merchant |
| E5 | customer, merchant only |

Validation AP selects the final configuration. Each comparator's threshold maximizes validation F1; the highest threshold breaks exact ties. Without operational costs or investigation capacity, this is an experimental operating point. Models remain fitted on training only; no training-plus-validation refit changes their score scale after threshold selection.

Fixed hyperparameters constrain the comparison but do not isolate causal feature effects. Encoding width differs between configurations, so `max_features=0.7` exposes different numbers of predictors to Random Forest splits. Correlated features and unequal dimensionality also affect results.

## Frozen artifacts and test evaluation

`reports/ml/frozen_selection.json` records choices, comparator thresholds, dependency versions, and raw/source SHA-256 hashes before test scoring. E1–E5, the other families' best E3 models, and a Dummy Classifier are evaluated. E3 already represents the selected family's E3 model; it has no duplicate alias. The Dummy score equals training prevalence and its validation-F1 threshold flags every row.

`test_results.json` is the canonical overall result. Detailed subgroup, category and search tables remain CSV files. Precision-recall curves use steps; the constant-score baseline is horizontal at test prevalence. AP is not computed by trapezoidal integration of a linearly interpolated curve.

The pipeline sets `execution.json` to `completed=false` before writing experiment outputs. Only a successful run publishes `completed=true`, the frozen-selection digest, and output/artifact hashes through an atomic JSON replacement. An interruption leaves outputs explicitly incomplete; rerun the full command before using them. Notebook readers reject incomplete or mismatched result/source files, and full-model validation additionally checks binary artifact hashes. This guards against stale success markers without retaining multiple runs or adding tracking infrastructure. Run only one experiment writer at a time.

AP and ROC-AUC measure ranking. Precision, Recall, F1, Accuracy, false-positive rate, confusion counts and alerts per 1,000 use validation-fixed thresholds. AP is compared with each population's prevalence. Undefined metrics remain null: ROC-AUC without both classes, Recall without fraud, or Precision without alerts.

A pair is seen only if it appeared in training. A pair first observed in validation remains unseen relative to training even when its earlier transactions contribute to test histories. An unseen pair need not contain an unseen customer or merchant. Category and error analyses describe results without revising models or thresholds.

## Explanations

For Random Forest, Tree SHAP explains the uncalibrated class-1 score using training tree-path counts. No separate interventional background dataset is supplied. LightGBM uses native tree contributions (`pred_contrib=True`) on the raw log-odds scale. Logistic Regression uses coefficient-based linear contributions. The baseline plus contributions must reconstruct the corresponding score.

One-hot and missingness-indicator contributions are summed by original variable. This preserves additivity, but opposing indicator contributions can cancel before absolute values are taken. It is not a separately computed grouped Shapley value and does not establish causal effects or independent importance for correlated variables.

Global explanations use 1,000 uniformly sampled test rows without replacement, seed 42. The sample is predominantly legitimate. Numeric colors show within-sample value ranks; categorical values use a neutral color. Group magnitudes summarize historical features, explicit identifiers and transaction attributes.

Local examples are closest to the median score in each TP, TN, FP and FN group; the first row breaks ties. This avoids selecting only extreme examples.

## Scope and limitations

BankSim's fixed fraud counts, fraud-free categories, stable merchant-category links and recurring pairs can create synthetic shortcuts. Historical means and counts can act as identity proxies even without explicit IDs. The export supplies neither real investigation costs nor reliable alert-capacity assumptions.

One temporal validation interval supports parameter, feature, early-stopping and threshold selection. There is no uncertainty estimate across periods, and the small Random Forest/LightGBM AP gap does not establish general superiority. Full-dataset exploration preceded modeling and informed feature design; the test is held out from fitting and selection but not wholly untouched by exploration.

Scores are uncalibrated. Explanations describe fitted behavior, not fraud causes. No external banking dataset validates transfer, and no deployment or production-readiness claim is made.
