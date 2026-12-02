# Modeling and evaluation results

Training uses steps 0–119, validation 120–143, and test 144–179. The [protocol](protocol.md) defines selection and interpretation. Complete numerical evidence is in [reports/ml](../../reports/ml/); overall test metrics have one canonical source, [test_results.json](../../reports/ml/test_results.json).

## Partitions

| Partition | Transactions | Legitimate | Fraud | Prevalence |
|---|---:|---:|---:|---:|
| Training | 374,914 | 370,114 | 4,800 | 1.2803% |
| Validation | 86,498 | 85,538 | 960 | 1.1099% |
| Test | 133,231 | 131,791 | 1,440 | 1.0808% |

## Search and selection

All eighteen candidates completed without convergence warnings. The [search table](../../reports/ml/validation_search.csv) records every setting. The best E3 candidates are:

| Family | Validation AP | Validation F1 | Selected settings |
|---|---:|---:|---|
| Random Forest | 0.947049 | 0.883204 | 120 trees; depth 20; minimum leaf 5; max features 0.7; unweighted |
| LightGBM | 0.946341 | 0.873959 | 85 trees; learning rate 0.05; 31 leaves; minimum child samples 80; L1 0.1; L2 5; unweighted |
| Logistic Regression | 0.902364 | 0.843750 | C = 10; unweighted |

Random Forest narrowly leads LightGBM on this validation interval. The gap does not establish general superiority. All families' best candidates are unweighted; the seed is 42.

## Feature configurations

The table uses validation AP and F1 for selection; test columns describe the already frozen configurations.

| configuration | validation_AP | threshold | validation_F1 | test_AP | test_F1 |
|---|---|---|---|---|---|
| E1 | 0.795739 | 0.472889 | 0.734620 | 0.782646 | 0.736277 |
| E2 | 0.811838 | 0.430632 | 0.750445 | 0.791303 | 0.737817 |
| E3 | 0.947049 | 0.585835 | 0.883204 | 0.946936 | 0.875934 |
| E4 | 0.948855 | 0.527779 | 0.887555 | 0.947815 | 0.883364 |
| E5 | 0.728751 | 0.326750 | 0.744997 | 0.730875 | 0.733051 |

Adding history to E2 raises validation AP from 0.811838 to 0.947049. Explicit IDs add a smaller gain: E4 reaches 0.948855 and is selected with threshold **0.5277786058389146**. E3 remains the comparator without explicit IDs.

On test, E4 exceeds E3 by 0.000879 AP. At their respective validation-selected thresholds, E4 detects 36 more frauds and produces 23 more false positives. IDs alone reach AP 0.730875, indicating substantial synthetic identity signal. Fixed hyperparameters, different encoded dimensions and correlated features prevent causal attribution of these differences.

## Temporal test

E1–E5 use Random Forest. The other families use E3; Random Forest E3 appears only once.

| model | average_precision | roc_auc | precision | recall | f1 | accuracy | false_positive_rate | alerts_per_1000 |
|---|---|---|---|---|---|---|---|---|
| E1 | 0.782646 | 0.990753 | 0.907426 | 0.619444 | 0.736277 | 0.995204 | 0.000690 | 7.378163 |
| E2 | 0.791303 | 0.991550 | 0.878236 | 0.636111 | 0.737817 | 0.995114 | 0.000964 | 7.828508 |
| E3 | 0.946936 | 0.998827 | 0.948220 | 0.813889 | 0.875934 | 0.997508 | 0.000486 | 9.277120 |
| E4 | 0.947815 | 0.998784 | 0.932819 | 0.838889 | 0.883364 | 0.997606 | 0.000660 | 9.719960 |
| E5 | 0.730875 | 0.954995 | 0.745690 | 0.720833 | 0.733051 | 0.994326 | 0.002686 | 10.448019 |
| logistic_E3 | 0.828397 | 0.990049 | 0.702602 | 0.787500 | 0.742633 | 0.994100 | 0.003642 | 12.114298 |
| lightgbm_E3 | 0.946458 | 0.998981 | 0.938046 | 0.820139 | 0.875139 | 0.997471 | 0.000592 | 9.449753 |
| dummy | 0.010808 | 0.500000 | 0.010808 | 1.000000 | 0.021385 | 0.010808 | 1.000000 | 1000.000000 |

The final model reaches AP **0.947815** against prevalence **0.010808**, about 87.69 times the constant-score baseline. This ratio is not a financial gain. Its threshold generates 1,295 alerts among 133,231 transactions, or **9.72 per 1,000**, including 87 false alerts.

| Actual / predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 131,704 | 87 |
| Fraud | 232 | 1,208 |

Precision is 93.28%, Recall 83.89%, F1 88.34%, Accuracy 99.76%, and false-positive rate 0.0660%. Accuracy alone conceals the 232 missed frauds. The Dummy flags every row at its validation-F1 threshold and provides no useful ranking; its AP equals prevalence and ROC-AUC is 0.5.

## Pairs seen and unseen in training

| model | group | n | fraud_count | prevalence | average_precision | precision | recall | f1 |
|---|---|---|---|---|---|---|---|---|
| E3 | seen | 108523 | 683 | 0.006294 | 0.961151 | 0.958264 | 0.840410 | 0.895476 |
| E3 | unseen | 24708 | 757 | 0.030638 | 0.932926 | 0.938776 | 0.789960 | 0.857963 |
| E4 | seen | 108523 | 683 | 0.006294 | 0.960242 | 0.933333 | 0.860908 | 0.895659 |
| E4 | unseen | 24708 | 757 | 0.030638 | 0.935166 | 0.932331 | 0.819022 | 0.872011 |
| E5 | seen | 108523 | 683 | 0.006294 | 0.797260 | 0.791476 | 0.761347 | 0.776119 |
| E5 | unseen | 24708 | 757 | 0.030638 | 0.682559 | 0.704762 | 0.684280 | 0.694370 |

The 24,708 transactions involving pairs unseen in training represent 18.55% of test rows but 757 of its 1,440 frauds. Their prevalence is 3.0638%, compared with 0.6294% for seen pairs. For E4, AP falls from 0.960242 to 0.935166 and Recall from 86.09% to 81.90%. E5 deteriorates more on unseen pairs (AP 0.682559). Unseen pair membership does not imply a new customer or merchant.

## Category errors

The 87 false positives include health (26), sports and toys (16), and wellness and beauty (14). The 232 false negatives include wellness and beauty (63), hypermarkets (34), health (31), and sports and toys (29). Recall is only 40% for bars and restaurants (12/30) and 46.88% for hypermarkets (30/64).

Transportation contains 113,045 test transactions without fraud or false alerts, strongly influencing overall Accuracy. Leisure contains 88 frauds among 88 rows, so its ROC-AUC is undefined. Food and contents have no fraud; their AP and Recall are undefined. The [category table](../../reports/ml/category_metrics.csv) retains these missing metrics rather than replacing them with zero.

## Global and local explanations

Tree SHAP explains the selected Random Forest's uncalibrated class-1 score using training tree-path counts. The 1,000 uniformly sampled test rows contain 985 legitimate transactions and 15 frauds. The baseline and contributions reconstruct scores within numerical tolerance (below 1e-5, checked during the run).

The largest mean absolute contributions are amount (0.01637), merchant historical mean amount (0.00912), merchant ID (0.00229), customer historical mean amount (0.00162), and customer count over five steps (0.00160). Historical features account for 46.88% of total magnitude, transaction attributes 46.17%, and explicit IDs 6.95%. These correlated groups are not independent effects.

Indicator contributions are summed by original variable before their absolute values are summarized. Opposing contributions can cancel; these aggregates are not separately computed grouped Shapley values. The mostly legitimate sample also limits interpretation. Amount's mean signed contribution is negative (-0.00126), which does not mean that every large amount reduces the score.

| Outcome | Row | Score | Main signed contributions |
|---|---:|---:|---|
| TP | 522007 | 0.970585 | amount +0.77651; category +0.06331; merchant +0.05746; customer amount SD +0.02313 |
| TN | 461412 | 0.000004 | amount -0.00909; merchant mean -0.00499; customer count over five steps +0.00136; merchant -0.00099 |
| FP | 589607 | 0.653852 | merchant mean +0.44052; customer spending over twenty steps +0.11630; customer amount SD +0.03345; customer count over five steps -0.02169 |
| FN | 573375 | 0.226548 | merchant mean +0.26094; amount +0.04126; customer spending over twenty steps -0.03859; customer count over five steps -0.03333 |

These examples are closest to each outcome group's median score. Amount drives the true positive; merchant historical mean drives the false positive. For the false negative, that mean raises the score, but recent-activity contributions keep it below threshold. Full feature values and contributions are in [explanations.json](../../reports/ml/explanations.json).

## Interpretation limits

Synthetic categories, merchant identities, recurring pairs and fixed fraud counts create shortcuts. Historical means can proxy identity, so their importance does not establish transfer to another bank. Demographic codes remain uninterpreted; no demographic conclusion is drawn.

Selection reuses one temporal validation interval, and full-dataset exploration preceded modeling. There are no uncertainty intervals across independent periods or external validation data. The Random Forest/LightGBM gap is small. Uncalibrated scores and a validation-F1 threshold do not define a real alert policy without costs and capacity. Explanations describe model behavior, not causes. Deployment remains outside scope.
