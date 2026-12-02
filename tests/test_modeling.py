"""Leakage boundaries, historical calculations and unseen-category handling."""
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from needle.data import COLUMNS, prepare_transactions, enrich_transactions, ENRICHMENT_COLUMNS
from needle.features import build_features, temporal_masks, FEATURE_SETS, BEHAVIORAL_FEATURES
from needle.modeling import Model
from needle.evaluation import metrics, select_threshold, seen_pairs


def fixture():
    rows = []
    for i, (step, customer, merchant, amount) in enumerate([
        (120,'C1','M1',13.), (0,'C1','M1',0.), (5,'C1','M2',10.),
        (5,'C1','M1',20.), (20,'C1','M1',30.), (119,'C1','M1',12.),
        (143,'C1','M2',14.), (144,'C1','M2',15.), (179,'C2','M2',16.)]):
        rows.append([step, customer, '2', 'F', '28007', merchant, '28007', 'es_food', amount, i % 2])
    return prepare_transactions(pd.DataFrame(rows, columns=COLUMNS))


class HistoricalFeaturesTests(unittest.TestCase):
    def test_matches_brute_force_history(self):
        frame = fixture(); frame.index = [7] * len(frame)
        before = frame.copy(deep=True); result = build_features(frame)
        assert_frame_equal(frame, before)
        assert_frame_equal(result[list(ENRICHMENT_COLUMNS)], enrich_transactions(frame)[list(ENRICHMENT_COLUMNS)])
        self.assertEqual(result.index.tolist(), frame.index.tolist())
        for pos, row in enumerate(frame.itertuples()):
            previous = frame[frame.step < row.step]
            customer = previous[previous.customer == row.customer]
            merchant = previous[previous.merchant == row.merchant]
            pair = customer[customer.merchant == row.merchant]
            expected = {
                'customer_prior_mean_amount': customer.amount.mean(),
                'customer_prior_std_amount': customer.amount.std(ddof=1),
                'merchant_prior_mean_amount': merchant.amount.mean(),
                'customer_steps_since_previous': row.step - customer.step.max(),
                'pair_steps_since_previous': row.step - pair.step.max(),
            }
            for window in (5, 20):
                recent = customer[customer.step >= row.step - window]
                expected[f'customer_count_last_{window}'] = len(recent)
                expected[f'customer_spend_last_{window}'] = recent.amount.sum()
            mean, std = customer.amount.mean(), customer.amount.std(ddof=1)
            expected['amount_to_customer_prior_mean'] = row.amount / mean if mean > 0 else np.nan
            expected['amount_customer_prior_zscore'] = (row.amount - mean) / std if std > 0 else np.nan
            for col, value in expected.items():
                np.testing.assert_allclose(result.iloc[pos][col], value, rtol=1e-10, atol=1e-10, equal_nan=True)

    def test_labels_future_and_same_step_cannot_change_history(self):
        frame = fixture(); original = build_features(frame)
        changed = frame.copy(); changed.fraud = 1 - changed.fraud
        assert_frame_equal(original[list(BEHAVIORAL_FEATURES)], build_features(changed)[list(BEHAVIORAL_FEATURES)])
        changed.loc[changed.step >= 143, 'amount'] = 99999.
        actual = build_features(changed)
        history = [c for c in BEHAVIORAL_FEATURES if not c.startswith('amount_')]
        assert_frame_equal(original.loc[frame.step <= 143, history], actual.loc[frame.step <= 143, history])
        prefix = frame[frame.step <= 120]
        assert_frame_equal(original.loc[prefix.index], build_features(prefix))

    def test_empty_history_and_zero_variance_remain_missing(self):
        frame = fixture(); frame.amount = 0.
        result = build_features(frame)
        self.assertTrue(result.amount_customer_prior_zscore.isna().all())
        self.assertTrue(result.amount_to_customer_prior_mean.isna().all())
        first = result[frame.step == 0].iloc[0]
        self.assertTrue(np.isnan(first.customer_prior_mean_amount))
        self.assertEqual(first.customer_count_last_5, 0)
        self.assertEqual(first.customer_spend_last_5, 0)

    def test_temporal_boundaries_and_predictor_exclusions(self):
        frame = fixture(); masks = temporal_masks(frame)
        self.assertEqual(frame.loc[masks['train'], 'step'].max(), 119)
        self.assertEqual(frame.loc[masks['validation'], 'step'].tolist(), [120,143])
        self.assertEqual(frame.loc[masks['test'], 'step'].tolist(), [144,179])
        self.assertTrue((sum(masks.values()) == 1).all())
        for cols in FEATURE_SETS.values():
            self.assertNotIn('fraud', cols); self.assertNotIn('step', cols)
        for config in ('E1','E2','E3'):
            self.assertNotIn('customer', FEATURE_SETS[config]); self.assertNotIn('merchant', FEATURE_SETS[config])


class PreprocessingTests(unittest.TestCase):
    def test_train_only_vocabulary_imputation_and_scaling(self):
        train = pd.DataFrame({'amount':[1.,3.,np.nan,5.], 'category':['a','a','b','b']})
        model = Model('logistic',['amount','category']).fit(train,[0,0,1,1])
        num = model.preprocessor.named_transformers_['numeric']
        np.testing.assert_allclose(num.named_steps['impute'].statistics_, [3.])
        np.testing.assert_allclose(num.named_steps['scale'].mean_, [3.,.25])
        unseen = pd.DataFrame({'amount':[999.,np.nan], 'category':['new','new']})
        self.assertTrue(np.isfinite(model.score(unseen)).all())
        self.assertEqual(model.preprocessor.named_transformers_['categorical'].categories_[0].tolist(), ['a','b'])
        np.testing.assert_allclose(num.named_steps['impute'].statistics_, [3.])

    def test_native_categorical_unknown_is_missing(self):
        train = pd.DataFrame({'amount':[1.,3.,4.,5.], 'category':['a','a','b','b']})
        model = Model('lightgbm',['amount','category'],threads=1).fit(train,[0,0,1,1],rounds=2)
        unseen = pd.DataFrame({'amount':[10.], 'category':['new']})
        self.assertTrue(model.transform(unseen).category.isna().all())
        self.assertEqual(model.categories['category'], ['a','b'])
        self.assertTrue(np.isfinite(model.score(unseen)).all())

    def test_metrics_and_validation_threshold(self):
        y = np.array([0,0,1,1]); scores = np.array([.1,.4,.3,.8])
        threshold = select_threshold(y,scores)
        self.assertEqual(threshold,.3)
        result = metrics(y,scores,threshold)
        self.assertEqual((result['tn'],result['fp'],result['fn'],result['tp']),(1,1,0,2))
        self.assertEqual(result['alerts_per_1000'],750.)
        self.assertIsNone(metrics([0,0],[.1,.2],.5)['average_precision'])
        self.assertIsNone(metrics([0,0],[.1,.2],.5)['precision'])
        self.assertIsNone(metrics([],[],.5)['roc_auc'])

    def test_pair_membership_uses_train_only(self):
        train = pd.DataFrame({'customer':['C1','C2'],'merchant':['M1','M2']})
        test = pd.DataFrame({'customer':['C1','C1','C3'],'merchant':['M1','M2','M2']})
        self.assertEqual(seen_pairs(train,test).tolist(),[True,False,False])

class ExperimentCompletionTests(unittest.TestCase):
    def test_failure_invalidates_previous_completion_marker(self):
        from needle.experiment import run

        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / 'reports/ml'
            output.mkdir(parents=True)
            (output / 'execution.json').write_text('{"completed": true}')
            with patch('needle.experiment.load_raw', side_effect=RuntimeError('interrupted')):
                with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                    run(root, output)
            self.assertFalse(json.loads((output / 'execution.json').read_text())['completed'])


if __name__ == '__main__': unittest.main()
