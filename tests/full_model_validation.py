"""Validate saved ML results against raw rows and reloaded estimators.

Run after: PYTHONPATH=src uv run python -m needle.experiment
"""
import hashlib
import json
from pathlib import Path
import sys
import unittest
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from needle.data import load_raw, prepare_transactions
from needle.features import build_features, temporal_masks, FEATURE_SETS
from needle.evaluation import metrics, seen_pairs


class SavedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = ROOT / 'reports/ml'
        execution = json.loads((cls.output / 'execution.json').read_text())
        if not execution['completed']:
            raise RuntimeError('Experiment incomplete; rerun before validating saved artifacts')
        cls.manifest = json.loads((cls.output / 'frozen_selection.json').read_text())
        cls.frame = build_features(prepare_transactions(load_raw(ROOT / 'data/raw/bs140513_032310.csv')))
        cls.masks = temporal_masks(cls.frame)
        cls.test = cls.frame.loc[cls.masks['test']]
        cls.predictions = pd.read_csv(ROOT / 'artifacts/ml/test_predictions.csv.gz', float_precision='round_trip')
        cls.results = json.loads((cls.output / 'test_results.json').read_text())

    def test_raw_files_and_frozen_manifest(self):
        for name, digest in self.manifest['raw_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT / 'data/raw' / name).read_bytes()).hexdigest(), digest)
        execution = json.loads((self.output / 'execution.json').read_text())
        self.assertTrue(execution['completed'])
        self.assertEqual(hashlib.sha256((self.output / 'frozen_selection.json').read_bytes()).hexdigest(), execution['frozen_selection_sha256'])
        for name, digest in execution['output_sha256'].items():
            self.assertEqual(hashlib.sha256((self.output / name).read_bytes()).hexdigest(), digest)
        for name, digest in execution['artifact_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT / 'artifacts/ml' / name).read_bytes()).hexdigest(), digest)
        self.assertEqual(set(self.results), set(self.manifest['comparators']))
        self.assertNotIn(self.manifest['family'] + '_E3', self.results)
        for name, digest in self.manifest['implementation_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT / 'src/needle' / name).read_bytes()).hexdigest(), digest)

    def test_selection_uses_validation_winners(self):
        search = pd.read_csv(self.output / 'validation_search.csv')
        winner = search.loc[search.average_precision.idxmax()]
        self.assertEqual(self.manifest['family'], winner.family)
        self.assertEqual(self.manifest['parameters'], json.loads(winner.parameters))
        self.assertTrue(search.convergence_warnings.eq('[]').all())
        features = pd.read_csv(self.output / 'validation_features.csv').set_index('configuration')
        selected = features.average_precision.idxmax()
        self.assertEqual(self.manifest['selected_configuration'], selected)
        self.assertAlmostEqual(self.manifest['selected_threshold'], features.loc[selected,'threshold'])
        self.assertEqual(self.manifest['selected_columns'], FEATURE_SETS[selected])

    def test_row_alignment_and_recomputed_metrics(self):
        np.testing.assert_array_equal(self.predictions.row_id, self.test.index)
        np.testing.assert_array_equal(self.predictions.fraud, self.test.fraud)
        np.testing.assert_array_equal(self.predictions.step, self.test.step)
        for name, expected in self.results.items():
            actual = metrics(self.test.fraud, self.predictions[name], self.manifest['thresholds'][name])
            for field in expected:
                if expected[field] is None:
                    self.assertIsNone(actual[field])
                else:
                    self.assertAlmostEqual(actual[field], expected[field], places=10)
        known = seen_pairs(self.frame.loc[self.masks['train']], self.test)
        np.testing.assert_array_equal(self.predictions.seen_pair, known)

    def test_reloaded_model_and_preprocessor_reproduce_scores(self):
        bundle = joblib.load(ROOT / 'artifacts/ml/selected_model.joblib')
        positions = np.sort(np.random.default_rng(13).choice(len(self.test), 2000, replace=False))
        score = bundle['model'].score(self.test.iloc[positions])
        np.testing.assert_allclose(score, self.predictions[self.manifest['selected_configuration']].iloc[positions], atol=1e-12, rtol=1e-12)
        self.assertEqual(bundle['threshold'], self.manifest['selected_threshold'])
        comparators = joblib.load(ROOT / 'artifacts/ml/comparators.joblib')
        self.assertEqual(set(comparators), set(self.results))
        for name, model in comparators.items():
            np.testing.assert_allclose(
                model.score(self.test.iloc[positions]), self.predictions[name].iloc[positions],
                atol=1e-12, rtol=1e-12,
            )

    def test_full_data_history_against_direct_filter(self):
        positions = np.random.default_rng(17).choice(len(self.frame), 60, replace=False)
        # Include the first transaction in each validation/test step boundary.
        positions = np.r_[positions, [np.flatnonzero(self.frame.step.to_numpy() == t)[0] for t in [0,119,120,143,144,179]]]
        for position in positions:
            row = self.frame.iloc[position]
            history = self.frame[(self.frame.step < row.step) & (self.frame.customer == row.customer)]
            np.testing.assert_allclose(row.customer_prior_mean_amount, history.amount.mean(), atol=1e-8, equal_nan=True)
            np.testing.assert_allclose(row.customer_prior_std_amount, history.amount.std(ddof=1), atol=1e-7, equal_nan=True)
            for window in [5,20]:
                recent = history[history.step >= row.step-window]
                self.assertEqual(row[f'customer_count_last_{window}'], len(recent))
                self.assertAlmostEqual(row[f'customer_spend_last_{window}'], recent.amount.sum(), places=7)

if __name__ == '__main__':
    with threadpool_limits(limits=4):
        unittest.main()
