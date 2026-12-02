"""Preparation tests using small synthetic inputs."""
import sys
import unittest
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from needle.data import COLUMNS, enrich_transactions, prepare_transactions


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame([
            [0, "'C1'", "'U'", "'E'", "'28007'", "'M1'", "'28007'", "'es_food'", 0., 0],
            [1, "'C2'", "'2'", "'F'", "'28007'", "'M2'", "'28007'", "'es_travel'", 8329.96, 1],
        ], columns=COLUMNS, index=[7, 9])

    def test_preserves_input_rows_extremes_and_identifiers(self):
        before = self.raw.copy(deep=True)
        result = prepare_transactions(self.raw)
        assert_frame_equal(self.raw, before)
        self.assertEqual(result.index.tolist(), [7, 9])
        self.assertEqual(result.amount.tolist(), [0., 8329.96])
        self.assertEqual(result.customer.tolist(), ["C1", "C2"])
        self.assertEqual(result.age.tolist(), ["U", "2"])
        self.assertEqual(result.columns.tolist(), [c for c in COLUMNS if c not in ("zipcodeOri", "zipMerchant")])
        assert_frame_equal(result, prepare_transactions(self.raw))

    def test_rejects_bad_values_without_mutating(self):
        cases = [("amount", -1), ("amount", float("inf")), ("amount", float("nan")),
                 ("fraud", 2), ("fraud", .5), ("step", -.5), ("step", .5),
                 ("age", "'9'"), ("gender", "'X'"), ("category", "'es_new'"),
                 ("customer", "'C1"), ("customer", " C1 "), ("merchant", "'X1'"),
                 ("zipMerchant", "'28008'"), ("zipcodeOri", "'28008'")]
        for column, value in cases:
            with self.subTest(column=column, value=value):
                broken = self.raw.astype({column: "float64"}) if column in ("amount", "fraud", "step") else self.raw.copy()
                broken.loc[7, column] = value
                before = broken.copy(deep=True)
                with self.assertRaises(ValueError):
                    prepare_transactions(broken)
                assert_frame_equal(broken, before)

    def test_rejects_schema_missingness_and_duplicates(self):
        for broken in [self.raw.drop(columns="age"), self.raw.iloc[:0],
                       pd.concat([self.raw, self.raw.iloc[:1]]),
                       self.raw.assign(customer=None)]:
            with self.assertRaises(ValueError):
                prepare_transactions(broken)

    def test_rejects_duplicate_created_by_normalization(self):
        broken = pd.concat([self.raw.iloc[:1], self.raw.iloc[:1]], ignore_index=True)
        broken.loc[1, "customer"] = "C1"
        with self.assertRaisesRegex(ValueError, "normalization"):
            prepare_transactions(broken)

    def test_accepts_unwrapped_codes(self):
        raw = self.raw.copy()
        raw["customer"] = ["C1", "C2"]
        self.assertEqual(prepare_transactions(raw).customer.tolist(), ["C1", "C2"])


class EnrichmentTests(unittest.TestCase):
    def setUp(self):
        raw = pd.DataFrame([
            [2, "'C1'", "'2'", "'F'", "'28007'", "'M1'", "'28007'", "'es_food'", 30., 1],
            [0, "'C1'", "'2'", "'F'", "'28007'", "'M1'", "'28007'", "'es_food'", 10., 0],
            [1, "'C2'", "'3'", "'M'", "'28007'", "'M1'", "'28007'", "'es_food'", 20., 0],
            [1, "'C1'", "'2'", "'F'", "'28007'", "'M2'", "'28007'", "'es_travel'", 40., 0],
            [1, "'C1'", "'2'", "'F'", "'28007'", "'M2'", "'28007'", "'es_travel'", 50., 1],
            [3, "'C2'", "'3'", "'M'", "'28007'", "'M2'", "'28007'", "'es_travel'", 60., 1],
        ], columns=COLUMNS, index=[40, 10, 30, 20, 50, 60])
        self.prepared = prepare_transactions(raw)

    def test_strict_prior_step_counts_on_unsorted_rows(self):
        result = enrich_transactions(self.prepared)
        self.assertEqual(result.customer_prior_tx_count.tolist(), [3, 0, 0, 1, 1, 1])
        self.assertEqual(result.merchant_prior_tx_count.tolist(), [2, 0, 1, 0, 0, 2])
        self.assertEqual(result.customer_merchant_prior_tx_count.tolist(), [1, 0, 0, 0, 0, 0])

    def test_preserves_input_order_values_and_target(self):
        before = self.prepared.copy(deep=True)
        result = enrich_transactions(self.prepared)
        assert_frame_equal(self.prepared, before)
        assert_frame_equal(result.loc[:, self.prepared.columns], self.prepared)
        self.assertEqual(result.index.tolist(), self.prepared.index.tolist())
        self.assertEqual(result.fraud.tolist(), self.prepared.fraud.tolist())

    def test_features_are_complete_nonnegative_integers(self):
        result = enrich_transactions(self.prepared)
        features = result.columns.difference(self.prepared.columns)
        self.assertFalse(result[features].isna().any().any())
        self.assertTrue((result[features] >= 0).all().all())
        self.assertTrue(all(pd.api.types.is_integer_dtype(result[column]) for column in features))

    def test_rejects_invalid_prepared_input(self):
        with self.assertRaises(ValueError):
            enrich_transactions(self.prepared.drop(columns="age"))
        with self.assertRaises(ValueError):
            enrich_transactions(self.prepared.iloc[:0])


if __name__ == "__main__":
    unittest.main()
