"""Full BankSim validation; run separately from the fast unit tests."""
import hashlib
import sys
import unittest
from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from needle.data import enrich_transactions, load_raw, prepare_transactions

PRIMARY_PATH = ROOT / "data/raw/bs140513_032310.csv"
NETWORK_PATH = ROOT / "data/raw/bsNET140513_032310.csv"
PRIMARY_SHA256 = "e37006f76d993bfaec3a02d717b4f0bdc1ebfa5d36449e91fb7c07e225278377"
NETWORK_SHA256 = "4c4d0eb4183d217c6a3ed77d601ff948fddadc9a9bcfa46798361fd0e6146b3b"


class FullDataValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = load_raw(PRIMARY_PATH)
        cls.prepared = prepare_transactions(cls.raw)
        cls.enriched = enrich_transactions(cls.prepared)
        cls.network = pd.read_csv(NETWORK_PATH)

    def test_hashes_counts_and_dimensions(self):
        self.assertEqual(hashlib.sha256(PRIMARY_PATH.read_bytes()).hexdigest(), PRIMARY_SHA256)
        self.assertEqual(hashlib.sha256(NETWORK_PATH.read_bytes()).hexdigest(), NETWORK_SHA256)
        self.assertEqual(len(self.raw), 594_643)
        self.assertEqual(int(self.raw.fraud.sum()), 7_200)
        self.assertEqual(self.prepared.shape, (594_643, 8))
        self.assertEqual(self.enriched.shape, (594_643, 11))

    def test_rows_and_target_are_preserved(self):
        assert_frame_equal(self.enriched.loc[:, self.prepared.columns], self.prepared)
        assert_series_equal(self.enriched.fraud, self.raw.fraud.astype("int8"))

    def test_network_is_exact_projection(self):
        mapping = {
            "Source": "customer",
            "Target": "merchant",
            "Weight": "amount",
            "typeTrans": "category",
            "fraud": "fraud",
        }
        self.assertEqual(len(self.network), 594_643)
        for network_column, primary_column in mapping.items():
            assert_series_equal(
                self.network[network_column],
                self.raw[primary_column],
                check_names=False,
            )


if __name__ == "__main__":
    unittest.main()
