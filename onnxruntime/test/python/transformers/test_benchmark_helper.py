# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------

import csv
import tempfile
import unittest
from pathlib import Path

from parity_utilities import find_transformers_source

if find_transformers_source():
    from benchmark_helper import get_latency_result, output_details
else:
    from onnxruntime.transformers.benchmark_helper import get_latency_result, output_details


class TestBenchmarkHelper(unittest.TestCase):
    def test_latency_variance_in_squared_milliseconds(self):
        result = get_latency_result([0.01, 0.03], batch_size=2)

        self.assertEqual(
            result,
            {
                "test_times": 2,
                "latency_variance": "100.00",
                "latency_90_percentile": "28.00",
                "latency_95_percentile": "29.00",
                "latency_99_percentile": "29.80",
                "average_latency_ms": "20.00",
                "QPS": "100.00",
            },
        )

    def test_latency_variance_for_small_and_constant_samples(self):
        for samples, expected in (
            ([0.001, 0.002, 0.003], "0.67"),
            ([0.01, 0.01, 0.01], "0.00"),
            ([0.01], "0.00"),
        ):
            with self.subTest(samples=samples):
                self.assertEqual(get_latency_result(samples, batch_size=1)["latency_variance"], expected)

    def test_latency_variance_in_csv(self):
        result = get_latency_result([0.01, 0.03], batch_size=1)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "benchmark.csv"
            output_details([result], path)
            with path.open(newline="", encoding="ascii") as csv_file:
                row = next(csv.DictReader(csv_file))

        self.assertEqual(row["latency_variance"], "100.00")
        self.assertEqual(row["average_latency_ms"], "20.00")


if __name__ == "__main__":
    unittest.main()
