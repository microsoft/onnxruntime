# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import unittest

import numpy as np
from onnx import helper, numpy_helper
from sparsify_initializers import convert_initializers


def make_model(**initializers):
    tensors = [numpy_helper.from_array(value, name) for name, value in initializers.items()]
    return helper.make_model(helper.make_graph([], "graph", [], [], initializer=tensors))


class ConvertInitializersTest(unittest.TestCase):
    def test_excluded_initializer_is_kept(self):
        model = make_model(
            excluded=np.zeros(100, dtype=np.float32),
            dense=np.ones(100, dtype=np.float32),
        )

        convert_initializers(model, {"excluded"}, sparsity_threshold=0.5, tolerance=1e-6)

        self.assertEqual([i.name for i in model.graph.initializer], ["excluded", "dense"])
        self.assertEqual(len(model.graph.sparse_initializer), 0)

    def test_tolerance_applies_to_floating_point_values(self):
        for dtype in (np.float16, np.float32, np.float64):
            with self.subTest(dtype=dtype.__name__):
                data = np.full(100, 0.001, dtype=dtype)
                data[3] = 1.0
                data[7] = -2.0
                model = make_model(weight=data)

                convert_initializers(model, set(), sparsity_threshold=0.5, tolerance=0.01)

                self.assertEqual(len(model.graph.sparse_initializer), 1)
                sparse = model.graph.sparse_initializer[0]
                np.testing.assert_array_equal(numpy_helper.to_array(sparse.values), np.array([1, -2], dtype=dtype))
                np.testing.assert_array_equal(numpy_helper.to_array(sparse.indices), [3, 7])

    def test_nan_is_kept_and_tolerance_boundary_is_dropped(self):
        for dtype in (np.float16, np.float32, np.float64):
            with self.subTest(dtype=dtype.__name__):
                data = np.zeros(100, dtype=dtype)
                data[2] = 0.5
                data[5] = -0.5
                data[8] = np.nan
                data[9] = 0.75
                model = make_model(weight=data)

                convert_initializers(model, set(), sparsity_threshold=0.5, tolerance=0.5)

                self.assertEqual(len(model.graph.sparse_initializer), 1)
                sparse = model.graph.sparse_initializer[0]
                np.testing.assert_array_equal(
                    numpy_helper.to_array(sparse.values), np.array([np.nan, 0.75], dtype=dtype)
                )
                np.testing.assert_array_equal(numpy_helper.to_array(sparse.indices), [8, 9])


if __name__ == "__main__":
    unittest.main()
