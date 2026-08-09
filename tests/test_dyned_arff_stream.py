import os
import tempfile
import unittest

import numpy as np

from dyned_arff_stream import inspect_arff_schema, iter_arff_rows


class ArffStreamTests(unittest.TestCase):
    def _file(self, text):
        handle = tempfile.NamedTemporaryFile(
            mode="w", suffix=".arff", delete=False, encoding="utf-8"
        )
        handle.write(text)
        handle.close()
        self.addCleanup(lambda: os.path.exists(handle.name) and os.unlink(handle.name))
        return handle.name

    def test_dense_relation_metadata_numeric_nominal_and_missing(self):
        path = self._file("""
@relation 'toy -C -2'
@attribute amount numeric
@attribute colour {red,blue}
@attribute label0 {0,1}
@attribute label1 {0,1}
@data
2.5,blue,1,0
?,red,0,1
""")
        schema = inspect_arff_schema(path)
        self.assertEqual(schema.label_names, ("label0", "label1"))
        self.assertEqual(schema.feature_names, ("amount", "colour"))
        self.assertFalse(schema.all_features_binary)
        rows = list(iter_arff_rows(path, schema))
        np.testing.assert_array_equal(rows[0][0], [2.5, 1.0])
        np.testing.assert_array_equal(rows[0][1], [1, 0])
        np.testing.assert_array_equal(rows[1][0], [0.0, 0.0])

    def test_positive_relation_count_places_labels_first(self):
        path = self._file("""
@relation 'first-labels -C 2'
@attribute label0 {0,1}
@attribute label1 {0,1}
@attribute amount numeric
@data
1,0,2.5
""")
        schema = inspect_arff_schema(path)
        self.assertEqual(schema.label_names, ("label0", "label1"))
        self.assertEqual(schema.feature_names, ("amount",))
        row = next(iter_arff_rows(path, schema))
        np.testing.assert_array_equal(row[0], [2.5])
        np.testing.assert_array_equal(row[1], [1, 0])

    def test_sparse_rows_and_label_names(self):
        path = self._file("""
@relation sparse
@attribute x numeric
@attribute label_0 {0,1}
@attribute label_1 {0,1}
@data
{0 3.5, 2 1}
{1 1}
""")
        rows = list(iter_arff_rows(path))
        np.testing.assert_array_equal(rows[0][0], [3.5])
        np.testing.assert_array_equal(rows[0][1], [0, 1])
        np.testing.assert_array_equal(rows[1][0], [0.0])
        np.testing.assert_array_equal(rows[1][1], [1, 0])

    def test_invalid_label_is_rejected_during_iteration(self):
        path = self._file("""
@relation bad
@attribute x numeric
@attribute class1 {0,1}
@data
1,2
""")
        with self.assertRaises(ValueError):
            list(iter_arff_rows(path))

    def test_binary_feature_mode_is_available_from_schema(self):
        path = self._file("""
@relation 'binary -C -1'
@attribute bit0 {0,1}
@attribute bit1 {1,0}
@attribute label0 {0,1}
@data
0,1,1
""")
        self.assertTrue(inspect_arff_schema(path).all_features_binary)

    def test_dense_row_allows_one_trailing_empty_field(self):
        path = self._file("""
@relation 'trailing-comma -C -1'
@attribute amount numeric
@attribute label0 {0,1}
@data
2.5,1,
3.5,0
""")
        rows = list(iter_arff_rows(path))
        np.testing.assert_array_equal(rows[0][0], [2.5])
        np.testing.assert_array_equal(rows[0][1], [1])
        np.testing.assert_array_equal(rows[1][0], [3.5])
        np.testing.assert_array_equal(rows[1][1], [0])

    def test_dense_row_rejects_nonempty_surplus_field(self):
        path = self._file("""
@relation 'surplus -C -1'
@attribute amount numeric
@attribute label0 {0,1}
@data
2.5,1,surplus
""")
        with self.assertRaisesRegex(
            ValueError, "expected 2 values, received 3"
        ):
            list(iter_arff_rows(path))

    def test_dense_row_rejects_explicit_surplus_empty_field(self):
        path = self._file('''
@relation 'surplus-empty -C -1'
@attribute amount numeric
@attribute label0 {0,1}
@data
2.5,1,""
''')
        with self.assertRaisesRegex(
            ValueError, "expected 2 values, received 3"
        ):
            list(iter_arff_rows(path))

    def test_dense_row_rejects_multiple_trailing_empty_fields(self):
        path = self._file("""
@relation 'surplus-empty-fields -C -1'
@attribute amount numeric
@attribute label0 {0,1}
@data
2.5,1,,
""")
        with self.assertRaisesRegex(
            ValueError, "expected 2 values, received 4"
        ):
            list(iter_arff_rows(path))


if __name__ == "__main__":
    unittest.main()
