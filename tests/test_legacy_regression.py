import unittest

import numpy as np

from DynED import MLDynED, TwoStageMLDynED


class LegacyRegressionTests(unittest.TestCase):
    def test_both_public_models_remain_available(self):
        self.assertIsNot(MLDynED, TwoStageMLDynED)
        rng = np.random.default_rng(12)
        X = rng.normal(size=(20, 3))
        Y = (rng.random((20, 3)) < 0.3).astype(int)
        np.random.seed(12)
        model = MLDynED(
            n_labels=3,
            pool_size=3,
            active_size=2,
            window_size=20,
            use_feature_label_subspaces=False,
        )
        model.fit(X, Y, show_progress=False)
        prediction = model.predict(X[0])
        self.assertEqual(len(prediction), 3)
        self.assertEqual(model.last_prediction_scores.shape, (3,))
        model.learn_one(X[0], Y[0], y_pred=prediction)
        self.assertEqual(model._sample_counter, 1)


if __name__ == "__main__":
    unittest.main()
