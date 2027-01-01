import unittest

import torch

from efficientvit.apps.metrics.inception_score.inception_score import inception_score_features_to_metric


class InceptionScoreTest(unittest.TestCase):
    def test_absent_class_does_not_change_score(self):
        logits = torch.tensor([[2.0, 1.0], [1.0, 2.0], [3.0, 1.0], [2.0, 4.0]])
        expected = inception_score_features_to_metric(logits, splits=2, shuffle=False)

        for value in (-1000.0, -float("inf")):
            with self.subTest(value=value):
                extra = torch.full((len(logits), 1), value)
                actual = inception_score_features_to_metric(torch.cat((logits, extra), dim=1), splits=2, shuffle=False)
                for key in expected:
                    self.assertAlmostEqual(actual[key], expected[key])

    def test_disjoint_predictions(self):
        logits = torch.tensor([[1000.0, 0.0], [0.0, 1000.0]])
        result = inception_score_features_to_metric(logits, splits=1)
        self.assertAlmostEqual(result["inception_score_mean"], 2.0)
        self.assertAlmostEqual(result["inception_score_std"], 0.0)
