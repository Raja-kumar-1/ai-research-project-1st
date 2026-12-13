import unittest

import torch

from data import generate_dataset
from models import CNNClassifier, CNNLSTMClassifier, LSTMClassifier


class DatasetTests(unittest.TestCase):
    def test_generation_is_reproducible_and_balanced(self) -> None:
        first = generate_dataset(20, seed=7)
        second = generate_dataset(20, seed=7)

        self.assertTrue(torch.equal(first[0], second[0]))
        self.assertTrue(torch.equal(first[1], second[1]))
        self.assertEqual(first[0].shape, (20, 80))
        self.assertEqual(first[1].bincount().tolist(), [10, 10])

    def test_invalid_dataset_dimensions_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            generate_dataset(1)
        with self.assertRaises(ValueError):
            generate_dataset(2, sequence_length=21)


class ModelTests(unittest.TestCase):
    def test_all_models_return_two_class_logits(self) -> None:
        sequences = torch.randn(4, 80)
        for model in (CNNClassifier(), LSTMClassifier(), CNNLSTMClassifier()):
            with self.subTest(model=type(model).__name__):
                self.assertEqual(model(sequences).shape, (4, 2))


if __name__ == "__main__":
    unittest.main()
