import unittest

from cifar_hf_agent import CIFARHFInferenceAgent, Prediction, format_predictions


class SelectorTests(unittest.TestCase):
    def test_select_single_index(self):
        agent = CIFARHFInferenceAgent("/tmp/data", "model")
        self.assertEqual(agent._select_indices(dataset_len=100, index=7), [7])

    def test_select_range(self):
        agent = CIFARHFInferenceAgent("/tmp/data", "model")
        self.assertEqual(agent._select_indices(dataset_len=10, index_range="2:6"), [2, 3, 4, 5])

    def test_selector_rejects_multiple_modes(self):
        agent = CIFARHFInferenceAgent("/tmp/data", "model")
        with self.assertRaises(RuntimeError):
            agent._select_indices(dataset_len=10, index=1, all_items=True)

    def test_default_selection_is_first_item(self):
        agent = CIFARHFInferenceAgent("/tmp/data", "model")
        self.assertEqual(agent._select_indices(dataset_len=10), [0])


class FormattingTests(unittest.TestCase):
    def test_format_predictions(self):
        predictions = [
            Prediction(
                index=3,
                predicted_label="cat",
                predicted_id=5,
                confidence=0.9321,
                expected_label="cat",
                expected_id=5,
                top_k=[
                    {"class_id": 5, "label": "cat", "confidence": 0.9321},
                    {"class_id": 3, "label": "dog", "confidence": 0.0555},
                ],
            )
        ]

        text = format_predictions(predictions)
        self.assertIn("dataset_index=3", text)
        self.assertIn("Predicted: cat (5)", text)
        self.assertIn("top1: cat (5)", text)


if __name__ == "__main__":
    unittest.main()
