import tempfile
import unittest
from pathlib import Path

from kasparov_academy import training_lab


class TrainingLabTests(unittest.TestCase):
    def test_experiment_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset"
            dataset.mkdir()
            (dataset / "train.jsonl").write_text('{"fen":"test"}\n', encoding="utf-8")
            (dataset / "manifest.json").write_text('{"games":2}\n', encoding="utf-8")
            db = root / "runtime" / "experiments.sqlite3"
            config = {"architecture": "test-cnn", "seed": 42}
            experiment_id = training_lab.start_experiment(db, config, dataset)
            row = {
                "epoch": 1, "train_loss": 1.2, "train_accuracy": 0.7,
                "validation_loss": 1.4, "validation_accuracy": 0.6,
            }
            training_lab.record_epoch(
                db, experiment_id, row, 2.0, 100, 0.001,
                {"parameter_count": 123, "gradient_norm": 0.5,
                 "gradient_max": 0.2, "weight_mean": 0.01,
                 "weight_std": 0.1, "weight_min": -0.5,
                 "weight_max": 0.5, "layers": []},
            )
            detail = training_lab.experiment_detail(db, experiment_id)
            self.assertEqual(detail["experiment"]["id"], experiment_id)
            self.assertEqual(len(detail["history"]), 1)
            self.assertAlmostEqual(detail["history"][0]["generalization_gap"], 0.1)
            self.assertEqual(detail["experiment"]["config"], config)
            training_lab.finish_experiment(db, experiment_id, "completed", 1, 0.6, 1.4, "model.pt")
            self.assertEqual(training_lab.list_experiments(db)[0]["state"], "completed")

    def test_fingerprint_changes_when_dataset_file_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            item = folder / "train.jsonl"
            item.write_text("first", encoding="utf-8")
            first = training_lab.file_fingerprint(folder)
            item.write_text("second", encoding="utf-8")
            second = training_lab.file_fingerprint(folder)
            self.assertNotEqual(first, second)

    def test_metric_explanations_are_educational(self):
        explanation = training_lab.explain_metric("validation_accuracy")
        self.assertIn("não é Elo", explanation["description"])


if __name__ == "__main__":
    unittest.main()
