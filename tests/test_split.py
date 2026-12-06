import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from graftcount.data import MallDataset


def write_frame(directory, stem, value):
    Image.fromarray(np.full((32, 32), value, dtype=np.uint8)).save(directory / f"{stem}.jpg")
    np.save(directory / "gt_points" / f"{stem}.npy", np.asarray([[4.0, 4.0]], dtype=np.float32))


def build(tmp):
    root = Path(tmp)
    train = root / "train_data" / "1"
    test = root / "test_data" / "2"
    for directory in (train, test):
        (directory / "gt_points").mkdir(parents=True)
    for stem, value in (
        ("0001", 10),
        ("0717", 30),
        ("0718", 50),
        ("0719", 60),
        ("0720", 70),
        ("0721", 90),
        ("0800", 95),
    ):
        write_frame(train, stem, value)
    write_frame(train, "0801", 100)  # Must not enter the training range.
    for stem, value in (("0801", 110), ("0802", 130), ("2000", 150)):
        write_frame(test, stem, value)
    write_frame(test, "0800", 170)  # Must not enter the test range.
    return root


class MallSplitCheck(unittest.TestCase):
    def test_default_uses_all_800_training_frames_and_has_no_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = build(tmp)
            training = MallDataset(root, "train")
            testing = MallDataset(root, "test")
            self.assertEqual(
                [p.stem for p in training.frames],
                ["0001", "0717", "0718", "0719", "0720", "0721", "0800"],
            )
            self.assertEqual([p.stem for p in testing.frames], ["0801", "0802", "2000"])
            # Without the holdout flag there is no validation split to select on.
            with self.assertRaisesRegex(ValueError, "holdout"):
                MallDataset(root, "val")
            # Boundary replication keeps a clip inside its contiguous block: 0717-0720
            # are consecutive ids, 0001 and 0800 stand alone.
            np.testing.assert_allclose(
                training[0]["frames"][:, 0, 0, 0], np.array([10, 10, 10]) / 255
            )
            np.testing.assert_allclose(
                training[2]["frames"][:, 0, 0, 0], np.array([30, 50, 60]) / 255
            )
            np.testing.assert_allclose(
                testing[2]["frames"][:, 0, 0, 0], np.array([150, 150, 150]) / 255
            )

    def test_holdout_validation_switches_to_718_train_and_721_to_800_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = build(tmp)
            training = MallDataset(root, "train", holdout_validation=True)
            validation = MallDataset(root, "val", holdout_validation=True)
            testing = MallDataset(root, "test", holdout_validation=True)
            self.assertEqual([p.stem for p in training.frames], ["0001", "0717", "0718"])
            self.assertEqual([p.stem for p in validation.frames], ["0721", "0800"])
            self.assertEqual([p.stem for p in testing.frames], ["0801", "0802", "2000"])
            assigned = {p.stem for split in (training, validation, testing) for p in split.frames}
            self.assertNotIn("0719", assigned)  # the 2-frame gap
            self.assertNotIn("0720", assigned)
            # 0717 and 0718 stay one contiguous block, so index 2 sees both.
            np.testing.assert_allclose(
                training[2]["frames"][:, 0, 0, 0], np.array([30, 50, 50]) / 255
            )
            np.testing.assert_allclose(
                validation[0]["frames"][:, 0, 0, 0], np.array([90, 90, 90]) / 255
            )

    def test_the_holdout_costs_exactly_the_validation_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = build(tmp)
            full = MallDataset(root, "train")
            held = MallDataset(root, "train", holdout_validation=True)
            self.assertEqual(len(full) - len(held), 4)  # 0719, 0720, 0721, 0800


if __name__ == "__main__":
    unittest.main()
