from datetime import datetime, timedelta, timezone
import unittest

import numpy as np

from ml.synthetic_wearable import DEVICE_FIELDS, simulate_session
from ml.train_synthetic_wearables import choose_cutoff, feature_names, window_vector


class SyntheticWearableTests(unittest.TestCase):
    def test_devices_have_separate_fields_and_synthetic_marks_are_not_labels(self):
        for device in ("device_2", "device_1"):
            session = list(simulate_session(
                device, np.random.default_rng(490), "fake-wearer", "test", "marked_pattern",
            ))
            self.assertTrue(all(row["simulated"] is True for row in session))
            self.assertTrue(any(row["synthetic_episode_active"] for row in session))
            self.assertTrue(set(DEVICE_FIELDS[device]) <= session[0].keys())
        self.assertNotIn("spo2", DEVICE_FIELDS["device_1"])
        self.assertNotIn("emg_tone", DEVICE_FIELDS["device_2"])
        self.assertTrue(all(row["button_pressed"] is None for row in session))

    def test_model_features_exclude_metadata_and_abstain_on_contact_loss(self):
        time = datetime(2030, 1, 1, tzinfo=timezone.utc)
        rows = [{"ts": (time + timedelta(seconds=index * 2)).isoformat(),
                 "finger_detected": True, "heart_rate": 72, "hrv_ms": 40}
                for index in range(50)]
        base = window_vector("device_1", rows[:25], rows[25:])
        self.assertEqual(len(base), len(feature_names("device_1")))
        self.assertEqual(base[0], 72)
        for row in rows:
            row.update(button_pressed=True, simulated=True, split="challenge", synthetic_episode_active=1)
        np.testing.assert_allclose(base, window_vector("device_1", rows[:25], rows[25:]), equal_nan=True)
        rows[-3]["finger_detected"] = False
        rows[-2]["finger_detected"] = False
        rows[-1]["finger_detected"] = False
        self.assertIsNone(window_vector("device_1", rows[:25], rows[25:]))

    def test_threshold_is_calibrated_only_against_inactive_simulation_windows(self):
        scores = np.array([0.1, 0.2, 0.3, 0.98])
        labels = np.array([0, 0, 0, 1])
        self.assertGreater(choose_cutoff(scores, labels), 0.3)
        self.assertLess(choose_cutoff(scores, labels), 0.98)
