from datetime import datetime, timedelta, timezone
import unittest

from ml.signal_threshold import WINDOW_SIZE, window_features, score_windows


MODEL = {"weights": [0.2, 0.0, 0.0], "threshold": 0.6}
START = datetime(2026, 12, 3, tzinfo=timezone.utc)


def packets(count, bpm=70):
    return [
        {"ts": (START + timedelta(seconds=2 * index)).isoformat(), "heart_rate": bpm,
         "finger_detected": True, "id": index}
        for index in range(count)
    ]


class SignalThresholdTests(unittest.TestCase):
    def test_score_uses_a_prior_window_and_never_looks_ahead(self):
        rows = packets(WINDOW_SIZE * 2 + 1)
        for row in rows[WINDOW_SIZE:WINDOW_SIZE * 2]:
            row["heart_rate"] = 80
        rows[-1]["heart_rate"] = 0
        scores = score_windows(rows, MODEL)
        self.assertEqual(scores[WINDOW_SIZE - 1]["status"], "collecting")
        self.assertEqual(scores[-2], score_windows(rows[:-1], MODEL)[-1])
        self.assertEqual(scores[-2]["status"], "above")
        self.assertIsNone(scores[-1]["score"])

    def test_small_number_of_bad_packets_do_not_drive_window_features(self):
        rows = packets(WINDOW_SIZE)
        rows[6]["heart_rate"] = 650
        rows[7]["finger_detected"] = False
        rows[7]["heart_rate"] = 130
        self.assertEqual(window_features(rows), (70.0, 0.0, 0.0))

    def test_contact_gap_or_active_haptic_invalidates_window(self):
        rows = packets(WINDOW_SIZE)
        for row in rows[7:11]:
            row["finger_detected"] = False
        self.assertIsNone(window_features(rows))
        rows = packets(WINDOW_SIZE)
        rows[10]["haptic_active"] = True
        self.assertIsNone(window_features(rows))
        rows = packets(WINDOW_SIZE)
        rows[-1]["ts"] = (START + timedelta(minutes=4)).isoformat()
        self.assertIsNone(window_features(rows))

    def test_reference_skips_a_bad_window_and_never_crosses_a_reconnection(self):
        rows = packets(75)
        for row in rows[25:50]:
            row["haptic_active"] = True
        for row in rows[50:]:
            row["heart_rate"] = 80
        self.assertEqual(score_windows(rows, MODEL)[-1]["status"], "above")
        for index, row in enumerate(rows[50:]):
            row["ts"] = (START + timedelta(seconds=200 + 2 * index)).isoformat()
        self.assertEqual(score_windows(rows, MODEL)[-1]["status"], "collecting")
