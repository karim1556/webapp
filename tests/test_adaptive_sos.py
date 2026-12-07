import unittest

from ml.adaptive_sos import fit_adaptive


class AdaptiveSosTests(unittest.TestCase):
    def test_new_day_updates_model_only_after_leaving_a_later_day_for_testing(self):
        examples = [(1, (0, 0, 0)), (2, (0, 0, 0)), (3, (0, 0, 0))]
        self.assertIsNone(fit_adaptive(examples))
        first = fit_adaptive(examples + [(4, (4, 0, 0))])
        self.assertEqual(first["prototype"], (0, 0, 0))
        updated = fit_adaptive(examples + [(4, (4, 0, 0)), (5, (0, 0, 0))])
        self.assertGreater(updated["prototype"][0], 0)
        self.assertEqual(updated["training_days"], 4)

    def test_combination_requires_extra_hits_without_too_many_extra_flags(self):
        from ml.adaptive_sos import validate_combination

        prototype = (1, 0, 0)
        far = (8, 0, 0)
        marked = [(prototype, False), (far, True), (far, True)]
        clean = [(far, False)] * 10
        self.assertTrue(validate_combination(prototype, marked, clean)["enabled"])
        self.assertFalse(validate_combination(prototype, marked[:2], clean)["enabled"])
        self.assertFalse(validate_combination(prototype, marked, clean[:8] + [(prototype, False)] * 2)["enabled"])
        self.assertFalse(validate_combination(prototype, [(p, True) for p, _ in marked], clean)["enabled"])

    def test_fixed_pulse_threshold_uses_training_values_and_checks_later_windows(self):
        from ml.adaptive_sos import learn_pulse_threshold

        train = [(1, 70, 92), (2, 72, 94), (3, 69, 96)]
        self.assertEqual(learn_pulse_threshold(train, [94, 96, 95], [80] * 10),
                         {"bpm": 94.0, "direction": "above"})
        self.assertIsNone(learn_pulse_threshold(train, [94, 96, 95], [95] * 10))
        self.assertIsNone(learn_pulse_threshold(train, [91, 90, 95], [80] * 10))

    def test_breathing_summaries_exclude_firmware_fallback_values(self):
        from datetime import datetime, timedelta, timezone
        from ml.adaptive_sos import threshold_window_value

        start = datetime.now(timezone.utc)
        rows = [{"ts": (start + timedelta(seconds=2 * i)).isoformat(),
                 "finger_detected": True, "heart_rate": 75, "respiration_rate": 20}
                for i in range(25)]
        self.assertEqual(threshold_window_value(rows, "respiration_rate"), 20)
        for row in rows[:6]:
            row["respiration_rate"] = 16
        self.assertIsNone(threshold_window_value(rows, "respiration_rate"))
