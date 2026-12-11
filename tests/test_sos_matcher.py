import unittest
from datetime import datetime, timedelta, timezone
import numpy as np
from ml.sos_matcher import features, apply_matcher


def packets():
    now = datetime.now(timezone.utc)
    return [dict(ts=(now-timedelta(seconds=2*(49-i))).isoformat(),
                 id=i, finger_detected=True, heart_rate=72, respiration_rate=15,
                 muscle_spasm_jerk=1, posture_score=10) for i in range(50)]


class MatcherTests(unittest.TestCase):
    def test_only_sensor_changes_are_inputs(self):
        rows = packets()
        initial = features(rows)
        self.assertIsNotNone(initial)
        for row in rows:
            row.update(button_pressed=True, battery_voltage=1, synthetic_episode_active=1,
                       scenario='marked_pattern', pain_index=90, sim_wearer='other')
        np.testing.assert_allclose(initial, features(rows), equal_nan=True)
        for row in rows[-8:]:
            row.update(respiration_rate=23, muscle_spasm_jerk=4)
        self.assertFalse(np.allclose(initial, features(rows), equal_nan=True))

    def test_missing_channels_preserve_pulse_result(self):
        rows = packets()
        for row in rows:
            row.pop('respiration_rate')
        self.assertIsNone(features(rows))
        before = [{'status':'above','score':0.77} for _ in rows]
        apply_matcher(rows, before, object())
        self.assertEqual(before[-1], {'status':'above','score':0.77})

    def test_bad_quality_abstains(self):
        rows = packets()
        self.assertIsNone(features(rows[:-1]))
        rows[20]['haptic_active'] = True
        self.assertIsNone(features(rows))
        rows[20]['haptic_active'] = False
        rows[-1]['finger_detected'] = False
        self.assertIsNone(features(rows))

class LiveMatcherTests(unittest.TestCase):
    def test_opt_in_device_two(self):
        from unittest.mock import patch
        from app import create_app
        app = create_app()
        app.config['SOS_MULTISENSOR'] = True
        client = app.test_client()
        session = dict(user_id=1,access_token='test')
        user = dict(id=1, username='test',email='test@example.test',device_id=None)
        with patch('app.session_record',return_value=session), \
             patch('routes.dashboard.session_record',return_value=session), \
             patch('database.get_user_by_id',return_value=user), \
             patch('routes.dashboard.telemetry',return_value=packets()[::-1]):
            def check(source):
                return client.get('/api/live?limit=50&source='+source).json['signal_assessment']
            self.assertEqual(check('supabase')['flag_source'],'multisensor')
            self.assertNotEqual(check('firebase').get('flag_source'),'multisensor')
            app.config['SOS_MULTISENSOR'] = False
            self.assertNotEqual(check('supabase').get('flag_source'),'multisensor')


class CausalTests(unittest.TestCase):
    def test_personal_flags_survive_and_future_packets_cannot_rewrite_scores(self):
        from ml.sos_matcher import load_matcher
        rows = packets()
        after = dict(rows[-1], ts=(datetime.now(timezone.utc)+timedelta(seconds=2)).isoformat(),
                     heart_rate=140, button_pressed=True)
        def score(data):
            result = [dict(status='below', score=0.2) for _ in data]
            apply_matcher(data, result, load_matcher())
            return result
        self.assertEqual(score(rows)[-1],score(rows+[after])[-2])
        original = [dict(status='above',flag_source='adaptive') for _ in rows]
        apply_matcher(rows,original,load_matcher())
        self.assertEqual(original[-1],dict(status='above',flag_source='adaptive'))
