from contextlib import ExitStack
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from app import create_app


class LiveFreshnessTests(unittest.TestCase):
    def setUp(self):
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        self.client = create_app().test_client()
        session = {"user_id": 1, "access_token": "test-token"}
        contexts.enter_context(patch("app.session_record", return_value=session))
        contexts.enter_context(patch("routes.dashboard.session_record", return_value=session))
        self.user = contexts.enter_context(patch("database.get_user_by_id", return_value={
            "id": 1, "username": "Patient", "email": "patient@example.test", "device_id": None,
        }))

    def test_offline_source_returns_no_last_known_measurements(self):
        old = datetime.now(timezone.utc) - timedelta(minutes=2)
        with patch("routes.dashboard.telemetry", return_value=[
            {"id": 1, "ts": old.isoformat(), "finger_detected": True, "heart_rate": 103},
        ]):
            data = self.client.get("/api/live").get_json()
        self.assertEqual(data["status"], "offline")
        self.assertEqual(data["samples"], [])
        self.assertNotIn("reading", data)

    def test_fresh_reconnection_does_not_send_prior_session_samples(self):
        now = datetime.now(timezone.utc)
        samples = [
            {"id": key, "ts": (now - timedelta(seconds=age)).isoformat()}
            for key, age in [(3, 1), (2, 4), (1, 90)]
        ]
        with patch("routes.dashboard.telemetry", return_value=samples):
            data = self.client.get("/api/live?limit=200").get_json()
        self.assertEqual(data["status"], "ok")
        self.assertGreater(data["fresh_for_ms"], 0)
        self.assertEqual([row["id"] for row in data["samples"]], [2, 3])

    def test_research_score_uses_pulse_windows_and_keeps_sos_separate(self):
        now = datetime.now(timezone.utc)
        samples = [
            {"id": i, "ts": (now - timedelta(seconds=(49 - i) * 2)).isoformat(),
             "finger_detected": True, "heart_rate": 70 if i < 25 else 80,
             "button_pressed": i >= 42, "pain_index": 88, "vas_score": 8.8, "pain_status": "SEVERE"}
            for i in reversed(range(50))
        ]
        research_model = {"weights": [0.2, 0, 0], "threshold": 0.7}
        with patch("routes.dashboard.telemetry", return_value=samples), \
             patch("routes.dashboard.load_model", return_value=research_model) as load:
            data = self.client.get("/api/live?limit=200").get_json()
        load.assert_called_once_with("device_2")
        self.assertNotIn("pain_index", data["reading"])
        self.assertNotIn("vas_score", data["reading"])
        self.assertNotIn("pain_status", data["reading"])
        self.assertEqual(data["signal_assessment"]["score"], 0.8808)
        self.assertEqual(data["signal_assessment"]["validation_status"], "research_only")
        self.assertEqual([row["id"] for row in data["samples"] if row["pain_mark"]], [42])

    def test_learning_counts_marks_and_rejects_unclean_examples(self):
        now = datetime.now(timezone.utc)
        clean = [{"ts": (now - timedelta(seconds=2 * (50 - i))).isoformat(),
                  "heart_rate": 72, "finger_detected": True} for i in range(50)]
        events = [{"id": 51, "occurred_at": now.isoformat()},
                  {"id": 25, "occurred_at": (now - timedelta(days=1)).isoformat()}]
        with patch("routes.dashboard.hardware_events", return_value=events), \
             patch("routes.dashboard.telemetry", side_effect=[clean[::-1], []]) as telemetry:
            data = self.client.get("/api/learning-readiness?source=supabase").json
        self.assertEqual(data, {"marks": 2, "checked": 2, "usable": 1, "usable_days": 1, "adaptive": None, "pulse_threshold": None, "sensor_thresholds": {}})
        self.assertEqual(telemetry.call_args_list[0].kwargs["before"], (now.isoformat(), 51))
        self.assertEqual(self.client.get("/api/learning-readiness?source=firebase").status_code, 404)

    def test_validated_adaptive_model_can_add_a_live_flag(self):
        from time import monotonic
        from routes.dashboard import _adaptive_live

        now = datetime.now(timezone.utc)
        samples = [{"id": i, "ts": (now - timedelta(seconds=(49 - i) * 2)).isoformat(),
                    "heart_rate": 72, "finger_detected": True} for i in reversed(range(50))]
        key = (self.client.application, 1, "C6525")
        _adaptive_live[key] = (monotonic() + 60, now - timedelta(days=1), (0, 0, 0))
        self.addCleanup(_adaptive_live.pop, key, None)
        with patch("routes.dashboard.telemetry", return_value=samples), \
             patch("routes.dashboard.load_model", return_value={"weights": [0.2, 0, 0], "threshold": 0.7}):
            data = self.client.get("/api/live?limit=200").json
        self.assertEqual(data["signal_assessment"]["flag_source"], "adaptive")
        self.assertEqual(data["samples"][-1]["research_signal_status"], "above")

    def test_archive_account_polls_default_live_device_without_archive_fallback(self):
        self.user.return_value.update(device_id="P001", app_metadata={"neurosync_demo_patient": "P001"})
        with patch("routes.dashboard.telemetry", return_value=[]) as telemetry, patch("routes.dashboard._archive_profile") as profile:
            data = self.client.get("/api/live").get_json()
            html = self.client.get("/dashboard").get_data(as_text=True)
        self.assertEqual(data["status"], "no_data")
        self.assertEqual(data["samples"], [])
        self.assertNotIn("reading", data)
        self.assertIn("Open Signal History", html)
        self.assertIn('data-live-source="true"', html)
        self.assertIn('data-field="finger_detected">—', html)
        self.assertIn('data-field="heart_rate">—', html)
        self.assertIn('id="signalResearchChart"', html)
        self.assertIn('No live readings', html)
        telemetry.assert_called_once_with("C6525", "test-token", limit=1)
        profile.assert_not_called()

    def test_device_override_and_clearing_it(self):
        html = self.client.get("/settings").get_data(as_text=True)
        self.assertIn('placeholder="C6525"', html)
        with self.client.session_transaction() as session:
            token = session["csrf_token"]
        with patch("database.update_device_id") as save:
            for entered, expected in (("CUSTOM-1", "CUSTOM-1"), ("", None)):
                response = self.client.post("/settings", data={"device_id": entered, "csrf_token": token})
                self.assertEqual(response.status_code, 302)
                save.assert_called_with(1, expected)
        self.user.return_value["device_id"] = "CUSTOM-1"
        with patch("routes.dashboard.telemetry", return_value=[]) as telemetry:
            self.assertEqual(self.client.get("/api/live").json["device_id"], "CUSTOM-1")
            telemetry.assert_called_once_with("CUSTOM-1", "test-token", limit=1)

    def test_expert_with_role_only_can_open_roster_and_regular_patient_history(self):
        subject = "2f2b31b1-dd0f-416d-a403-bf8a295309e2"
        patient = {"id": None, "supabase_id": subject, "username": "New Account", "device_id": None}
        url = f"/expert/patients/{subject}"
        self.assertEqual(self.client.get(url + "/recordings").status_code, 403)
        self.user.return_value["app_metadata"] = {"neurosync_doctor": True}
        with patch("database.get_live_patients", return_value=[patient]), \
             patch("routes.dashboard.archive.expert_profiles", return_value=[]), \
             patch("routes.dashboard.telemetry", return_value=[]):
            self.assertIn("New Account", self.client.get("/expert").get_data(as_text=True))
            self.assertIn("C6525", self.client.get(url + "/history").get_data(as_text=True))
            self.assertEqual(self.client.get(url + "/recordings").json["device_id"], "C6525")
