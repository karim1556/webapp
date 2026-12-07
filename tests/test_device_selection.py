import unittest
from datetime import datetime, timedelta, timezone
from contextlib import ExitStack
from unittest.mock import patch

from app import create_app
from config import DEVICE_1_ID


class DeviceSelectionTests(unittest.TestCase):
    def setUp(self):
        contexts = ExitStack()
        self.addCleanup(contexts.close)
        self.client = create_app().test_client()
        auth = {"user_id": 1, "access_token": "test-token"}
        contexts.enter_context(patch("app.session_record", return_value=auth))
        contexts.enter_context(patch("routes.dashboard.session_record", return_value=auth))
        self.user = contexts.enter_context(patch("database.get_user_by_id", return_value={
            "id": 1, "username": "Patient", "email": "patient@example.test", "device_id": "PATIENT-2",
        }))

    def select(self, source):
        with self.client.session_transaction() as session:
            token = session["csrf_token"]
        return self.client.post("/dashboard/device", data={"source": source, "csrf_token": token})

    def test_switch_persists_and_routes_each_device_to_its_own_feed(self):
        html = self.client.get("/dashboard").get_data(as_text=True)
        self.assertIn('value="supabase" aria-pressed="true"', html)
        self.assertIn('value="firebase" aria-pressed="false"', html)
        self.assertEqual(self.select("firebase").status_code, 303)
        html = self.client.get("/dashboard").get_data(as_text=True)
        self.assertIn('value="firebase" aria-pressed="true"', html)
        self.assertIn('data-live-url="/api/live?source=firebase"', html)
        now = datetime.now(timezone.utc).isoformat()
        with patch("routes.dashboard.telemetry", return_value=[
            {"id": 1, "ts": now, "heart_rate": 76, "hrv_rmssd": 34, "finger_detected": True},
        ]) as telemetry, patch("routes.dashboard.load_model", return_value=None) as load:
            for device in ("PATIENT-2", "ANOTHER-DEVICE"):
                self.user.return_value["device_id"] = device
                reading = self.client.get("/api/live").json
                self.assertEqual(reading["status"], "ok")
                self.assertEqual(reading["reading"]["heart_rate"], 76)
                self.assertEqual(reading["reading"]["hrv_ms"], 34)
                self.assertEqual(reading["device_id"], DEVICE_1_ID)
            self.assertEqual([call.args for call in load.call_args_list], [("device_1",)] * 2)
            self.assertEqual([call.args[0] for call in telemetry.call_args_list], [DEVICE_1_ID] * 2)

            self.assertEqual(self.select("unknown").status_code, 400)
            self.assertEqual(self.select("supabase").status_code, 303)
            self.assertEqual(self.client.get("/api/live").json["device_id"], "ANOTHER-DEVICE")
            telemetry.assert_called_with("ANOTHER-DEVICE", "test-token", limit=1)

    def test_device_one_history_stays_on_the_shared_device(self):
        self.client.get("/dashboard")
        self.select("firebase")
        self.user.return_value["app_metadata"] = {"neurosync_demo_patient": "P001"}
        with patch("routes.dashboard._archive_profile") as archive, \
             patch("routes.dashboard.telemetry", return_value=[]) as telemetry, \
             patch("routes.dashboard.firebase_readings", return_value=[]) as firebase:
            html = self.client.get("/history").get_data(as_text=True)
            self.assertIn("Device 1", html)
            self.assertIn("Download CSV", html)
            self.assertEqual(self.client.get("/api/history").json, {"status": "ok", "data": [], "device_id": "Device 1"})
            self.assertEqual(self.client.get("/history.csv").status_code, 200)
            archive.assert_not_called()
            self.assertEqual([call.args[0] for call in telemetry.call_args_list], [DEVICE_1_ID] * 2)
            self.assertEqual(firebase.call_count, 2)

    def test_device_one_research_score_requires_its_own_clean_electrode_window(self):
        now = datetime.now(timezone.utc)
        rows = [{"id": index, "ts": (now - timedelta(seconds=(49 - index) * 2)).isoformat(),
                 "heart_rate": 72, "finger_detected": True, "button_pressed": index >= 42}
                for index in reversed(range(50))]
        with patch("routes.dashboard.telemetry", return_value=rows), \
             patch("routes.dashboard.load_model", return_value={"weights": [0.2, 0, 0], "threshold": 0.7}) as load:
            self.client.set_cookie("neurosync_wearable_source", "firebase")
            data = self.client.get("/api/live?limit=200").json
        load.assert_called_once_with("device_1")
        self.assertEqual(data["signal_assessment"]["score"], 0.5)
        self.assertTrue(all("pain_mark" not in row for row in data["samples"]))
