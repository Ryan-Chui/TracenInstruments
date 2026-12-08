"""Every scan the dashboard offers must go down the one capture path.

The access scan, the scanner test and enrollment all reach
``capture.capture_cloud``, which builds the harness command in one place, so
a change to the scanning pipeline reaches all three. These tests fail if any
route grows a capture path of its own.
"""

import unittest
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

import app as dashboard_app
import capture
import database
import recognition


def a_cloud(count=5000, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.05, (count, 3)) + [0.0, 0.0, 0.6]


class SharedCapturePathTests(unittest.TestCase):
    def setUp(self):
        capture.configure("color_stripes", camera=0)
        self.client = dashboard_app.app.test_client()

    def tearDown(self):
        capture.set_camera_roi(None)

    def sign_in_as_admin(self):
        """Enrollment sits behind the admin gate; the scan routes do not."""
        if not dashboard_app.app.secret_key:
            dashboard_app.app.secret_key = "test-only"
            self.addCleanup(setattr, dashboard_app.app, "secret_key", None)
        with self.client.session_transaction() as browser_session:
            browser_session["is_admin"] = True

    def run_route(self, call, cloud=None):
        """Call a route with the rig stood in for, the dashboard's own code intact.

        Only ``capture.capture_cloud`` is replaced, so the route has to reach
        it through the real ``capture_clouds`` for the call to be recorded.
        """
        with ExitStack() as stack:
            stack.enter_context(patch.object(dashboard_app, "stop_camera_feed"))
            stack.enter_context(patch.object(capture, "release_projector_blank"))
            stack.enter_context(
                patch.object(capture, "detect_roi", return_value=(10, 20, 300, 200))
            )
            captured = stack.enter_context(
                patch.object(
                    capture, "capture_cloud",
                    return_value=a_cloud() if cloud is None else cloud,
                )
            )
            response = call()
        return response, captured

    def test_the_access_scan_captures_through_the_shared_call(self):
        with patch.object(recognition, "identify") as identify, patch.object(
            recognition, "display_points", return_value=[]
        ), patch.object(recognition, "thresholds", return_value={}), patch.object(
            database, "add_scan", return_value=1
        ):
            identify.return_value.name = None
            identify.return_value.closest = None
            identify.return_value.decision = "reject_unknown"
            identify.return_value.score = 0.1
            identify.return_value.live = 0.9
            response, captured = self.run_route(
                lambda: self.client.post("/api/scan")
            )

        self.assertEqual(response.status_code, 200)
        captured.assert_called_once_with()

    def test_the_scanner_test_captures_through_the_shared_call(self):
        with patch.object(recognition, "display_points", return_value=[]), \
             patch.object(recognition, "face_found", return_value=True):
            response, captured = self.run_route(
                lambda: self.client.post("/api/scan/test")
            )

        self.assertEqual(response.status_code, 200)
        captured.assert_called_once_with()
        self.assertEqual(response.get_json()["n_points"], 5000)
        self.assertTrue(response.get_json()["face_found"])

    def test_enrollment_captures_through_the_shared_call(self):
        user_id = database.add_user("Test Person", "tester")
        self.addCleanup(database.delete_user, user_id)
        self.sign_in_as_admin()

        with patch.object(recognition, "enroll", return_value=5), \
             patch.object(recognition, "enroll_scan_count", return_value=3):
            response, captured = self.run_route(
                lambda: self.client.post(f"/api/users/{user_id}/enroll")
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(captured.call_count, 3)


class ScannerTestRouteTests(unittest.TestCase):
    def setUp(self):
        capture.configure("color_stripes", camera=0)
        self.client = dashboard_app.app.test_client()

    def tearDown(self):
        capture.set_camera_roi(None)

    def test_reports_a_scan_with_no_face_in_it_as_such(self):
        with patch.object(dashboard_app, "stop_camera_feed"), \
             patch.object(capture, "release_projector_blank"), \
             patch.object(capture, "detect_roi", return_value=(10, 20, 300, 200)), \
             patch.object(capture, "capture_cloud", return_value=a_cloud()), \
             patch.object(recognition, "display_points", return_value=[]), \
             patch.object(recognition, "face_found", return_value=False):
            response = self.client.post("/api/scan/test")

        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.get_json()["face_found"])

    def test_records_nothing_and_decides_nothing(self):
        with patch.object(dashboard_app, "stop_camera_feed"), \
             patch.object(capture, "release_projector_blank"), \
             patch.object(capture, "detect_roi", return_value=(10, 20, 300, 200)), \
             patch.object(capture, "capture_cloud", return_value=a_cloud()), \
             patch.object(recognition, "display_points", return_value=[]), \
             patch.object(recognition, "face_found", return_value=True), \
             patch.object(database, "add_scan") as add_scan, \
             patch.object(recognition, "identify") as identify:
            response = self.client.post("/api/scan/test")

        add_scan.assert_not_called()
        identify.assert_not_called()
        self.assertNotIn("decision", response.get_json())
        self.assertNotIn("access", response.get_json())

    def test_reports_a_capture_failure_rather_than_crashing(self):
        with patch.object(dashboard_app, "stop_camera_feed"), \
             patch.object(capture, "release_projector_blank"), \
             patch.object(capture, "detect_roi", return_value=(10, 20, 300, 200)), \
             patch.object(
                 capture, "capture_cloud",
                 side_effect=capture.ScannerError("no projector"),
             ):
            response = self.client.post("/api/scan/test")

        self.assertEqual(response.status_code, 503)
        self.assertIn("no projector", response.get_json()["error"])

    def test_releases_the_scan_lock_after_a_failure(self):
        with patch.object(dashboard_app, "stop_camera_feed"), \
             patch.object(capture, "release_projector_blank"), \
             patch.object(capture, "detect_roi", return_value=(10, 20, 300, 200)), \
             patch.object(
                 capture, "capture_cloud",
                 side_effect=capture.ScannerError("no projector"),
             ):
            self.client.post("/api/scan/test")

        self.assertTrue(dashboard_app.scan_lock.acquire(blocking=False))
        dashboard_app.scan_lock.release()

    def test_turns_away_a_test_while_the_scanner_is_busy(self):
        self.assertTrue(dashboard_app.scan_lock.acquire(blocking=False))
        try:
            response = self.client.post("/api/scan/test")
        finally:
            dashboard_app.scan_lock.release()

        self.assertEqual(response.status_code, 409)


if __name__ == "__main__":
    unittest.main()
