"""Every scan the dashboard offers must go down the one capture path.

The access scan, the scanner test and enrollment all reach
``capture.capture_cloud``, which builds the harness command in one place, so
a change to the scanning pipeline reaches all three. These tests fail if any
route grows a capture path of its own.
"""

import tempfile
import time
import unittest
from pathlib import Path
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

    def align_a_face(self):
        """Stand in for someone holding still in front of the camera feed."""
        with dashboard_app.feed_lock:
            dashboard_app.feed_state["aligned_at"] = time.time()
        self.addCleanup(self.clear_alignment)

    def clear_alignment(self):
        with dashboard_app.feed_lock:
            dashboard_app.feed_state["aligned_at"] = 0.0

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
            self.align_a_face()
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
        self.align_a_face()

        with patch.object(recognition, "enroll", return_value=5), \
             patch.object(recognition, "enroll_scan_count", return_value=3):
            response, captured = self.run_route(
                lambda: self.client.post(f"/api/users/{user_id}/enroll")
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(captured.call_count, 3)


class AlignmentRequiredTests(unittest.TestCase):
    """A scan of a person waits for that person to be in position."""

    def setUp(self):
        capture.configure("color_stripes", camera=0)
        self.client = dashboard_app.app.test_client()
        self.clear_alignment()

    def tearDown(self):
        capture.set_camera_roi(None)
        self.clear_alignment()

    def clear_alignment(self):
        with dashboard_app.feed_lock:
            dashboard_app.feed_state["aligned_at"] = 0.0

    def set_aligned(self, seconds_ago):
        with dashboard_app.feed_lock:
            dashboard_app.feed_state["aligned_at"] = time.time() - seconds_ago

    def sign_in_as_admin(self):
        if not dashboard_app.app.secret_key:
            dashboard_app.app.secret_key = "test-only"
            self.addCleanup(setattr, dashboard_app.app, "secret_key", None)
        with self.client.session_transaction() as browser_session:
            browser_session["is_admin"] = True

    def rig(self):
        stack = ExitStack()
        stack.enter_context(patch.object(dashboard_app, "stop_camera_feed"))
        stack.enter_context(patch.object(capture, "release_projector_blank"))
        stack.enter_context(
            patch.object(capture, "detect_roi", return_value=(10, 20, 300, 200))
        )
        captured = stack.enter_context(
            patch.object(capture, "capture_cloud", return_value=a_cloud())
        )
        return stack, captured

    def test_enrollment_refuses_to_scan_nobody_in_particular(self):
        # The bug: enrollment started scanning as soon as the scan area was
        # found, so it took templates of whoever happened to be in front.
        user_id = database.add_user("Test Person", "tester")
        self.addCleanup(database.delete_user, user_id)
        self.sign_in_as_admin()

        stack, captured = self.rig()
        with stack, patch.object(recognition, "enroll", return_value=5):
            response = self.client.post(f"/api/users/{user_id}/enroll")

        self.assertEqual(response.status_code, 503)
        self.assertIn("aligned face", response.get_json()["error"])
        captured.assert_not_called()

    def test_the_access_scan_refuses_without_an_aligned_face(self):
        stack, captured = self.rig()
        with stack:
            response = self.client.post("/api/scan")

        self.assertEqual(response.status_code, 503)
        captured.assert_not_called()

    def test_the_scanner_test_does_not_need_a_face(self):
        # It reports whether the rig works, which is what you ask when
        # nothing can get it to see a face.
        stack, captured = self.rig()
        with stack, patch.object(recognition, "display_points", return_value=[]),              patch.object(recognition, "face_found", return_value=False):
            response = self.client.post("/api/scan/test")

        self.assertEqual(response.status_code, 200)
        captured.assert_called_once_with()

    def test_an_alignment_from_a_moment_ago_still_counts(self):
        # The page drops the alignment feed to show the scan feed, so the
        # alignment is always slightly stale when the request arrives.
        self.set_aligned(1.0)
        self.assertTrue(dashboard_app.face_aligned_recently())

    def test_a_stale_alignment_does_not_count(self):
        self.set_aligned(dashboard_app.ALIGNMENT_GRACE_SECONDS + 1.0)
        self.assertFalse(dashboard_app.face_aligned_recently())

    def test_a_face_that_has_never_aligned_does_not_count(self):
        self.assertFalse(dashboard_app.face_aligned_recently())

    def test_holding_still_long_enough_records_the_alignment(self):
        self.clear_alignment()
        dashboard_app.update_alignment(dashboard_app.ALIGNED_MESSAGE)
        # The first aligned frame only starts the clock.
        self.assertFalse(dashboard_app.face_aligned_recently())

        with dashboard_app.feed_lock:
            dashboard_app.feed_state["aligned_since"] = (
                time.time() - dashboard_app.ALIGNED_SECONDS - 0.1
            )
        dashboard_app.update_alignment(dashboard_app.ALIGNED_MESSAGE)

        self.assertTrue(dashboard_app.face_aligned_recently())

    def test_looking_away_starts_the_hold_again(self):
        with dashboard_app.feed_lock:
            dashboard_app.feed_state["aligned_since"] = (
                time.time() - dashboard_app.ALIGNED_SECONDS - 0.1
            )
        dashboard_app.update_alignment(dashboard_app.NO_FACE_MESSAGE)

        with dashboard_app.feed_lock:
            self.assertIsNone(dashboard_app.feed_state["aligned_since"])

    def test_placeholder_mode_needs_no_face(self):
        # There is no camera to align to, so the check would never pass.
        with patch.object(capture, "PLACEHOLDER", True),              patch.object(dashboard_app, "stop_camera_feed"),              patch.object(capture, "capture_cloud", return_value=a_cloud()):
            clouds = dashboard_app.capture_clouds(1)

        self.assertEqual(len(clouds), 1)

    def test_the_real_scanner_does_need_a_face(self):
        with patch.object(capture, "PLACEHOLDER", False),              patch.object(dashboard_app, "stop_camera_feed"),              patch.object(capture, "capture_cloud", return_value=a_cloud()):
            with self.assertRaisesRegex(capture.ScannerError, "aligned face"):
                dashboard_app.capture_clouds(1)


class EnrollmentScanCountTests(unittest.TestCase):
    """Enrollment runs a fixed number of scans and then stops."""

    def setUp(self):
        capture.configure("color_stripes", camera=0)
        self.client = dashboard_app.app.test_client()
        if not dashboard_app.app.secret_key:
            dashboard_app.app.secret_key = "test-only"
            self.addCleanup(setattr, dashboard_app.app, "secret_key", None)
        with self.client.session_transaction() as browser_session:
            browser_session["is_admin"] = True
        with dashboard_app.feed_lock:
            dashboard_app.feed_state["aligned_at"] = time.time()
        self.addCleanup(self.clear_alignment)

    def tearDown(self):
        capture.set_camera_roi(None)

    def clear_alignment(self):
        with dashboard_app.feed_lock:
            dashboard_app.feed_state["aligned_at"] = 0.0

    def test_one_enrollment_scans_exactly_the_configured_number_of_times(self):
        # The projector runs its whole pattern sequence once per scan, so
        # this is what makes enrollment look like a scanner stuck in a loop.
        # It is bounded, and this is the bound.
        user_id = database.add_user("Count Probe", "probe")
        self.addCleanup(database.delete_user, user_id)

        with ExitStack() as stack:
            stack.enter_context(patch.object(dashboard_app, "stop_camera_feed"))
            stack.enter_context(patch.object(capture, "release_projector_blank"))
            stack.enter_context(
                patch.object(capture, "detect_roi", return_value=(10, 20, 300, 200))
            )
            stack.enter_context(
                patch.object(recognition, "enroll_scan_count", return_value=3)
            )
            stack.enter_context(patch.object(recognition, "enroll", return_value=3))
            captured = stack.enter_context(
                patch.object(capture, "capture_cloud", return_value=a_cloud())
            )
            response = self.client.post(f"/api/users/{user_id}/enroll")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(captured.call_count, 3)

    def test_the_access_scan_takes_one(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(dashboard_app, "stop_camera_feed"))
            stack.enter_context(patch.object(capture, "release_projector_blank"))
            stack.enter_context(
                patch.object(capture, "detect_roi", return_value=(10, 20, 300, 200))
            )
            stack.enter_context(patch.object(recognition, "display_points", return_value=[]))
            stack.enter_context(patch.object(recognition, "thresholds", return_value={}))
            stack.enter_context(patch.object(database, "add_scan", return_value=1))
            identify = stack.enter_context(patch.object(recognition, "identify"))
            identify.return_value.name = None
            identify.return_value.closest = None
            identify.return_value.decision = "reject_unknown"
            identify.return_value.score = 0.1
            identify.return_value.live = 0.9
            captured = stack.enter_context(
                patch.object(capture, "capture_cloud", return_value=a_cloud())
            )
            self.client.post("/api/scan")

        self.assertEqual(captured.call_count, 1)

    def test_the_scanner_reports_how_many_scans_enrollment_takes(self):
        with patch.object(recognition, "enroll_scan_count", return_value=5):
            response = self.client.get("/api/scanner")

        self.assertEqual(response.get_json()["enroll_scans"], 5)


class ScanFeedAcrossABatchTests(unittest.TestCase):
    """The live feed follows a whole run of scans, not just the first."""

    def setUp(self):
        capture.configure("color_stripes", camera=0)
        capture.end_capture_batch()
        self.addCleanup(capture.end_capture_batch)

    def frames_from(self, previews, tmp):
        """Run the feed generator while the preview path moves as given."""
        produced = []
        step = {"i": 0}

        def next_preview():
            i = step["i"]
            step["i"] += 1
            if i < len(previews):
                return previews[i]
            capture.end_capture_batch() # the run is over; the stream may stop
            return None

        with patch.object(capture, "get_scan_preview_path", side_effect=next_preview),              patch.object(dashboard_app.time, "sleep"):
            generator = dashboard_app.scan_video_feed().response
            for chunk in generator:
                produced.append(chunk)
                if len(produced) > 10:
                    break
        return produced

    def test_a_gap_between_scans_does_not_end_the_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "one.jpg"
            second = Path(tmp) / "two.jpg"
            first.write_bytes(b"first-frame")
            second.write_bytes(b"second-frame")

            capture.begin_capture_batch(2)
            # scan one, then the gap between scans, then scan two
            previews = [str(first), None, None, str(second)]
            frames = self.frames_from(previews, tmp)

        body = b"".join(frames)
        self.assertIn(b"first-frame", body)
        self.assertIn(b"second-frame", body)

    def test_the_stream_ends_when_the_run_does(self):
        with tempfile.TemporaryDirectory() as tmp:
            only = Path(tmp) / "one.jpg"
            only.write_bytes(b"only-frame")

            capture.begin_capture_batch(1)

            def previews():
                yield str(only)
                capture.end_capture_batch()
                while True:
                    yield None

            source = previews()
            with patch.object(
                capture, "get_scan_preview_path", side_effect=lambda: next(source)
            ), patch.object(dashboard_app.time, "sleep"):
                frames = list(dashboard_app.scan_video_feed().response)

        self.assertIn(b"only-frame", b"".join(frames))

    def test_a_scan_that_never_starts_gives_up(self):
        clock = {"t": 0.0}

        def creeping():
            clock["t"] += 1.0
            return clock["t"]

        with patch.object(capture, "get_scan_preview_path", return_value=None),              patch.object(dashboard_app.time, "monotonic", side_effect=creeping),              patch.object(dashboard_app.time, "sleep"):
            frames = list(dashboard_app.scan_video_feed().response)

        self.assertEqual(frames, [])


class BatchProgressTests(unittest.TestCase):
    def setUp(self):
        capture.end_capture_batch()
        self.addCleanup(capture.end_capture_batch)
        self.client = dashboard_app.app.test_client()

    def test_progress_counts_the_scans_off(self):
        capture.begin_capture_batch(5)
        self.assertEqual(
            capture.capture_batch(), {"active": True, "done": 0, "total": 5}
        )

        capture.record_capture_done()
        capture.record_capture_done()

        self.assertEqual(
            capture.capture_batch(), {"active": True, "done": 2, "total": 5}
        )

    def test_progress_is_reported_over_http(self):
        capture.begin_capture_batch(5)
        capture.record_capture_done()

        body = self.client.get("/api/scan_progress").get_json()

        self.assertTrue(body["active"])
        self.assertEqual(body["done"], 1)
        self.assertEqual(body["total"], 5)

    def test_a_finished_run_is_not_active(self):
        capture.begin_capture_batch(5)
        capture.end_capture_batch()

        self.assertFalse(capture.capture_batch()["active"])

    def test_an_enrollment_marks_the_batch_finished_even_when_it_fails(self):
        with patch.object(dashboard_app, "stop_camera_feed"),              patch.object(capture, "PLACEHOLDER", True),              patch.object(
                 capture, "capture_cloud",
                 side_effect=capture.ScannerError("rig gone"),
             ):
            with self.assertRaises(capture.ScannerError):
                dashboard_app.capture_clouds(5)

        self.assertFalse(capture.capture_batch()["active"])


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
