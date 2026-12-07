from io import StringIO
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import app as dashboard_app
import capture


class RoiFlowTests(unittest.TestCase):
    def setUp(self):
        capture.release_projector_blank()
        capture.configure("color_stripes", camera=0)

    def tearDown(self):
        capture.set_camera_roi(None)

    def test_dashboard_roi_route_uses_embedded_preview_mode(self):
        with patch.object(dashboard_app, "stop_camera_feed"), patch.object(
            capture, "detect_roi", return_value=(10, 20, 300, 200)
        ) as detect:
            response = dashboard_app.app.test_client().post("/api/roi")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(detect.call_args.kwargs["preview_to_dashboard"])

    def test_alignment_camera_uses_directshow_on_windows(self):
        camera = SimpleNamespace(isOpened=lambda: True, set=lambda *_args: None)
        with patch.object(dashboard_app.sys, "platform", "win32"), patch.object(
            dashboard_app.cv2, "VideoCapture", return_value=camera
        ) as video_capture:
            dashboard_app.open_camera()

        video_capture.assert_called_once_with(0, dashboard_app.cv2.CAP_DSHOW)

    def test_dashboard_roi_holds_blank_until_explicit_release(self):
        release_seen = []

        process_state = {"running": True}

        def wait_for_release(timeout):
            release_seen.append(capture._projector_release_path.exists())
            process_state["running"] = False
            return 0

        process = SimpleNamespace(
            stdout=StringIO('ROI_RESULT={"x":10,"y":20,"width":300,"height":200}\n'),
            poll=lambda: None if process_state["running"] else 0,
            wait=wait_for_release,
            terminate=lambda: None,
        )

        with patch.object(capture.subprocess, "Popen", return_value=process):
            self.assertEqual(
                capture.detect_roi(preview_to_dashboard=True),
                (10, 20, 300, 200),
            )
            capture.release_projector_blank()

        self.assertEqual(release_seen, [True])

    def test_roi_release_route_closes_held_projector(self):
        with patch.object(capture, "release_projector_blank") as release:
            response = dashboard_app.app.test_client().post("/api/roi/release")

        self.assertEqual(response.status_code, 200)
        release.assert_called_once_with()

    def test_enrollment_keeps_the_preflight_roi_for_its_scans(self):
        roi = (10, 20, 300, 200)
        capture.set_camera_roi(roi)

        def capture_with_roi(count):
            self.assertEqual(count, 5)
            self.assertEqual(capture.get_camera_roi(), roi)
            return [None] * count

        with patch.object(dashboard_app, "capture_clouds", side_effect=capture_with_roi), \
             patch.object(dashboard_app.recognition, "enroll_scan_count", return_value=5), \
             patch.object(dashboard_app.recognition, "enroll", return_value=5):
            result = dashboard_app.enroll_face(1, "Test user")

        self.assertEqual(result, (5, 5))


if __name__ == "__main__":
    unittest.main()
