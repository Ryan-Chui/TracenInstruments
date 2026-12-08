from io import StringIO
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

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
        camera_settings = []
        camera = SimpleNamespace(
            isOpened=lambda: True,
            set=lambda *args: camera_settings.append(args),
        )
        with patch.object(dashboard_app.sys, "platform", "win32"), patch.object(
            dashboard_app.cv2, "VideoCapture", return_value=camera
        ) as video_capture:
            dashboard_app.open_camera()

        video_capture.assert_called_once_with(0, dashboard_app.cv2.CAP_DSHOW)
        self.assertIn(
            (dashboard_app.cv2.CAP_PROP_AUTO_EXPOSURE, 0.75),
            camera_settings,
        )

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

    def test_idle_projector_blank_stays_open_until_released(self):
        state = {"running": True}
        release_seen = []

        def start_process(command, **_kwargs):
            self.assertIn("--blank-projector", command)
            self.assertNotIn("--hardware", command)
            ready_path = Path(command[command.index("--projector-ready-file") + 1])
            release_path = Path(command[command.index("--projector-release-file") + 1])
            ready_path.touch()

            def wait(timeout):
                release_seen.append(release_path.exists())
                state["running"] = False
                return 0

            return SimpleNamespace(
                stdout=StringIO(""),
                poll=lambda: None if state["running"] else 0,
                wait=wait,
                terminate=lambda: None,
            )

        with patch.object(capture.subprocess, "Popen", side_effect=start_process):
            capture.start_projector_blank()
            capture.start_projector_blank()
            capture.release_projector_blank()

        self.assertEqual(release_seen, [True])

    def test_legacy_roi_release_route_keeps_blank_active(self):
        with patch.object(capture, "start_projector_blank") as start, patch.object(
            capture, "release_projector_blank"
        ) as release:
            response = dashboard_app.app.test_client().post("/api/roi/release")

        self.assertEqual(response.status_code, 200)
        start.assert_called_once_with()
        release.assert_not_called()

    def test_color_scan_restores_idle_blank_even_when_capture_fails(self):
        with patch.object(capture, "release_projector_blank") as release, \
             patch.object(capture, "start_projector_blank") as start, \
             patch.object(
                 capture,
                 "_capture_harness_cloud",
                 side_effect=capture.ScannerError("capture failed"),
             ):
            with self.assertRaisesRegex(capture.ScannerError, "capture failed"):
                capture._harness_cloud()

        release.assert_not_called()
        start.assert_called_once_with()

    def test_scanner_handoff_releases_blank_only_after_projector_ready(self):
        state = {"running": True}

        def start_process(command, **_kwargs):
            ready_path = Path(command[command.index("--projector-ready-file") + 1])
            ready_path.touch()

            def wait(timeout):
                state["running"] = False
                return 0

            return SimpleNamespace(
                poll=lambda: None if state["running"] else 0,
                wait=wait,
                terminate=lambda: None,
                kill=lambda: None,
            )

        with tempfile.TemporaryDirectory() as directory:
            ready_path = Path(directory) / "ready"
            command = ["scanner", "--projector-ready-file", str(ready_path)]
            with patch.object(capture.subprocess, "Popen", side_effect=start_process), \
                 patch.object(capture, "release_projector_blank") as release:
                result = capture._run_capture_process(command, ready_path)

        self.assertEqual(result.returncode, 0)
        release.assert_called_once_with()

    def test_scan_handoff_starts_idle_blank_before_releasing_scan_window(self):
        with tempfile.TemporaryDirectory() as directory:
            ready_path = Path(directory) / "ready"
            finished_path = Path(directory) / "finished"
            finish_release_path = Path(directory) / "finish-release"

            def start_process(_command, **_kwargs):
                ready_path.touch()
                finished_path.touch()

                def poll():
                    return 0 if finish_release_path.exists() else None

                def wait(timeout):
                    self.assertTrue(finish_release_path.exists())
                    return 0

                return SimpleNamespace(
                    poll=poll,
                    wait=wait,
                    terminate=lambda: None,
                    kill=lambda: None,
                )

            with patch.object(capture.subprocess, "Popen", side_effect=start_process), \
                 patch.object(capture, "release_projector_blank"), \
                 patch.object(capture, "start_projector_blank") as start:
                result = capture._run_capture_process(
                    ["scanner"],
                    ready_path,
                    finished_path,
                    finish_release_path,
                )

        self.assertEqual(result.returncode, 0)
        start.assert_called_once_with()

    def test_scan_preview_feed_streams_scanner_camera_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            preview_path = Path(directory) / "preview.jpg"
            preview_path.write_bytes(b"jpeg-frame")
            with patch.object(
                capture,
                "get_scan_preview_path",
                side_effect=[str(preview_path), str(preview_path), None],
            ):
                response = dashboard_app.app.test_client().get(
                    "/api/scan_feed",
                    buffered=True,
                )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"jpeg-frame", response.data)

    def test_scan_viewer_receives_full_cloud_not_face_crop(self):
        cloud = np.array(
            [[0.0, 0.0, 1.0], [0.3, 0.0, 1.0], [0.6, 0.0, 1.0]],
            dtype=np.float32,
        )
        with patch(
            "facesim.pointcloud.preprocess_face",
            return_value=(None, {"nose": np.array([0.0, 0.0, 1.0])}),
        ) as preprocess:
            points = dashboard_app.recognition.display_points(cloud)

        self.assertEqual(len(points), len(cloud))
        preprocess.assert_not_called()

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
