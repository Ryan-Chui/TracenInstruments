import importlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

camera_module = importlib.import_module("scanner.acquisition.camera")
from scanner.acquisition.camera import Camera
import structured_light_harness as harness
from colored_stripes import generate_color_stripe_pattern


class RoiDetectionTests(unittest.TestCase):
    def test_add_tags_to_non_contiguous_color_stripe_pattern(self):
        args = SimpleNamespace(roi_tag_size=160, roi_tag_margin=40)
        pattern = generate_color_stripe_pattern(
            (720, 1280), 1280, mean=127, amplitude=100, axis="x"
        )
        self.assertFalse(pattern.flags.c_contiguous)

        tagged, centers = harness.add_roi_tags(pattern, args)

        self.assertTrue(tagged.flags.c_contiguous)
        self.assertEqual(tagged.shape, (720, 1280, 3))
        self.assertEqual(set(centers), {0, 1, 2, 3})

    def test_vertical_color_decode_preserves_partial_period_coordinates(self):
        pattern = generate_color_stripe_pattern(
            (720, 1280), 1280, axis="y"
        )

        projector_y, valid = harness.decode_color_stripes(
            pattern, 1280, normalize_channels=False
        )

        expected_y = np.broadcast_to(np.arange(720)[:, None], valid.shape)
        self.assertTrue(valid.all())
        self.assertLess(
            float(np.median(np.abs(projector_y - expected_y))), 1.0
        )

    def test_projector_coordinate_mask_rejects_out_of_bounds_values(self):
        projector_x = np.array([[0.0, 1279.0, 1280.0, np.nan]])
        projector_y = np.array([[0.0, 719.0, 720.0, 10.0]])

        valid = harness.projector_coordinate_mask(
            projector_x, projector_y, 1280, 720
        )

        np.testing.assert_array_equal(valid, [[True, True, False, False]])

    def test_projector_reprojection_residuals_report_coordinate_offset(self):
        projector_mtx = np.array(
            [[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]]
        )
        triangulator = SimpleNamespace(
            proj_R=np.eye(3),
            proj_T=np.zeros((3, 1)),
            proj_mtx=projector_mtx,
            proj_dist=np.zeros(5),
        )
        points = np.array(
            [[0.1, -0.2], [0.2, 0.1], [1.5, 2.0]], dtype=np.float64
        )
        projected, _ = cv2.projectPoints(
            points.T,
            np.zeros(3),
            np.zeros(3),
            projector_mtx,
            np.zeros(5),
        )
        offset = np.array([[0.0, 3.0], [-2.0, 0.0]])

        residuals = harness.projector_reprojection_residuals(
            points, projected.reshape(-1, 2) + offset, triangulator
        )

        np.testing.assert_allclose(residuals, -offset, atol=1e-5)

    def test_detects_roi_from_projected_tags(self):
        args = SimpleNamespace(roi_tag_size=160, roi_tag_margin=40)
        pattern = np.zeros((720, 1280), dtype=np.uint8)
        tagged, centers = harness.add_roi_tags(pattern, args)
        transform = np.array(
            [[0.7, 0.0, 120.0], [0.0, 0.75, 60.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        camera_frame = cv2.warpPerspective(
            tagged, transform, (1000, 600), flags=cv2.INTER_NEAREST
        )

        roi = harness.detect_camera_roi(camera_frame, (1280, 720), centers)

        self.assertLessEqual(roi[0], 120)
        self.assertLessEqual(roi[1], 60)
        self.assertGreaterEqual(roi[2], 875)
        self.assertGreaterEqual(roi[3], 535)

    def test_missing_tags_are_retryable(self):
        frame = np.zeros((600, 1000, 3), dtype=np.uint8)
        centers = {tag_id: (tag_id, tag_id) for tag_id in harness.APRILTAG_IDS}

        roi = harness.detect_camera_roi(frame, (1280, 720), centers)

        self.assertIsNone(roi)

    def test_roi_preview_is_written_as_a_jpeg(self):
        frame = np.full((48, 64, 3), 127, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preview.jpg"
            args = SimpleNamespace(roi_preview_file=str(path))
            replace = harness.os.replace
            replace_calls = []

            def replace_after_reader_releases(source, destination):
                replace_calls.append((source, destination))
                if len(replace_calls) == 1:
                    raise PermissionError("preview is being read")
                return replace(source, destination)

            with patch.object(
                harness.os,
                "replace",
                side_effect=replace_after_reader_releases,
            ), patch.object(harness.time, "sleep") as sleep:
                harness._publish_roi_preview(frame, args)
            decoded = cv2.imread(str(path))

        self.assertEqual(decoded.shape, frame.shape)
        self.assertEqual(len(replace_calls), 2)
        sleep.assert_called_once_with(0.02)

    def test_live_roi_detection_retries_until_success(self):
        frames = [
            np.zeros((20, 20, 3), dtype=np.uint8),
            np.ones((20, 20, 3), dtype=np.uint8),
        ]
        camera = SimpleNamespace(get_frame=lambda: frames.pop(0))
        projector = SimpleNamespace(width=1280, height=720, show=lambda image: None)
        args = SimpleNamespace(
            camera_roi=None,
            full_frame=False,
            manual_roi=False,
            no_preview=False,
            projector_settle=0,
            roi_timeout=1,
            roi_tag_size=10,
            roi_tag_margin=4,
        )

        with patch.object(harness, "_april_tag_detector", return_value=object()), \
             patch.object(harness, "detect_camera_roi", side_effect=[None, (1, 2, 3, 4)]) as detect, \
             patch.object(harness.cv2, "imshow") as show, \
             patch.object(harness, "wait_key", return_value=255):
            roi = harness.select_camera_roi(camera, projector, np.zeros((720, 1280)), args)

        self.assertEqual(roi, (1, 2, 3, 4))
        self.assertEqual(detect.call_count, 2)
        self.assertEqual(show.call_count, 2)

    def test_live_roi_detection_can_be_cancelled(self):
        camera = SimpleNamespace(
            get_frame=lambda: np.zeros((20, 20, 3), dtype=np.uint8)
        )
        projector = SimpleNamespace(width=1280, height=720, show=lambda image: None)
        args = SimpleNamespace(
            camera_roi=None,
            full_frame=False,
            manual_roi=False,
            no_preview=False,
            projector_settle=0,
            roi_timeout=1,
            roi_tag_size=10,
            roi_tag_margin=4,
        )

        with patch.object(harness, "_april_tag_detector", return_value=object()), \
             patch.object(harness.cv2, "imshow"), \
             patch.object(harness, "wait_key", return_value=ord("q")):
            with self.assertRaises(KeyboardInterrupt):
                harness.select_camera_roi(
                    camera, projector, np.zeros((720, 1280)), args
                )

    def test_dashboard_cancel_file_stops_detection(self):
        camera = SimpleNamespace(
            get_frame=lambda: np.zeros((20, 20, 3), dtype=np.uint8)
        )
        projector = SimpleNamespace(width=1280, height=720, show=lambda image: None)
        with tempfile.TemporaryDirectory() as directory:
            cancel_path = Path(directory) / "cancel"
            cancel_path.touch()
            args = SimpleNamespace(
                camera_roi=None,
                full_frame=False,
                manual_roi=False,
                no_preview=True,
                projector_settle=0,
                roi_timeout=0,
                roi_tag_size=10,
                roi_tag_margin=4,
                roi_cancel_file=str(cancel_path),
            )

            with patch.object(harness, "_april_tag_detector", return_value=object()):
                with self.assertRaises(KeyboardInterrupt):
                    harness.select_camera_roi(
                        camera, projector, np.zeros((720, 1280)), args
                    )

    def test_roi_only_holds_projector_black_until_released(self):
        with tempfile.TemporaryDirectory() as directory:
            release_path = Path(directory) / "release"
            shown = []
            stop_args = []
            camera = SimpleNamespace(
                stop_cam=lambda **kwargs: stop_args.append(kwargs)
            )
            projector = SimpleNamespace(
                show=lambda image: shown.append(image.copy()),
                close=lambda: None,
            )
            args = SimpleNamespace(
                simulate=False,
                projector_width=1280,
                projector_height=720,
                hold_projector=True,
                projector_release_file=str(release_path),
            )

            def release_on_wait(_delay):
                release_path.touch()
                return -1

            with patch.object(
                harness, "create_hardware_devices", return_value=(projector, camera)
            ), patch.object(
                harness, "select_camera_roi", return_value=(10, 20, 300, 200)
            ), patch.object(harness, "wait_key", side_effect=release_on_wait):
                harness.run_roi_detection(args)

        self.assertEqual(len(shown), 1)
        self.assertEqual(shown[0].shape, (720, 1280, 3))
        self.assertFalse(np.any(shown[0]))
        self.assertEqual(stop_args, [{"preserve_projector": True}])

    def test_idle_projector_mode_keeps_fullscreen_black_until_released(self):
        with tempfile.TemporaryDirectory() as directory:
            ready_path = Path(directory) / "ready"
            release_path = Path(directory) / "release"
            shown = []
            projector = SimpleNamespace(
                show=lambda image: shown.append(image.copy()),
                close=lambda: None,
            )
            args = SimpleNamespace(
                projector_width=1280,
                projector_height=720,
                projector_x=1920,
                projector_ready_file=str(ready_path),
                projector_release_file=str(release_path),
            )

            def release_after_ready(_delay):
                if ready_path.exists():
                    release_path.touch()
                return -1

            with patch.object(harness, "ProjectorWindow", return_value=projector), \
                 patch.object(harness, "wait_key", side_effect=release_after_ready):
                harness.run_blank_projector(args)

        self.assertEqual(len(shown), 1)
        self.assertEqual(shown[0].shape, (720, 1280, 3))
        self.assertFalse(np.any(shown[0]))

    def test_preserving_projector_does_not_destroy_all_windows(self):
        camera = Camera.__new__(Camera)
        camera.thread_active = True
        camera.capture = SimpleNamespace(release=lambda: None)

        with patch("scanner.acquisition.camera.cv2.destroyWindow") as destroy_window, \
             patch("scanner.acquisition.camera.cv2.destroyAllWindows") as destroy_all:
            camera.stop_cam(preserve_projector=True)

        self.assertFalse(camera.thread_active)
        destroy_window.assert_called_once_with("Camera")
        destroy_all.assert_not_called()

    def test_camera_sets_format_before_requested_resolution(self):
        property_order = []
        capture = SimpleNamespace(
            isOpened=lambda: True,
            set=lambda property_id, *_args: property_order.append(property_id),
            release=lambda: None,
        )
        with patch.object(camera_module.cv2, "VideoCapture", return_value=capture), \
             patch.object(camera_module, "Thread") as thread, \
             patch.object(camera_module.cv2, "destroyAllWindows"):
            Camera(src=0, width=1280, height=720, fps=20)

        self.assertEqual(
            property_order[:4],
            [
                cv2.CAP_PROP_FOURCC,
                cv2.CAP_PROP_FRAME_WIDTH,
                cv2.CAP_PROP_FRAME_HEIGHT,
                cv2.CAP_PROP_FPS,
            ],
        )
        thread.return_value.start.assert_called_once()

    def test_create_hardware_devices_rejects_unexpected_camera_resolution(self):
        projector = SimpleNamespace(close=lambda: None)
        camera = SimpleNamespace(
            get_frame=lambda: np.zeros((480, 640, 3), dtype=np.uint8),
            stop_cam=lambda **_kwargs: None,
        )
        args = SimpleNamespace(
            simulate=False,
            projector_width=1280,
            projector_height=720,
            projector_x=1920,
            projector_ready_file=None,
            camera=0,
            width=1280,
            height=720,
            fps=20,
            no_preview=True,
        )

        with patch.object(harness, "ProjectorWindow", return_value=projector), \
             patch.object(harness, "Camera", return_value=camera):
            with self.assertRaisesRegex(
                RuntimeError, "Camera returned 640x480.*expects 1280x720"
            ):
                harness.create_hardware_devices(args, "Test")

    def test_auto_capture_takes_both_color_stripe_photos_without_keypress(self):
        frame_index = {"value": 0}

        def get_frame():
            frame_index["value"] += 1
            return np.full((2, 2, 3), frame_index["value"], dtype=np.uint8)

        shown = []
        projector = SimpleNamespace(show=lambda pattern: shown.append(pattern))
        camera = SimpleNamespace(get_frame=get_frame)
        patterns = [np.zeros((2, 2), dtype=np.uint8), np.ones((2, 2), dtype=np.uint8)]
        args = SimpleNamespace(auto_capture=True, projector_settle=0)

        with patch.object(harness, "wait_key", return_value=255) as wait_key, \
             patch.object(harness, "show_camera_frame"):
            captures = harness.capture_color_frames(projector, camera, patterns, args)

        self.assertEqual(len(captures), 2)
        self.assertEqual(len(shown), 2)
        self.assertEqual(wait_key.call_count, 2)
        np.testing.assert_array_equal(captures[0], np.ones((2, 2, 3), dtype=np.uint8))
        np.testing.assert_array_equal(captures[1], np.full((2, 2, 3), 2, dtype=np.uint8))

    def test_camera_publishes_mirrored_preview_jpeg(self):
        with tempfile.TemporaryDirectory() as directory:
            preview_path = Path(directory) / "preview.jpg"
            camera = Camera.__new__(Camera)
            camera.preview_file = str(preview_path)
            camera.preview_roi = (2, 0, 8, 8)
            camera.preview_temp_file = str(preview_path) + ".tmp"
            camera.preview_error = None

            frame = np.zeros((8, 12, 3), dtype=np.uint8)
            frame[:, :6] = (0, 0, 255)
            camera._write_preview_frame(frame)

            decoded = cv2.imdecode(
                np.frombuffer(preview_path.read_bytes(), dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            self.assertIsNotNone(decoded)
            self.assertEqual(decoded.shape[:2], (8, 8))
            self.assertLess(float(decoded[:, :3, 2].mean()), 30)
            self.assertGreater(float(decoded[:, -3:, 2].mean()), 200)

    def test_camera_pacing_only_sleeps_for_time_missing_from_frame_interval(self):
        camera = Camera.__new__(Camera)
        camera.thread_active = True
        camera.capture = SimpleNamespace(isOpened=lambda: True)
        camera.SECONDS_PER_IMAGE = 0.1
        camera.preview_file = None

        def read_frame():
            camera.thread_active = False
            return True, np.zeros((2, 2, 3), dtype=np.uint8)

        camera.capture.read = read_frame

        with patch(
            "scanner.acquisition.camera.time.monotonic",
            side_effect=(1.0, 1.04),
        ), patch("scanner.acquisition.camera.time.sleep") as sleep:
            camera.update()

        sleep.assert_called_once()
        self.assertAlmostEqual(sleep.call_args.args[0], 0.06)

    def test_windows_camera_defaults_to_automatic_exposure(self):
        settings = []
        capture = SimpleNamespace(
            isOpened=lambda: True,
            set=lambda *args: settings.append(args),
        )
        thread = SimpleNamespace(start=lambda: None, daemon=False)

        with patch(
            "scanner.acquisition.camera.cv2.VideoCapture",
            return_value=capture,
        ), patch("scanner.acquisition.camera.Thread", return_value=thread), patch(
            "scanner.acquisition.camera.sys.platform",
            "win32",
        ):
            Camera(src=0, width=1280, height=720, fps=20)

        self.assertIn((cv2.CAP_PROP_AUTO_EXPOSURE, 0.75), settings)

    def test_crop_preserves_camera_roi_offset(self):
        frame = np.zeros((100, 160, 3), dtype=np.uint8)
        frame[20:60, 30:90] = (1, 2, 3)

        cropped = harness.crop_camera_frame(frame, (30, 20, 60, 40))

        self.assertEqual(cropped.shape, (40, 60, 3))
        np.testing.assert_array_equal(cropped[0, 0], (1, 2, 3))

    def test_background_plane_fit_rejects_corrupted_roi_border_depths(self):
        width, height = 100, 80
        camera_y, camera_x = np.mgrid[:height, :width]
        cam_pts = np.column_stack((camera_x.ravel(), camera_y.ravel()))
        world_x = cam_pts[:, 0] * 0.01
        world_y = cam_pts[:, 1] * 0.01
        background_depth = 2.0 + 0.03 * world_x - 0.02 * world_y
        foreground = (
            (cam_pts[:, 0] >= 40)
            & (cam_pts[:, 0] < 60)
            & (cam_pts[:, 1] >= 30)
            & (cam_pts[:, 1] < 50)
        )
        depths = background_depth.copy()
        depths[foreground] -= 0.3
        border = (
            (cam_pts[:, 0] < width * 0.12)
            | (cam_pts[:, 0] >= width * 0.88)
            | (cam_pts[:, 1] < height * 0.12)
            | (cam_pts[:, 1] >= height * 0.88)
        )
        rng = np.random.default_rng(42)
        corrupted = np.flatnonzero(border & (rng.random(len(border)) < 0.25))
        corrupted_mask = np.zeros(len(cam_pts), dtype=bool)
        corrupted_mask[corrupted] = True
        depths[corrupted] = rng.uniform(0.2, 3.0, len(corrupted))
        points = np.vstack((world_x, world_y, depths))
        args = SimpleNamespace(
            foreground_only=True,
            background_depth_tolerance=0.05,
            camera_roi=(0, 0, width, height),
            width=width,
            height=height,
            seed=7,
        )

        filtered = harness.filter_background_plane(
            points, cam_pts, np.ones(len(cam_pts), dtype=bool), args, "test"
        )

        self.assertTrue(filtered[foreground].all())
        self.assertFalse(filtered[(~foreground) & (~corrupted_mask)].any())

    def test_background_plane_fit_ignores_subject_at_lower_roi_edge(self):
        width, height = 100, 80
        camera_y, camera_x = np.mgrid[:height, :width]
        cam_pts = np.column_stack((camera_x.ravel(), camera_y.ravel()))
        world_x = cam_pts[:, 0] * 0.01
        world_y = cam_pts[:, 1] * 0.01
        background_depth = 2.0 + 0.03 * world_x - 0.02 * world_y
        subject = cam_pts[:, 1] >= height * 0.3
        depths = background_depth.copy()
        depths[subject] -= 0.3
        points = np.vstack((world_x, world_y, depths))
        args = SimpleNamespace(
            foreground_only=True,
            background_depth_tolerance=0.05,
            camera_roi=(0, 0, width, height),
            width=width,
            height=height,
            seed=7,
        )

        filtered = harness.filter_background_plane(
            points, cam_pts, np.ones(len(cam_pts), dtype=bool), args, "test"
        )

        self.assertTrue(filtered[subject].all())
        self.assertFalse(filtered[~subject].any())

    def test_background_plane_falls_back_when_plane_rejects_nearly_everything(self):
        width, height = 100, 80
        camera_y, camera_x = np.mgrid[:height, :width]
        cam_pts = np.column_stack((camera_x.ravel(), camera_y.ravel()))
        world_x = cam_pts[:, 0] / width
        world_y = cam_pts[:, 1] / height
        depths = 1.0 + 1.5 * world_x
        subject = (
            (cam_pts[:, 0] >= 40)
            & (cam_pts[:, 0] <= 70)
            & (cam_pts[:, 1] >= 25)
            & (cam_pts[:, 1] <= 55)
        )
        depths[subject] = 2.1
        top = (cam_pts[:, 1] < height * 0.12) & (cam_pts[:, 0] >= 50)
        right = (cam_pts[:, 0] >= width * 0.88) & (
            cam_pts[:, 1] < height * 0.60
        )
        valid = subject | top | right
        points = np.vstack((world_x, world_y, depths))
        args = SimpleNamespace(
            foreground_only=True,
            background_depth_tolerance=0.05,
            camera_roi=(0, 0, width, height),
            width=width,
            height=height,
            seed=7,
        )

        filtered = harness.filter_background_plane(
            points, cam_pts, valid, args, "test"
        )

        self.assertGreater(int(filtered[subject].sum()), int(subject.sum() * 0.9))

    def test_local_depth_filter_ignores_invalid_background_neighbors(self):
        width = height = 5
        camera_y, camera_x = np.mgrid[:height, :width]
        cam_pts = np.column_stack((camera_x.ravel(), camera_y.ravel()))
        depths = np.full(len(cam_pts), 2.0, dtype=np.float32)
        valid = np.zeros(len(cam_pts), dtype=bool)
        foreground = (
            (cam_pts[:, 0] >= 1)
            & (cam_pts[:, 0] <= 3)
            & (cam_pts[:, 1] >= 1)
            & (cam_pts[:, 1] <= 3)
        )
        depths[foreground] = 1.0
        valid[foreground] = True
        points = np.vstack(
            (cam_pts[:, 0] * 0.01, cam_pts[:, 1] * 0.01, depths)
        )
        args = SimpleNamespace(
            width=width,
            height=height,
            depth_outlier_tolerance=0.1,
        )

        filtered = harness.filter_local_depth_outliers(
            points, cam_pts, valid, args
        )

        center = np.flatnonzero(
            (cam_pts[:, 0] == 2) & (cam_pts[:, 1] == 2)
        )[0]
        self.assertTrue(filtered[center])

    def test_local_depth_median_ignores_missing_pixels(self):
        width = height = 12
        camera_y, camera_x = np.mgrid[:height, :width]
        cam_pts = np.column_stack((camera_x.ravel(), camera_y.ravel()))
        depths = np.full(len(cam_pts), 2.0, dtype=np.float32)
        target_patch = (
            (cam_pts[:, 0] >= 2)
            & (cam_pts[:, 0] <= 4)
            & (cam_pts[:, 1] >= 2)
            & (cam_pts[:, 1] <= 4)
        )
        distant_surface = cam_pts[:, 0] >= 7
        depths[target_patch] = 1.0
        valid = target_patch | distant_surface
        points = np.vstack(
            (cam_pts[:, 0] * 0.01, cam_pts[:, 1] * 0.01, depths)
        )
        args = SimpleNamespace(
            width=width,
            height=height,
            depth_outlier_tolerance=0.03,
        )

        filtered = harness.filter_local_depth_outliers(
            points, cam_pts, valid, args
        )

        center = np.flatnonzero(
            (cam_pts[:, 0] == 3) & (cam_pts[:, 1] == 3)
        )[0]
        self.assertTrue(filtered[center])

    def test_depth_band_caps_adaptive_expansion(self):
        depths = np.linspace(1.0, 2.0, 101)
        points = np.vstack((np.zeros_like(depths), np.zeros_like(depths), depths))
        valid = np.ones(len(depths), dtype=bool)
        args = SimpleNamespace(
            depth_band_tolerance=0.10,
            depth_band_anchor="median",
            depth_band_min_fraction=0.10,
        )

        filtered = harness.filter_depth_band(points, valid, args, "test")

        self.assertTrue(filtered[50])
        self.assertFalse(filtered[0])
        self.assertFalse(filtered[-1])
        self.assertLessEqual(
            np.max(np.abs(depths[filtered] - 1.5)), 0.30
        )

    def test_depth_band_follows_the_subject_not_the_larger_wall(self):
        """The measured failure: a wall filling most of the scan hid the face."""
        face = np.random.default_rng(0).normal(0.96, 0.04, 8000)
        wall = np.random.default_rng(1).normal(1.90, 0.02, 38000)
        depths = np.concatenate([face, wall])
        points = np.vstack((np.zeros_like(depths), np.zeros_like(depths), depths))
        valid = np.ones(len(depths), dtype=bool)
        args = SimpleNamespace(
            depth_band_tolerance=0.30,
            depth_band_anchor="foreground",
            depth_band_min_fraction=0.10,
        )

        filtered = harness.filter_depth_band(points, valid, args, "test")

        kept_face = filtered[: len(face)].mean()
        kept_wall = filtered[len(face) :].mean()
        self.assertGreater(kept_face, 0.95)
        self.assertLess(kept_wall, 0.01)

    def test_median_anchor_is_the_behaviour_that_lost_the_face(self):
        face = np.random.default_rng(0).normal(0.96, 0.04, 8000)
        wall = np.random.default_rng(1).normal(1.90, 0.02, 38000)
        depths = np.concatenate([face, wall])
        points = np.vstack((np.zeros_like(depths), np.zeros_like(depths), depths))
        valid = np.ones(len(depths), dtype=bool)
        args = SimpleNamespace(
            depth_band_tolerance=0.30,
            depth_band_anchor="median",
            depth_band_min_fraction=0.10,
        )

        filtered = harness.filter_depth_band(points, valid, args, "test")

        self.assertLess(filtered[: len(face)].mean(), 0.05)

    def test_foreground_anchor_ignores_sparse_near_field_noise(self):
        noise = np.linspace(0.30, 0.60, 120)          # under min_fraction
        subject = np.random.default_rng(2).normal(1.20, 0.03, 9000)
        depths = np.concatenate([noise, subject])
        points = np.vstack((np.zeros_like(depths), np.zeros_like(depths), depths))
        valid = np.ones(len(depths), dtype=bool)
        args = SimpleNamespace(
            depth_band_tolerance=0.20,
            depth_band_anchor="foreground",
            depth_band_min_fraction=0.10,
        )

        filtered = harness.filter_depth_band(points, valid, args, "test")

        self.assertGreater(filtered[len(noise) :].mean(), 0.95)
        self.assertLess(filtered[: len(noise)].mean(), 0.05)

    def test_foreground_anchor_leaves_a_single_surface_alone(self):
        depths = np.random.default_rng(3).normal(0.60, 0.01, 5000)
        points = np.vstack((np.zeros_like(depths), np.zeros_like(depths), depths))
        valid = np.ones(len(depths), dtype=bool)
        args = SimpleNamespace(
            depth_band_tolerance=0.20,
            depth_band_anchor="foreground",
            depth_band_min_fraction=0.10,
        )

        filtered = harness.filter_depth_band(points, valid, args, "test")

        self.assertGreater(filtered.mean(), 0.99)

    def test_foreground_anchor_holds_when_the_gap_is_no_wider_than_the_band(self):
        """The measured geometry: face 200 mm in front of a wall twice its size.

        A window wide enough to cover the face also reaches the wall, so an
        anchor that walks the window inwards is dragged the rest of the way by
        the wall's larger mass. On the rig this put the band at 1.43 m with the
        face at 1.05 m.
        """
        face = np.random.default_rng(4).normal(1.05, 0.03, 6000)
        wall = np.random.default_rng(5).normal(1.35, 0.07, 21000)
        depths = np.concatenate([face, wall])
        points = np.vstack((np.zeros_like(depths), np.zeros_like(depths), depths))
        valid = np.ones(len(depths), dtype=bool)
        args = SimpleNamespace(
            depth_band_tolerance=0.20,
            depth_band_anchor="foreground",
            depth_band_min_fraction=0.10,
        )

        filtered = harness.filter_depth_band(points, valid, args, "test")

        self.assertGreater(filtered[: len(face)].mean(), 0.95)
        self.assertLess(filtered[len(face) :].mean(), 0.60)

    def test_foreground_anchor_rejects_a_bump_that_borrows_the_subject(self):
        """A bump too small to be the subject, close enough to lean on it.

        6% of the points sit 140 mm in front of the face -- on their own they
        are under min_fraction, but a band around them also covers the face,
        so counting everything the band reaches accepts them. The anchor has
        to weigh the bump by its own points.
        """
        rng = np.random.default_rng(6)
        bump = rng.normal(0.91, 0.02, 700)
        face = rng.normal(1.05, 0.03, 6000)
        wall = rng.normal(1.35, 0.07, 5000)
        depths = np.concatenate([bump, face, wall])
        points = np.vstack((np.zeros_like(depths), np.zeros_like(depths), depths))
        valid = np.ones(len(depths), dtype=bool)
        args = SimpleNamespace(
            depth_band_tolerance=0.20,
            depth_band_anchor="foreground",
            depth_band_min_fraction=0.10,
        )

        centre = harness.foreground_depth_center(depths, 0.20, 0.10)

        self.assertAlmostEqual(centre, 1.05, delta=0.05)
        filtered = harness.filter_depth_band(points, valid, args, "test")
        self.assertGreater(filtered[len(bump) : len(bump) + len(face)].mean(), 0.95)


if __name__ == "__main__":
    unittest.main()
