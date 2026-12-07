import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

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

    def test_crop_preserves_camera_roi_offset(self):
        frame = np.zeros((100, 160, 3), dtype=np.uint8)
        frame[20:60, 30:90] = (1, 2, 3)

        cropped = harness.crop_camera_frame(frame, (30, 20, 60, 40))

        self.assertEqual(cropped.shape, (40, 60, 3))
        np.testing.assert_array_equal(cropped[0, 0], (1, 2, 3))


if __name__ == "__main__":
    unittest.main()
