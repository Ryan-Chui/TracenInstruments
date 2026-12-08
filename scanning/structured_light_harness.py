"""Compare three-step phase shifting with single-shot coded-dot projection.

The decoder functions operate on grayscale camera images. For real hardware,
replace the synthetic capture functions with synchronized ELP/projector
captures. The coded-dot decoder returns camera/projector correspondences;
triangulation still requires camera-projector calibration.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scanner.acquisition import Camera, ProjectorWindow
from scanner.triangulation import Triangulate
from scanner.utils.visualize import write_ply
from coded_dots import (
    decode_coded_dots,
    generate_coded_dot_pattern,
    synthetic_coded_dot_capture,
)
from colored_stripes import (
    decode_color_stripes,
    generate_color_stripe_pattern,
    normalize_with_reference,
    paired_channel_difference,
    reference_contrast_mask,
    reference_frames,
)
from phase_shifting import (
    correct_phase_nonlinearity,
    decode_three_step,
    smooth_phase_coordinate,
    phase_to_projector_x,
    synthetic_phase_capture,
    three_step_patterns,
)

APRILTAG_IDS = (0, 1, 2, 3)
MAX_ADAPTIVE_DEPTH_BAND = 0.30
MIN_FOREGROUND_PLANE_FRACTION = 0.05
_window_support = True # False once OpenCV turns out to be a headless build


def wait_key(delay_ms):
    """cv2.waitKey, or a plain sleep where OpenCV has no window support
    (headless builds; enough for --simulate --auto-capture --no-preview)."""
    global _window_support
    if _window_support:
        try:
            return cv2.waitKey(delay_ms)
        except cv2.error:
            _window_support = False
    time.sleep(delay_ms / 1000)
    return -1


def _april_tag_dictionary():
    if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "DICT_APRILTAG_36h11"):
        raise RuntimeError(
            "This OpenCV build does not provide AprilTag support. "
            "Install opencv-contrib-python."
        )
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)


def _april_tag_detector():
    return cv2.aruco.ArucoDetector(
        _april_tag_dictionary(), cv2.aruco.DetectorParameters()
    )


def _publish_roi_preview(frame, args):
    preview_path = getattr(args, "roi_preview_file", None)
    if not preview_path:
        return
    encoded, buffer = cv2.imencode(
        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75]
    )
    if not encoded:
        raise RuntimeError("Could not encode the ROI camera preview.")

    path = Path(preview_path)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_bytes(buffer.tobytes())
    for attempt in range(10):
        try:
            os.replace(temporary_path, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.02)


def _roi_cancel_requested(args):
    cancel_path = getattr(args, "roi_cancel_file", None)
    return bool(cancel_path and Path(cancel_path).exists())


def add_roi_tags(pattern, args):
    """Overlay four uniquely identified AprilTags on the projector preview."""
    image = np.ascontiguousarray(np.asarray(pattern, dtype=np.uint8)).copy()
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("ROI preview pattern must be grayscale or BGR.")

    tag_size = args.roi_tag_size
    margin = args.roi_tag_margin
    quiet_zone = max(4, tag_size // 8)
    height, width = image.shape[:2]
    if (
        tag_size <= 0
        or margin < quiet_zone
        or 2 * (tag_size + margin) > min(width, height)
    ):
        raise ValueError("ROI tag size and margin do not fit inside the projector pattern.")

    dictionary = _april_tag_dictionary()
    tag_centers = {
        0: (margin + tag_size // 2, margin + tag_size // 2),
        1: (width - margin - tag_size // 2, margin + tag_size // 2),
        2: (width - margin - tag_size // 2, height - margin - tag_size // 2),
        3: (margin + tag_size // 2, height - margin - tag_size // 2),
    }
    for tag_id, center in tag_centers.items():
        marker = cv2.aruco.generateImageMarker(dictionary, tag_id, tag_size)
        x = center[0] - tag_size // 2
        y = center[1] - tag_size // 2
        cv2.rectangle(
            image,
            (x - quiet_zone, y - quiet_zone),
            (x + tag_size + quiet_zone - 1, y + tag_size + quiet_zone - 1),
            (255, 255, 255),
            -1,
        )
        image[y:y + tag_size, x:x + tag_size] = cv2.cvtColor(
            marker, cv2.COLOR_GRAY2BGR
        )
    return image, tag_centers


def detect_camera_roi(frame, projector_size, tag_centers, detector=None):
    """Estimate the camera ROI, or return None until all four tags are visible."""
    if frame is None:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if detector is None:
        detector = _april_tag_detector()
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return None

    detected = {
        int(tag_id): np.mean(marker_corners.reshape(4, 2), axis=0)
        for marker_corners, tag_id in zip(corners, ids.ravel())
        if int(tag_id) in APRILTAG_IDS
    }
    missing = [tag_id for tag_id in APRILTAG_IDS if tag_id not in detected]
    if missing:
        return None

    projector_points = np.asarray(
        [tag_centers[tag_id] for tag_id in APRILTAG_IDS], dtype=np.float32
    )
    camera_points = np.asarray(
        [detected[tag_id] for tag_id in APRILTAG_IDS], dtype=np.float32
    )
    homography, _ = cv2.findHomography(projector_points, camera_points, 0)
    if homography is None:
        return None

    projector_width, projector_height = projector_size
    projector_corners = np.asarray(
        [[[0, 0], [projector_width - 1, 0],
          [projector_width - 1, projector_height - 1], [0, projector_height - 1]]],
        dtype=np.float32,
    )
    camera_corners = cv2.perspectiveTransform(
        projector_corners, homography
    ).reshape(4, 2)
    x0, y0 = np.floor(camera_corners.min(axis=0)).astype(int)
    x1, y1 = np.ceil(camera_corners.max(axis=0)).astype(int)
    frame_height, frame_width = gray.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(frame_width, x1), min(frame_height, y1)
    width, height = x1 - x0, y1 - y0
    if width <= 0 or height <= 0:
        return None
    return x0, y0, width, height


def crop_camera_frame(frame, camera_roi):
    """Crop only the displayed frame; preserve full-frame coordinates for scanning."""
    if camera_roi is None:
        return frame
    x, y, width, height = camera_roi
    frame_height, frame_width = frame.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(frame_width, x + width), min(frame_height, y + height)
    if x1 <= x0 or y1 <= y0:
        raise RuntimeError("Camera ROI is outside the camera frame.")
    return frame[y0:y1, x0:x1]


def show_camera_frame(frame, args):
    if args.no_preview:
        return
    cv2.imshow("Camera", cv2.resize(crop_camera_frame(frame, args.camera_roi), (960, 540)))


def capture_prompt(what, args):
    if args.auto_capture:
        return f"{what} displayed; capturing in {args.projector_settle:.1f} s."
    return f"{what} displayed. Press SPACE to capture, or Q to quit."


def auto_capture_ready(args, shown_at, frame_time):
    """--auto-capture: take the first frame that arrived after the pattern settled."""
    if not args.auto_capture:
        return False
    if frame_time - shown_at >= args.projector_settle:
        return True
    if time.monotonic() - shown_at > args.projector_settle + 5.0:
        raise RuntimeError("Camera opened but produced no frames.")
    return False


def run_synthetic(args):
    rng = np.random.default_rng(args.seed)
    shape = (args.height, args.width)
    phase_images = synthetic_phase_capture(
        shape, args.period, args.disparity, args.noise, rng
    )
    start = time.perf_counter()
    phase, phase_mask = decode_three_step(phase_images)
    expected_phase = np.mod(
        2 * np.pi * (np.arange(args.width, dtype=np.float32)[None, :] + args.disparity)
        / args.period,
        2 * np.pi,
    )
    phase_error = np.abs(np.angle(np.exp(1j * (phase - expected_phase))))
    phase_error_pixels = phase_error * args.period / (2 * np.pi)
    phase_time = time.perf_counter() - start

    projector_pattern, camera_image, homography = synthetic_coded_dot_capture(
        shape, args.seed, args.noise, rng
    )
    start = time.perf_counter()
    camera_points, projector_points, dot_confidence = decode_coded_dots(
        projector_pattern, camera_image
    )
    dot_time = time.perf_counter() - start
    if len(camera_points):
        expected_projector_points = cv2.perspectiveTransform(
            camera_points.reshape(-1, 1, 2), np.linalg.inv(homography)
        ).reshape(-1, 2)
        dot_error = np.linalg.norm(
            projector_points - expected_projector_points, axis=1
        )
    else:
        dot_error = np.empty(0)

    print("Synthetic comparison (lower error is better):")
    print(
        f"  3-step phase: {phase_mask.mean():.1%} valid, "
        f"{phase_error_pixels[phase_mask].mean():.2f} px phase error, "
        f"{phase_time * 1000:.1f} ms decode"
    )
    print(
        f"  coded dots:   {len(camera_points)} matches, "
        f"{dot_error.mean() if len(dot_error) else float('nan'):.2f} px "
        f"projector-coordinate error, "
        f"{dot_time * 1000:.1f} ms decode"
    )
    print(
        "Note: phase depth requires absolute fringe-order unwrapping and "
        "camera-projector calibration. Coded dots require the same calibration "
        "to triangulate matched camera/projector points."
    )


def load_calibration(args):
    camera = Path(args.camera_calibration)
    projector = Path(args.projector_calibration)
    stereo = Path(args.stereo_calibration)
    required = [
        camera / "cam_mtx.npy",
        camera / "cam_dist.npy",
        projector / "proj_mtx.npy",
        projector / "proj_dist.npy",
        stereo / "R.npy",
        stereo / "T.npy",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing calibration files:\n  " + "\n  ".join(missing))
    return {
        "cam_mtx": np.load(camera / "cam_mtx.npy"),
        "cam_dist": np.load(camera / "cam_dist.npy"),
        "proj_mtx": np.load(projector / "proj_mtx.npy"),
        "proj_dist": np.load(projector / "proj_dist.npy"),
        "proj_R": np.load(stereo / "R.npy"),
        "proj_T": np.load(stereo / "T.npy"),
    }


def create_hardware_devices(args, title, calibration=None):
    if args.simulate:
        from simulated_rig import create_simulated_devices
        return create_simulated_devices(args, calibration)
    projector = ProjectorWindow(
        title,
        size=(args.projector_width, args.projector_height),
        fallback_x=args.projector_x,
    )
    if args.projector_ready_file:
        Path(args.projector_ready_file).touch()
        print("PROJECTOR_READY", flush=True)
    camera = Camera(
        args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        exposure=getattr(args, "exposure", None),
        preview_file=getattr(args, "camera_preview_file", None),
        preview_roi=getattr(args, "camera_roi", None),
    )
    frame = None
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and frame is None:
        frame = camera.get_frame()
        wait_key(10)
    if frame is None:
        camera.stop_cam(preserve_projector=True)
        projector.close()
        raise RuntimeError("Could not obtain a frame from the scanner camera.")
    actual_size = (frame.shape[1], frame.shape[0])
    expected_size = (args.width, args.height)
    if actual_size != expected_size:
        camera.stop_cam(preserve_projector=True)
        projector.close()
        raise RuntimeError(
            f"Camera returned {actual_size[0]}x{actual_size[1]}, but the "
            f"scanner calibration expects {args.width}x{args.height}. "
            "Check the camera mode and reconnect the camera if needed."
        )
    print(f"Scanner camera frame: {actual_size[0]}x{actual_size[1]}.")
    if not args.no_preview:
        cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)
    return projector, camera


def select_camera_roi(camera, projector, pattern, args):
    if args.camera_roi is not None:
        return tuple(args.camera_roi)
    if args.full_frame:
        return None

    image, tag_centers = add_roi_tags(pattern, args)
    projector.show(image)

    if args.manual_roi:
        frame = None
        deadline = time.monotonic() + max(5.0, args.projector_settle + 5.0)
        settle_until = time.monotonic() + args.projector_settle
        while frame is None and time.monotonic() < deadline:
            if _roi_cancel_requested(args):
                raise KeyboardInterrupt
            candidate = camera.get_frame()
            if candidate is not None:
                cv2.imshow("Camera", candidate)
                if time.monotonic() >= settle_until:
                    frame = candidate
            key = wait_key(10) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                raise KeyboardInterrupt
        if frame is None:
            raise RuntimeError("Could not obtain a camera frame for ROI selection.")
        print("Drag a rectangle around the scan area, then press ENTER or SPACE. "
              "Press C to cancel.")
        roi = cv2.selectROI("Camera", frame, fromCenter=False, showCrosshair=True)
        x, y, width, height = (int(value) for value in roi)
        if width <= 0 or height <= 0:
            raise RuntimeError("No scan area was selected.")
        print(f"Selected camera ROI: x={x}, y={y}, width={width}, height={height}")
        return x, y, width, height

    detector = _april_tag_detector()
    settle_until = time.monotonic() + args.projector_settle
    timeout = args.roi_timeout
    preview_is_streamed = bool(getattr(args, "roi_preview_file", None))
    if args.no_preview and not preview_is_streamed and timeout == 0:
        timeout = 30.0
    deadline = time.monotonic() + timeout if timeout > 0 else None
    if not args.no_preview:
        print("Live camera preview active during ROI detection. Press Q or ESC to quit.")
    elif preview_is_streamed:
        print("Streaming the ROI camera preview to the dashboard.")
    else:
        print("ROI detection is running without a camera preview; use Ctrl+C to cancel.")

    waiting_message_printed = False
    last_preview_at = 0.0
    while True:
        if _roi_cancel_requested(args):
            raise KeyboardInterrupt
        frame = camera.get_frame()
        if frame is None:
            key = wait_key(10) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                raise KeyboardInterrupt
            if deadline is not None and time.monotonic() >= deadline:
                raise RuntimeError("ROI detection timed out before all AprilTags were visible.")
            continue

        if not args.no_preview:
            cv2.imshow("Camera", frame)
        now = time.monotonic()
        if now - last_preview_at >= 0.1:
            _publish_roi_preview(frame, args)
            last_preview_at = now
        key = wait_key(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            raise KeyboardInterrupt
        if time.monotonic() < settle_until:
            continue

        roi = detect_camera_roi(
            frame,
            (projector.width, projector.height),
            tag_centers,
            detector,
        )
        if roi is not None:
            print(
                "Detected camera ROI: "
                f"x={roi[0]}, y={roi[1]}, width={roi[2]}, height={roi[3]}"
            )
            return roi
        if not waiting_message_printed:
            print("Waiting for all four AprilTags to be visible. Press Q or ESC to quit.")
            waiting_message_printed = True
        if deadline is not None and time.monotonic() >= deadline:
            raise RuntimeError("ROI detection timed out before all AprilTags were visible.")


def capture_frames(projector, camera, patterns, args):
    captures = []
    for index, pattern in enumerate(patterns, start=1):
        image = np.asarray(pattern, dtype=np.uint8)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        projector.show(image)
        shown_at = time.monotonic()
        print(capture_prompt(f"Pattern {index}/{len(patterns)}", args))
        frame, frame_time = None, 0.0
        first_frame_deadline = time.monotonic() + 5.0
        while True:
            candidate = camera.get_frame()
            if candidate is not None:
                frame, frame_time = candidate, time.monotonic()
                show_camera_frame(frame, args)
            key = wait_key(1) & 0xFF
            if key == ord("q"):
                raise KeyboardInterrupt
            if key == ord(" ") or auto_capture_ready(args, shown_at, frame_time):
                if frame is None:
                    if time.monotonic() < first_frame_deadline:
                        print("Waiting for the first camera frame...")
                        continue
                    raise RuntimeError(
                        "Camera opened but produced no frames. Check the camera index, "
                        "resolution, and whether another application is using it."
                    )
                captures.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                break
    return captures


def capture_color_frames(projector, camera, patterns, args):
    captures = []
    for index, pattern in enumerate(patterns, start=1):
        projector.show(pattern)
        shown_at = time.monotonic()
        print(capture_prompt(f"Color pattern {index}/{len(patterns)}", args))
        frame, frame_time = None, 0.0
        deadline = time.monotonic() + 5.0
        while True:
            candidate = camera.get_frame()
            if candidate is not None:
                frame, frame_time = candidate, time.monotonic()
                show_camera_frame(frame, args)
            key = wait_key(1) & 0xFF
            if key == ord("q"):
                raise KeyboardInterrupt
            if key == ord(" ") or auto_capture_ready(args, shown_at, frame_time):
                if frame is None:
                    if time.monotonic() < deadline:
                        continue
                    raise RuntimeError("Camera opened but produced no frames.")
                captures.append(frame.copy())
                break
    return captures


def run_phase_hardware(args, calibration):
    horizontal_patterns = three_step_patterns(
        (args.projector_height, args.projector_width),
        period_pixels=args.phase_period_x,
        mean=args.phase_mean,
        amplitude=args.phase_amplitude,
        axis="x",
    )
    horizontal_fine_patterns = three_step_patterns(
        (args.projector_height, args.projector_width),
        period_pixels=args.phase_fine_period_x,
        mean=args.phase_mean,
        amplitude=args.phase_amplitude,
        axis="x",
    )
    vertical_patterns = three_step_patterns(
        (args.projector_height, args.projector_width),
        period_pixels=args.phase_period_y,
        mean=args.phase_mean,
        amplitude=args.phase_amplitude,
        axis="y",
    )
    vertical_fine_patterns = three_step_patterns(
        (args.projector_height, args.projector_width),
        period_pixels=args.phase_fine_period_y,
        mean=args.phase_mean,
        amplitude=args.phase_amplitude,
        axis="y",
    )
    projector, camera = create_hardware_devices(args, "Phase shifting", calibration)
    try:
        args.camera_roi = select_camera_roi(camera, projector, horizontal_patterns[0], args)
        captures_x = capture_frames(projector, camera, horizontal_patterns, args)
        captures_x_fine = capture_frames(projector, camera, horizontal_fine_patterns, args)
        captures_y = capture_frames(projector, camera, vertical_patterns, args)
        captures_y_fine = capture_frames(projector, camera, vertical_fine_patterns, args)
        phase_x, mask_x = decode_three_step(captures_x, args.modulation_threshold)
        phase_x_fine, mask_x_fine = decode_three_step(
            captures_x_fine, args.modulation_threshold
        )
        phase_y, mask_y = decode_three_step(captures_y, args.modulation_threshold)
        phase_y_fine, mask_y_fine = decode_three_step(
            captures_y_fine, args.modulation_threshold
        )
        projector_x = unwrap_phase_coordinate(
            phase_x, phase_x_fine, args.phase_period_x, args.phase_fine_period_x
        )
        projector_y = unwrap_phase_coordinate(
            phase_y, phase_y_fine, args.phase_period_y, args.phase_fine_period_y
        )
        valid = (
            mask_x
            & mask_x_fine
            & mask_y
            & mask_y_fine
            & (projector_x >= 0)
            & (projector_x < args.projector_width)
            & (projector_y >= 0)
            & (projector_y < args.projector_height)
        )
        ys, xs = np.nonzero(valid)
        if not len(xs):
            raise RuntimeError("Phase decoding produced no valid pixels.")
        step = max(1, args.phase_sample_step)
        selected = np.arange(0, len(xs), step)
        cam_pts = np.column_stack((xs[selected], ys[selected])).astype(np.float32)
        proj_pts = np.column_stack(
            (projector_x[ys[selected], xs[selected]], projector_y[ys[selected], xs[selected]])
        ).astype(np.float32)
        roi = camera_roi_mask(cam_pts, args)
        cam_pts = cam_pts[roi]
        proj_pts = proj_pts[roi]
        if not len(cam_pts):
            raise RuntimeError("The camera ROI excluded all decoded phase points.")
        triangulator = make_triangulator(args, calibration)
        points = triangulator.triangulate(cam_pts, proj_pts)
        valid_3d = (
            np.isfinite(points[2])
            & (points[2] > args.min_depth)
            & (points[2] < args.max_depth)
        )
        if args.foreground_only and args.background_depth_tolerance is None:
            raise RuntimeError(
                "--foreground-only requires --background-depth-tolerance."
            )
        valid_3d = filter_background_plane(
            points, cam_pts, valid_3d, args, "phase"
        )
        if not np.any(valid_3d):
            raise RuntimeError("Phase decoding produced no valid 3D points.")
        residuals = projector_reprojection_residuals(
            points[:, valid_3d], proj_pts[valid_3d], triangulator
        )
        log_projector_reprojection("Phase", residuals)
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_ply(str(output_path), points[:, valid_3d])
        np.save(output_path.with_suffix(".phase_x.npy"), phase_x)
        np.save(output_path.with_suffix(".phase_y.npy"), phase_y)
        np.save(
            output_path.with_suffix(".projector_x.npy"),
            projector_x.astype(np.float32),
        )
        np.save(
            output_path.with_suffix(".projector_y.npy"),
            projector_y.astype(np.float32),
        )
        np.save(output_path.with_suffix(".projector_valid.npy"), valid)
        print(
            f"Valid phase 3D points: {valid_3d.sum()}/{len(valid_3d)}; "
            f"depth range: {points[2, valid_3d].min():.3f}-"
            f"{points[2, valid_3d].max():.3f} m"
        )
        print(f"Point cloud written to {output_path}")
        print("Final projector coordinates and decode mask saved beside the point cloud.")
        print("Phase note: twelve frames were used with coarse/fine phase unwrapping.")
    finally:
        camera.stop_cam()
        projector.close()


def clipped_fraction(frame, args, level=254):
    """Fraction of the scan area where any channel has hit the sensor ceiling.

    Measured inside the camera ROI when one is known, because the rest of the
    frame is unlit room that would dilute the number the exposure search cares
    about.
    """
    frame = np.asarray(frame)
    roi = getattr(args, "camera_roi", None)
    if roi is not None:
        x, y, width, height = roi
        frame = frame[y:y + height, x:x + width]
    if not frame.size:
        return 0.0
    channel_max = frame.max(axis=2) if frame.ndim == 3 else frame
    return float((channel_max >= level).mean())


def capture_settled_frame(camera, args, timeout=5.0):
    deadline = time.monotonic() + timeout
    frame = None
    while frame is None and time.monotonic() < deadline:
        frame = camera.get_frame()
        wait_key(10)
    return frame


def adjust_exposure_for_highlights(projector, camera, args):
    """Darken the camera until the bright reference frame stops clipping.

    Structured light needs the brightest projected level to stay inside the
    sensor's range: once a channel saturates, the phase it carried is gone, and
    the decode has nothing to recover. Automatic exposure meters the whole
    room, which here is mostly unlit, so it opens up until the projected
    rectangle burns out -- on this rig that discarded most of the subject's
    face. Candidates run bright to dark, so the first one that clears the
    target is the brightest usable setting, which keeps the most signal in the
    dark parts of the subject.
    """
    if args.no_auto_exposure or args.exposure is not None:
        return None
    if not hasattr(camera, "set_exposure"):
        return None
    white, _ = reference_frames(
        (args.projector_height, args.projector_width),
        args.phase_mean,
        args.phase_amplitude,
    )
    projector.show(white)
    wait_key(int(1000 * args.projector_settle) or 1)
    frame = capture_settled_frame(camera, args)
    if frame is None:
        print("Exposure check skipped: the camera produced no frame.")
        return None
    before = clipped_fraction(frame, args)
    print(
        f"Exposure check: {100 * before:.1f}% of the scan area clips at automatic "
        f"exposure (target is under {100 * args.exposure_clip_target:.1f}%)."
    )
    if before <= args.exposure_clip_target:
        return None
    for candidate in args.exposure_candidates:
        if not camera.set_exposure(candidate):
            print(f"Exposure {candidate:g} was rejected by the camera driver.")
            continue
        camera.settle()
        frame = capture_settled_frame(camera, args)
        if frame is None:
            continue
        clipped = clipped_fraction(frame, args)
        print(f"  exposure {candidate:g}: {100 * clipped:.1f}% clipped.")
        if clipped <= args.exposure_clip_target:
            print(f"Using manual exposure {candidate:g}.")
            return candidate
    print(
        "Exposure search did not reach the target. The scan will lose the "
        "brightest surfaces; lower --exposure by hand, or dim the projector."
    )
    return getattr(camera, "exposure", None)


def color_stripe_fine_periods(args):
    """The fine stripe periods in use, longest first; empty when the pass is off.

    Each period only has to land within half of the next one, so a chain of
    them is far more forgiving than a single jump from the full-width coarse
    phase. Going straight from 1280 to 128 asks the coarse decode to be right
    to within +/-64 px, which a measured face scan could not do: whole patches
    of the face and the wall came back one fringe out, as surfaces duplicated
    about 220 mm apart.
    """
    periods = [int(p) for p in getattr(args, "color_stripe_fine_periods", []) or []]
    periods = [p for p in periods if p > 0]
    if not periods:
        return []
    periods = sorted(set(periods), reverse=True)
    if periods[0] >= args.color_stripe_period:
        raise RuntimeError(
            f"--color-stripe-fine-periods ({periods[0]}) must all be smaller "
            f"than --color-stripe-period ({args.color_stripe_period})."
        )
    return periods


def build_color_stripe_patterns(args):
    """The projector frames to capture, in order, as (name, image) pairs.

    Depth comes from the projector column, so only X gets a fine pass; a fine Y
    pass would cost a frame and barely move the reconstructed points.
    """
    shape = (args.projector_height, args.projector_width)
    patterns = []
    if not args.no_color_stripe_reference:
        white, black = reference_frames(shape, args.phase_mean, args.phase_amplitude)
        patterns += [("white", white), ("black", black)]
    for axis in ("x", "y"):
        patterns.append((
            f"coarse_{axis}",
            generate_color_stripe_pattern(
                shape, args.color_stripe_period,
                args.phase_mean, args.phase_amplitude, axis=axis,
            ),
        ))
    fine_periods = color_stripe_fine_periods(args)
    paired = paired_stripe_periods(args, fine_periods)
    for period in fine_periods:
        patterns.append((
            f"fine_x_{period}",
            generate_color_stripe_pattern(
                shape, period, args.phase_mean, args.phase_amplitude, axis="x",
            ),
        ))
        if period in paired:
            patterns.append((
                f"fine_x_{period}_shifted",
                generate_color_stripe_pattern(
                    shape, period, args.phase_mean, args.phase_amplitude,
                    axis="x", shift=np.pi,
                ),
            ))
    return patterns


def correct_against_flat_surface(points, cam_pts, proj_pts, fine_periods, args):
    """Remove leftover error that repeats with the fringe, using a flat surface in view.

    What survives the gamma correction and the paired capture is still locked
    to the fringe: on a measured scan the wall's depth residual folded by
    fringe phase had an amplitude of 9.1 mm against a total plane RMS of 9.8,
    so nearly all of it repeated with the pattern rather than being noise.

    A flat surface pins it down. Over a plane the projector column is a smooth
    low-order function of camera position, so whatever is left after fitting
    one, and still moves with the fringe, is error. Most scans of a person
    have a wall behind them, and the plane is found rather than assumed --
    see :func:`_dominant_plane`, which has to cut the subject out by depth
    first, because a robust fit will not reject it.

    This is a stronger reference than the phase histogram
    (:func:`correct_phase_nonlinearity`), which only knows that phase should
    be evenly visited. Fitted on half a wall and applied to the other half it
    removed 70% of the ripple there; fitted on the near half and applied to
    the far half, 71%, the two curves agreeing to correlations of 0.96 and
    0.93 -- so the error barely changes over the 1.78 to 3.00 m the wall
    spanned. End to end on the measured scan it took the wall's fringe-locked
    ripple from 9.12 mm to 0.70 mm and plane RMS from 9.75 to 5.75 mm.

    What it does to the face is not measured, and cannot be from one scan: a
    face has no flat reference, and folding its residual by fringe phase
    picks up the face's own shape instead. That measurement gave amplitudes
    between 0.85 and 1.54 px depending only on the order of the polynomial
    subtracted, so it says nothing. The case for applying it to the subject
    rests on the error being the same at every depth the wall covered. The
    per-pixel depth noise over the face did improve, 1.67 to 1.59 mm, and
    slightly more of the face survived.

    The correction is skipped unless a plane is found that holds enough of
    the scan and spans enough fringes to average out real surface detail,
    and unless the curve it produces is small enough to be an error rather
    than a misfit.
    """
    if not getattr(args, "color_stripe_flat_reference", True) or not fine_periods:
        return proj_pts
    period = float(fine_periods[-1])
    depth = points[2]
    usable = np.isfinite(depth) & (depth > args.min_depth) & (depth < args.max_depth)
    if usable.sum() < 4000:
        return proj_pts
    plane = _dominant_plane(points, usable)
    if plane is None:
        print(
            "Flat-surface check: no flat surface behind the subject to measure "
            "against; leaving the coordinates alone."
        )
        return proj_pts
    column = proj_pts[:, 0].astype(np.float64)
    if (column[plane].max() - column[plane].min()) / period < 3.0:
        print("Flat-surface check: the flat surface spans too few fringes to measure.")
        return proj_pts
    curve = _fringe_locked_curve(column, cam_pts, plane, period)
    if curve is None:
        return proj_pts
    amplitude = float(curve.std() * np.sqrt(2))
    if amplitude > period / 8.0:
        print(
            f"Flat-surface check: the measured ripple of {amplitude:.2f} px is too "
            "large to be phase error; leaving the coordinates alone."
        )
        return proj_pts
    print(
        f"Flat-surface check: {int(plane.sum()):,} points on a flat surface give a "
        f"fringe-locked error of {amplitude:.2f} projector px; correcting."
    )
    bins = len(curve)
    position = np.mod(column, period) / period * bins
    centres = np.arange(bins) + 0.5
    correction = np.interp(
        position,
        np.r_[centres - bins, centres, centres + bins],
        np.r_[curve, curve, curve],
    )
    corrected = proj_pts.copy().astype(np.float32)
    corrected[:, 0] = column - correction
    return corrected


def _dominant_plane(points, usable, rounds=6, tolerance=0.02):
    """The largest flat surface behind the subject, as a boolean mask.

    The subject has to be excluded by depth before anything is fitted, not
    trimmed away as outliers afterwards. A person is a large, coherent part
    of the scan -- 22,000 of 54,000 points on the measured capture -- so a
    robust fit started on everything settles into a compromise between the
    person and the wall and stays there: it kept 44,978 points of 54,547,
    which is to say it rejected almost nothing, and tightening the trim
    changed the count by two. The curve measured off that blend still had
    about the right amplitude, 0.91 projector px against 1.02, but the wrong
    shape, and applying it removed only half the ripple instead of nearly
    all of it.

    Tightening the inlier band instead is self-defeating. The ripple being
    measured is 9 mm on a wall whose total spread is 10 mm, so any tolerance
    tight enough to reject the person also keeps only the points where the
    ripple passes through zero. Searching for the plane by RANSAC at
    tolerances from 6 to 20 mm bore that out: the tighter the band, the
    smaller the measured amplitude and the less ripple came out.
    """
    behind = _behind_the_subject(points[2], usable)
    if behind is None:
        return None
    keep = behind
    x, y, z = points[0], points[1], points[2]
    for _ in range(rounds):
        if keep.sum() < 2000:
            return None
        design = np.column_stack([x[keep], y[keep], np.ones(int(keep.sum()))])
        coefficients, *_ = np.linalg.lstsq(design, z[keep], rcond=None)
        residual = z - (x * coefficients[0] + y * coefficients[1] + coefficients[2])
        spread = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep])))
        keep = behind & (np.abs(residual - np.median(residual[keep]))
                         <= max(2.5 * spread, tolerance))
    return keep if keep.sum() >= 2000 else None


def _behind_the_subject(depth, usable, bins=120, smooth=0.05, far_percentile=90.0):
    """Everything past the valley that separates the subject from the background.

    The cut is the emptiest depth between the subject and the background,
    which is where one surface ends and the next begins. Both ends of that
    search have to be found carefully.

    The near end is :func:`foreground_depth_center`, the subject's peak. Its
    far edge is not usable here: :func:`_mode_edge` stops at the first place
    the density turns upwards, which on a person is still inside the person
    -- the face peaked at 1.27 m, the chest and shoulders at 1.42 m, and the
    edge walk stopped at 1.32 m, well short of the 1.66 m where the body
    actually ended.

    The far end cannot be the median either. The median is only on the
    background when the background is the larger surface, and on the
    measured capture the person held more pixels than the wall, putting the
    median at 1.59 m -- on the person. A high percentile is on the
    background whenever there is one, and the cut it produced was the same
    1.78 m for every percentile from 70 to 95, and for every histogram
    resolution tried.

    Nothing is returned unless the valley is a real separation, so a scan
    with the subject against the background is left alone rather than cut at
    an arbitrary depth.
    """
    depths = np.asarray(depth[usable], dtype=np.float64)
    if len(depths) < 2000:
        return None
    centre = foreground_depth_center(depths, 0.20, 0.10)
    far = float(np.percentile(depths, far_percentile))
    if far <= centre:
        return None
    width = max((depths.max() - depths.min()) / bins, 1e-4)
    edges = np.arange(depths.min(), depths.max() + width, width)
    if len(edges) < 8:
        return None
    counts, _ = np.histogram(depths, bins=edges)
    span = max(min(int(round(smooth / width)), (len(counts) - 1) // 2), 1)
    kernel = np.ones(2 * span + 1) / (2 * span + 1)
    density = np.convolve(counts.astype(np.float64), kernel, mode="same")
    centres = (edges[:-1] + edges[1:]) / 2.0
    low = int(np.searchsorted(centres, centre))
    high = int(np.searchsorted(centres, far))
    if high - low < 3:
        return None
    valley = low + int(np.argmin(density[low:high + 1]))
    shoulders = min(density[low:valley + 1].max(), density[valley:high + 1].max())
    if density[valley] > 0.5 * shoulders:
        return None
    return usable & (depth >= centres[valley])


def _fringe_locked_curve(column, cam_pts, plane, period, bins=36, order=3):
    """How far the column strays from a smooth fit, averaged by position in the fringe."""
    x = (cam_pts[plane, 0].astype(np.float64) - 640.0) / 640.0
    y = (cam_pts[plane, 1].astype(np.float64) - 360.0) / 360.0
    design = np.column_stack(
        [x ** i * y ** j for i in range(order + 1) for j in range(order + 1 - i)]
    )
    target = column[plane]
    keep = np.ones(len(target), dtype=bool)
    residual = np.zeros(len(target))
    for _ in range(6):
        coefficients, *_ = np.linalg.lstsq(design[keep], target[keep], rcond=None)
        residual = target - design @ coefficients
        spread = 1.4826 * np.median(np.abs(residual[keep] - np.median(residual[keep])))
        if spread <= 0:
            return None
        keep = np.abs(residual - np.median(residual[keep])) <= 2.5 * spread
    index = (np.mod(target[keep], period) / period * bins).astype(int) % bins
    inside = residual[keep]
    curve = np.zeros(bins)
    for slot in range(bins):
        chosen = index == slot
        if chosen.sum() < 30:
            return None
        curve[slot] = np.median(inside[chosen])
    return curve - curve.mean()


def report_ambient_light(frames, floor_fraction=0.5):
    """Say how much of what the camera sees is the projector, and how much is the room.

    Everything downstream reads the projector's contribution, so room light is
    not a background to subtract but noise to compete with: its shot noise
    lands on every stripe frame. A scan taken with the lights on measured 140
    counts of room light against 64 from the projector inside the lit
    rectangle, a per-pixel signal-to-noise of about 5, and came back with half
    the usable pixels and twice the roughness of the same rig in the dark.
    That is invisible in the decode, which fails quietly, so it is worth
    saying at capture time.
    """
    white, black = frames.get("white"), frames.get("black")
    if white is None or black is None:
        return None
    white = np.asarray(white, dtype=np.float32).max(axis=2)
    black = np.asarray(black, dtype=np.float32).max(axis=2)
    projected = white - black
    lit = projected > 40.0
    if lit.sum() < 500:
        print("Ambient check: the projector lights too little of the frame to judge.")
        return None
    ambient = float(np.median(black[lit]))
    signal = float(np.median(projected[lit]))
    share = signal / max(signal + ambient, 1.0)
    print(
        f"Ambient check: inside the lit area the projector adds {signal:.0f} counts "
        f"over {ambient:.0f} counts of room light ({100 * share:.0f}% of the signal "
        f"is the projector)."
    )
    if share < floor_fraction:
        print(
            "  Room light dominates. Its shot noise is on every stripe frame, so "
            "depth will be rough and much of the subject will decode as invalid. "
            "Turn the lights off or draw the blinds and scan again."
        )
    return share


def paired_stripe_periods(args, periods):
    """Which fine periods get a second frame half a period along.

    Only the finest period sets how precisely depth is read; the coarser ones
    exist to pick the right fringe, and have whole pixels of margin for that.
    So the default pairs the finest alone, for one extra frame.
    """
    mode = getattr(args, "color_stripe_pairing", "finest")
    if mode == "none" or not periods:
        return []
    if mode == "all":
        return list(periods)
    return [periods[-1]]


def decode_color_stripe_frames(frames, args):
    """Projector coordinates and a validity mask from the captured stripe frames.

    ``frames`` maps the names in :func:`build_color_stripe_patterns` to camera
    images. With the bright/dark reference pair, each stripe frame is rescaled
    per pixel and channel before decoding, which removes the channel imbalance
    the three-step formula would otherwise read as phase. With a fine pass, the
    coarse decode only has to pick the right fine fringe, so projector X no
    longer carries the full-period phase error into depth.

    Returns the projector X and Y coordinates, the joint validity mask, and a
    per-stage mask dictionary, which says which pattern a sparse decode came
    from rather than only that one did.
    """
    coarse_period = args.color_stripe_period
    fine_periods = color_stripe_fine_periods(args)
    use_reference = not args.no_color_stripe_reference
    contrast = None

    def prepare(name):
        nonlocal contrast
        image = frames[name]
        if not use_reference:
            return image, True
        if contrast is None:
            contrast = reference_contrast_mask(
                frames["white"], frames["black"], args.color_stripe_min_span,
            )
        scaled = normalize_with_reference(
            image, frames["white"], frames["black"],
            args.phase_mean, args.phase_amplitude,
        )
        return debayer_blur(scaled, args.color_stripe_channel_blur), False

    image_x, normalize_x = prepare("coarse_x")
    coarse_x, mask_x = decode_color_stripes(
        image_x, coarse_period, args.modulation_threshold,
        normalize_channels=normalize_x,
    )
    # The vertical pattern spans only part of its cycle, so percentile
    # normalization would distort it; the reference pair does not.
    image_y, _ = prepare("coarse_y")
    projector_y, mask_y = decode_color_stripes(
        image_y, coarse_period, args.modulation_threshold,
        normalize_channels=False,
    )

    coverage = {"coarse x": mask_x, "coarse y": mask_y}
    projector_x, mask = coarse_x, mask_x & mask_y
    if fine_periods:
        # Only the fringe number comes from the guide, so smoothing it costs no
        # precision while making a wrong fringe much less likely.
        guide = smooth_phase_coordinate(
            coarse_x, coarse_period,
            mask_x & (contrast if contrast is not None else mask_x),
            args.color_stripe_coarse_smoothing,
        )
        guide_period = coarse_period
        for period in fine_periods:
            # The fine pattern repeats many times across the frame, so without
            # the reference pair its per-channel percentiles are meaningful.
            image_fine, normalize_fine = prepare(f"fine_x_{period}")
            fine_x, mask_fine = decode_color_stripes(
                image_fine, period, args.modulation_threshold,
                normalize_channels=normalize_fine,
            )
            twin = frames.get(f"fine_x_{period}_shifted")
            if twin is not None:
                # The paired difference carries no brightness of its own, so
                # the mask has to keep coming from the plain frame.
                shifted, _ = prepare(f"fine_x_{period}_shifted")
                fine_x, _ = decode_color_stripes(
                    paired_channel_difference(image_fine, shifted),
                    period, -1.0, normalize_channels=False,
                )
            fine_x = correct_phase_nonlinearity(
                fine_x, period,
                mask_fine & (contrast if contrast is not None else mask_fine),
                args.color_stripe_phase_harmonics,
            )
            projector_x = unwrap_phase_coordinate(
                guide / guide_period * 2 * np.pi,
                fine_x / period * 2 * np.pi,
                guide_period,
                period,
            )
            mask = mask & mask_fine
            coverage[f"fine x {period}"] = mask_fine
            guide, guide_period = projector_x, coarse_period
    if contrast is not None:
        mask = mask & contrast
        coverage["reference contrast"] = contrast
    coverage["both axes"] = mask
    return projector_x, projector_y, mask, coverage


def run_color_stripes_hardware(args, calibration):
    patterns = build_color_stripe_patterns(args)
    fine_periods = color_stripe_fine_periods(args)
    projector, camera = create_hardware_devices(args, "Color stripes", calibration)
    camera_stopped = False
    try:
        roi_preview = np.zeros(
            (args.projector_height, args.projector_width), dtype=np.uint8
        )
        args.camera_roi = select_camera_roi(camera, projector, roi_preview, args)
        if args.camera_roi is None:
            print(f"Color-stripe camera ROI: full frame ({args.width}x{args.height}).")
        else:
            x, y, width, height = args.camera_roi
            frame_area = args.width * args.height
            roi_percent = 100.0 * width * height / frame_area
            print(
                "Color-stripe camera ROI: "
                f"x={x}, y={y}, width={width}, height={height} "
                f"({roi_percent:.1f}% of {args.width}x{args.height} frame)."
            )
        adjust_exposure_for_highlights(projector, camera, args)
        print(
            f"Color-stripe capture: {len(patterns)} frames "
            f"({', '.join(name for name, _ in patterns)}); coarse period "
            f"{args.color_stripe_period} px, fine periods "
            f"{' -> '.join(str(p) for p in fine_periods) if fine_periods else 'off'}."
        )
        captures = capture_color_frames(
            projector, camera, [pattern for _, pattern in patterns], args
        )
        frames = {name: capture for (name, _), capture in zip(patterns, captures)}
        report_ambient_light(frames)

        capture_dir = Path(args.output).parent
        capture_dir.mkdir(parents=True, exist_ok=True)
        for (name, pattern), capture in zip(patterns, captures):
            cv2.imwrite(str(capture_dir / f"color_stripes_{name}_camera.png"), capture)
            cv2.imwrite(str(capture_dir / f"color_stripes_{name}_pattern.png"), pattern)
        projector_x, projector_y, decoded, coverage = decode_color_stripe_frames(
            frames, args
        )
        decoded_count = int(decoded.sum())
        print(
            "Color-stripe decode coverage: "
            + ", ".join(
                f"{label} {int(mask.sum()):,}/{mask.size:,}"
                for label, mask in coverage.items()
            )
            + " camera pixels."
        )
        valid = decoded & projector_coordinate_mask(
            projector_x,
            projector_y,
            args.projector_width,
            args.projector_height,
        )
        print(
            "Color-stripe correspondences inside projector bounds: "
            f"{int(valid.sum()):,}/{decoded_count:,} jointly decoded pixels."
        )
        ys, xs = np.nonzero(valid)
        cam_pts = np.column_stack((xs, ys)).astype(np.float32)
        proj_x = projector_x[ys, xs]
        proj_y = projector_y[ys, xs]
        proj_pts = np.column_stack((proj_x, proj_y)).astype(np.float32)
        roi = camera_roi_mask(cam_pts, args)
        roi_count = int(roi.sum())
        print(
            f"Color-stripe pixels inside ROI: {roi_count:,}/{len(cam_pts):,} "
            "jointly decoded pixels."
        )
        cam_pts, proj_pts = cam_pts[roi], proj_pts[roi]
        if not len(cam_pts):
            raise RuntimeError("Color stripe decoding produced no valid ROI pixels.")
        triangulator = make_triangulator(args, calibration)
        points = triangulator.triangulate(cam_pts, proj_pts)
        proj_pts = correct_against_flat_surface(
            points, cam_pts, proj_pts, fine_periods, args
        )
        points = triangulator.triangulate(cam_pts, proj_pts)
        valid = (
            np.isfinite(points[2])
            & (points[2] > args.min_depth)
            & (points[2] < args.max_depth)
        )
        total_roi_points = len(valid)
        print(
            f"Color-stripe points in depth range "
            f"({args.min_depth:.3f}-{args.max_depth:.3f} m): "
            f"{int(valid.sum()):,}/{total_roi_points:,}."
        )
        if not np.any(valid):
            raise RuntimeError(
                "No color-stripe points survived the configured depth range "
                f"({args.min_depth:.3f}-{args.max_depth:.3f} m). Check the "
                "camera resolution, ROI, and scanner calibration."
            )
        if args.foreground_only and args.background_depth_tolerance is None:
            raise RuntimeError(
                "--foreground-only requires --background-depth-tolerance."
            )
        valid = filter_background_plane(
            points, cam_pts, valid, args, "color-stripe"
        )
        print(
            "Color-stripe points after background-plane filter: "
            f"{int(valid.sum()):,}/{total_roi_points:,}."
        )
        valid = filter_local_depth_outliers(points, cam_pts, valid, args)
        print(
            "Color-stripe points after local-outlier filter: "
            f"{int(valid.sum()):,}/{total_roi_points:,}."
        )
        valid = filter_depth_band(points, valid, args, "color-stripe")
        print(
            "Color-stripe points after depth-band filter: "
            f"{int(valid.sum()):,}/{total_roi_points:,}."
        )
        if not np.any(valid):
            raise RuntimeError("Calibration produced no valid color-stripe points.")
        output_path = Path(args.output)
        write_ply(str(output_path), points[:, valid])
        print(
            f"Valid color-stripe points: {valid.sum()}/{len(valid)}; "
            f"depth range: {points[2, valid].min():.3f}-"
            f"{points[2, valid].max():.3f} m"
        )
        print(f"Point cloud written to {output_path}")
        print(
            f"RGB color-stripe reconstruction completed from "
            f"{len(patterns)} projected frames."
        )
        if args.projector_finished_file:
            camera.stop_cam(preserve_projector=True)
            camera_stopped = True
            projector.show(
                np.zeros(
                    (args.projector_height, args.projector_width, 3),
                    dtype=np.uint8,
                )
            )
            wait_key(50)
            Path(args.projector_finished_file).touch()
            release_path = Path(args.projector_finish_release_file)
            while not release_path.exists():
                wait_key(100)
    finally:
        if not camera_stopped:
            camera.stop_cam()
        projector.close()


def run_roi_detection(args):
    calibration = load_calibration(args) if args.simulate else None
    projector, camera = create_hardware_devices(args, "ROI detection", calibration)
    camera_stopped = False
    try:
        preview = np.zeros(
            (args.projector_height, args.projector_width), dtype=np.uint8
        )
        roi = select_camera_roi(camera, projector, preview, args)
        if roi is None:
            raise RuntimeError("ROI-only mode did not produce a camera ROI.")
        if args.hold_projector:
            camera.stop_cam(preserve_projector=True)
            camera_stopped = True
            projector.show(
                np.zeros(
                    (args.projector_height, args.projector_width, 3),
                    dtype=np.uint8,
                )
            )
            wait_key(50)
        x, y, width, height = (int(value) for value in roi)
        print(
            "ROI_RESULT="
            + json.dumps(
                {"x": x, "y": y, "width": width, "height": height},
                separators=(",", ":"),
            ),
            flush=True,
        )
        if args.hold_projector:
            release_path = Path(args.projector_release_file)
            while not release_path.exists():
                wait_key(100)
    finally:
        if not camera_stopped:
            camera.stop_cam()
        projector.close()


def run_blank_projector(args):
    projector = ProjectorWindow(
        "Dashboard idle",
        size=(args.projector_width, args.projector_height),
        fallback_x=args.projector_x,
    )
    try:
        projector.show(
            np.zeros(
                (args.projector_height, args.projector_width, 3),
                dtype=np.uint8,
            )
        )
        wait_key(50)
        Path(args.projector_ready_file).touch()
        release_path = Path(args.projector_release_file)
        while not release_path.exists():
            wait_key(100)
    finally:
        projector.close()


def make_triangulator(args, calibration):
    return Triangulate(
        cam_size=(args.width, args.height),
        cam_mtx=calibration["cam_mtx"],
        cam_dist=calibration["cam_dist"],
        proj_size=(args.projector_width, args.projector_height),
        proj_calib_size=(args.projector_calibration_width, args.projector_calibration_height),
        proj_mtx=calibration["proj_mtx"],
        proj_dist=calibration["proj_dist"],
        proj_R=calibration["proj_R"],
        proj_T=calibration["proj_T"],
    )


def projector_reprojection_residuals(points, projector_points, triangulator):
    points = np.asarray(points, dtype=np.float64)
    projector_points = np.asarray(projector_points, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] != 3:
        raise ValueError("points must have shape (3, N).")
    if projector_points.shape != (points.shape[1], 2):
        raise ValueError("projector_points must have shape (N, 2).")

    camera_points = points.T
    valid = np.isfinite(camera_points).all(axis=1) & np.isfinite(
        projector_points
    ).all(axis=1)
    residuals = np.full(projector_points.shape, np.nan, dtype=np.float64)
    if not np.any(valid):
        return residuals

    rotation_vector, _ = cv2.Rodrigues(triangulator.proj_R)
    projected, _ = cv2.projectPoints(
        camera_points[valid],
        rotation_vector,
        triangulator.proj_T,
        triangulator.proj_mtx,
        triangulator.proj_dist,
    )
    residuals[valid] = projected.reshape(-1, 2) - projector_points[valid]
    return residuals


def log_projector_reprojection(label, residuals):
    residuals = np.asarray(residuals, dtype=np.float64)
    finite = residuals[np.isfinite(residuals).all(axis=1)]
    if not len(finite):
        raise RuntimeError(f"No finite {label.lower()} projector reprojection residuals.")

    signed_median = np.median(finite, axis=0)
    absolute = np.abs(finite)
    absolute_median = np.median(absolute, axis=0)
    absolute_p90 = np.percentile(absolute, 90, axis=0)
    print(
        f"{label} projector reprojection residual (px): "
        f"signed median x/y={signed_median[0]:.2f}/{signed_median[1]:.2f}; "
        f"absolute median x/y={absolute_median[0]:.2f}/{absolute_median[1]:.2f}; "
        f"absolute p90 x/y={absolute_p90[0]:.2f}/{absolute_p90[1]:.2f}."
    )
    print(
        "Projector X is constrained by the light-sheet triangulation; "
        "the Y residual is the more informative consistency check."
    )


def unwrap_phase_coordinate(coarse_phase, fine_phase, coarse_period, fine_period):
    coarse = phase_to_projector_x(coarse_phase, coarse_period)
    fine = phase_to_projector_x(fine_phase, fine_period)
    order = np.rint((coarse - fine) / fine_period)
    return fine + order * fine_period


def camera_roi_mask(points, args):
    if args.camera_roi is None:
        return np.ones(len(points), dtype=bool)
    x, y, width, height = args.camera_roi
    return (
        (points[:, 0] >= x)
        & (points[:, 0] < x + width)
        & (points[:, 1] >= y)
        & (points[:, 1] < y + height)
    )


def projector_coordinate_mask(projector_x, projector_y, width, height):
    return (
        np.isfinite(projector_x)
        & np.isfinite(projector_y)
        & (projector_x >= 0)
        & (projector_x < width)
        & (projector_y >= 0)
        & (projector_y < height)
    )


def build_camera_roi_mask(args):
    mask = np.ones((args.height, args.width), dtype=np.uint8) * 255
    if args.camera_roi is None:
        return mask
    x, y, width, height = args.camera_roi
    mask.fill(0)
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(args.width, x + width)
    y1 = min(args.height, y + height)
    if x1 > x0 and y1 > y0:
        mask[y0:y1, x0:x1] = 255
    return mask


def filter_background_plane(points, cam_pts, valid, args, label):
    if args.foreground_only and args.background_depth_tolerance is None:
        raise RuntimeError(
            "--foreground-only requires --background-depth-tolerance."
        )
    if args.background_depth_tolerance is None:
        return valid
    if args.camera_roi is None:
        x, y, width, height = 0, 0, args.width, args.height
    else:
        x, y, width, height = args.camera_roi
    side_border = (cam_pts[:, 0] < x + width * 0.12) | (
        cam_pts[:, 0] >= x + width * 0.88
    )
    top_border = cam_pts[:, 1] < y + height * 0.12
    upper_side_border = side_border & (cam_pts[:, 1] < y + height * 0.60)
    border = top_border | upper_side_border
    border_indices = np.flatnonzero(valid & border)
    if len(border_indices) < 20:
        raise RuntimeError(
            f"Not enough valid {label} ROI-border points to estimate "
            "the background plane."
        )
    background_points = points[:, border_indices].T
    design = np.column_stack(
        (background_points[:, 0], background_points[:, 1], np.ones(len(background_points)))
    )
    band = float(args.background_depth_tolerance)
    fit_band = max(band, 0.01)
    rng = np.random.default_rng(getattr(args, "seed", 0))
    minimum_inliers = max(10, int(np.ceil(len(background_points) * 0.05)))
    best_inliers = None
    best_count = 0
    for _ in range(256):
        sample = rng.choice(len(background_points), 3, replace=False)
        sample_design = design[sample]
        if np.linalg.matrix_rank(sample_design) < 3:
            continue
        try:
            coefficients = np.linalg.solve(
                sample_design, background_points[sample, 2]
            )
        except np.linalg.LinAlgError:
            continue
        residuals = background_points[:, 2] - design @ coefficients
        inliers = np.abs(residuals) <= fit_band
        count = int(inliers.sum())
        if count > best_count:
            best_inliers = inliers
            best_count = count

    if best_inliers is None or best_count < minimum_inliers:
        raise RuntimeError(
            f"Could not robustly fit the {label} background plane: "
            f"best fit had {best_count}/{len(background_points)} inliers."
        )

    inliers = best_inliers
    for _ in range(3):
        coefficients, _, _, _ = np.linalg.lstsq(
            design[inliers], background_points[inliers, 2], rcond=None
        )
        residuals = background_points[:, 2] - design @ coefficients
        refined = np.abs(residuals) <= fit_band
        if refined.sum() < minimum_inliers:
            raise RuntimeError(
                f"Could not refine the {label} background plane: "
                f"only {int(refined.sum())}/{len(background_points)} inliers remain."
            )
        if np.array_equal(refined, inliers):
            inliers = refined
            break
        inliers = refined
    coefficients, _, _, _ = np.linalg.lstsq(
        design[inliers], background_points[inliers, 2], rcond=None
    )
    residuals = background_points[:, 2] - design @ coefficients
    inliers = np.abs(residuals) <= fit_band
    if inliers.sum() < minimum_inliers:
        raise RuntimeError(
            f"Could not finalize the {label} background plane fit: "
            f"{int(inliers.sum())}/{len(background_points)} inliers remain."
        )
    inlier_depths = background_points[inliers, 2]
    predicted = (
        coefficients[0] * points[0]
        + coefficients[1] * points[1]
        + coefficients[2]
    )
    difference = points[2] - predicted
    if args.foreground_only:
        plane_valid = valid & (difference < -band)
    else:
        plane_valid = valid & (np.abs(difference) > band)
    median_residual = float(np.median(np.abs(residuals[inliers])))
    print(
        f"{label.capitalize()} background-plane fit: "
        f"{int(inliers.sum()):,}/{len(background_points):,} border inliers "
        f"({100.0 * inliers.mean():.1f}%), median residual "
        f"{median_residual:.3f} m."
    )
    if (
        args.foreground_only
        and plane_valid.sum() < valid.sum() * MIN_FOREGROUND_PLANE_FRACTION
    ):
        border_depth = float(np.median(background_points[:, 2]))
        fallback_valid = valid & (points[2] < border_depth - band)
        print(
            f"{label.capitalize()} background plane retained only "
            f"{int(plane_valid.sum()):,}/{int(valid.sum()):,} points; "
            f"using ROI-border median depth {border_depth:.3f} m as fallback "
            f"(+/-{band:.3f} m foreground margin). Retained "
            f"{int(fallback_valid.sum()):,} points."
        )
        return fallback_valid
    print(
        f"Removed {label} points using a fitted background plane "
        f"(inlier depth {inlier_depths.min():.3f}-"
        f"{inlier_depths.max():.3f} m, +/-{band:.3f} m band)."
    )
    return plane_valid


def filter_local_depth_outliers(points, cam_pts, valid, args):
    """Reject isolated depth spikes while preserving broad surface changes."""
    if args.depth_outlier_tolerance <= 0:
        return valid
    rounded = np.rint(cam_pts).astype(int)
    inside = (
        (rounded[:, 0] >= 0)
        & (rounded[:, 0] < args.width)
        & (rounded[:, 1] >= 0)
        & (rounded[:, 1] < args.height)
    )
    indices = np.flatnonzero(inside & valid)
    if not len(indices):
        return valid
    depth = np.full((args.height, args.width), np.nan, dtype=np.float32)
    depth[rounded[indices, 1], rounded[indices, 0]] = points[2, indices]

    point_x = rounded[indices, 0]
    point_y = rounded[indices, 1]
    neighbors = np.full((len(indices), 25), np.nan, dtype=np.float32)
    column = 0
    for offset_y in range(-2, 3):
        for offset_x in range(-2, 3):
            neighbor_x = point_x + offset_x
            neighbor_y = point_y + offset_y
            in_frame = (
                (neighbor_x >= 0)
                & (neighbor_x < args.width)
                & (neighbor_y >= 0)
                & (neighbor_y < args.height)
            )
            point_indices = np.flatnonzero(in_frame)
            neighbors[point_indices, column] = depth[
                neighbor_y[point_indices], neighbor_x[point_indices]
            ]
            column += 1

    neighbor_count = np.isfinite(neighbors).sum(axis=1)
    local_median = np.nanmedian(neighbors, axis=1)
    keep = np.zeros(len(valid), dtype=bool)
    keep[indices] = (
        (neighbor_count >= 5)
        & (
            np.abs(points[2, indices] - local_median)
            <= args.depth_outlier_tolerance
        )
    )
    return valid & keep


def debayer_blur(image, sigma):
    """Blur each colour channel horizontally, to undo demosaic crosstalk.

    A colour camera samples red and blue on alternate photosites and fills in
    the gaps by interpolation. Colour stripes put the whole signal in colour
    at a spatial frequency that sampling cannot carry, so the interpolation
    guesses, and it guesses differently on even and odd columns. On this rig
    that showed up as a 3.2 px phase difference between adjacent columns --
    a deterministic error, not noise: it did not shrink as the stripes got
    brighter, and it was absent across rows, which the stripes run along.

    Blurring below the sampling grid removes it. A symmetric blur cannot
    shift the phase of a sinusoid, and all three channels get the same one,
    so the three-step solve is untouched; at the default sigma a 128 px
    stripe loses under 1% of its amplitude. Measured on a face scan, this
    cut neighbouring-pixel phase disagreement from 2.80 px to 0.86 px and
    wall flatness from 13.5 mm to 7.7 mm RMS.
    """
    if sigma <= 0:
        return image
    return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=1e-6)


def foreground_depth_center(depths, band, min_fraction):
    """Depth of the nearest surface that holds enough points to be the subject.

    A scan of a person in a room sees at least two surfaces: the subject, and
    the wall behind them. The wall is usually the larger of the two, so the
    median depth lands on the wall -- on a measured scan it sat 936 mm behind
    the face, far enough that a band around it dropped all but 2% of the face.

    The nearest surface is found as a peak in the depth histogram rather than
    by walking a window inwards from the closest points. A window wide enough
    to cover a face is also wide enough to touch the wall behind it, and once
    it does, the larger surface drags it the rest of the way: on this rig the
    face sat 200 mm in front of the wall and a 200 mm window slid onto the
    wall every time. A peak cannot slide, because the valley between the two
    surfaces keeps it where it is.
    """
    depths = np.asarray(depths, dtype=np.float64)
    low, high = float(depths.min()), float(depths.max())
    if high - low < 1e-6:
        return float(np.median(depths))

    width = max(band / 20.0, 1e-4)
    edges = np.arange(low, high + width, width)
    if len(edges) < 4:
        return float(np.median(depths))
    counts, _ = np.histogram(depths, bins=edges)
    # np.convolve(mode="same") returns the longer of its two inputs, so a
    # kernel wider than the histogram would hand back more bins than exist.
    smoothing = max(min(int(round(band / (4.0 * width))), (len(counts) - 1) // 2), 1)
    kernel = np.ones(2 * smoothing + 1) / (2 * smoothing + 1)
    density = np.convolve(counts.astype(np.float64), kernel, mode="same")
    centres = (edges[:-1] + edges[1:]) / 2.0

    reach = max(int(round(band / width)), 1)
    for index in range(len(density)):
        if density[index] <= 0:
            continue
        left = density[index - 1] if index else -1.0
        right = density[index + 1] if index + 1 < len(density) else -1.0
        if density[index] < left or density[index] < right:
            continue
        low_edge = _mode_edge(density, index, -1, reach)
        high_edge = _mode_edge(density, index, +1, reach)
        inside = (depths >= edges[low_edge]) & (depths <= edges[high_edge + 1])
        if inside.mean() >= min_fraction:
            return float(centres[index])
    return float(np.median(depths))


def _mode_edge(density, peak, direction, reach):
    """Last bin belonging to the peak at ``peak``, walking in ``direction``.

    The walk stops at the valley where the density turns upwards again, so a
    small bump in front of a large surface is measured on its own instead of
    borrowing the surface's points: on this rig a sparse near-field peak at
    0.91 m sat close enough to a face at 1.05 m that a plain window around it
    collected the face as well and passed for the subject.
    """
    floor = density[peak]
    edge = peak
    for step in range(1, reach + 1):
        index = peak + direction * step
        if index < 0 or index >= len(density):
            break
        if density[index] > floor + 0.1 * density[peak]:
            break
        floor = min(floor, density[index])
        edge = index
    return min(edge, peak) if direction < 0 else max(edge, peak)


def filter_depth_band(points, valid, args, label):
    if args.depth_band_tolerance <= 0 or valid.sum() < 20:
        return valid
    depths = points[2, valid]
    if args.depth_band_anchor == "median":
        center = float(np.median(depths))
    else:
        center = foreground_depth_center(
            depths, args.depth_band_tolerance, args.depth_band_min_fraction
        )
    spread = float(np.median(np.abs(depths[np.abs(depths - center) <= args.depth_band_tolerance] - center)))
    adaptive_band = min(spread * 4.0, MAX_ADAPTIVE_DEPTH_BAND)
    allowed = max(args.depth_band_tolerance, adaptive_band)
    keep = np.abs(points[2] - center) <= allowed
    print(
        f"Limited {label} Z depth around {center:.3f} m "
        f"to +/-{allowed:.3f} m ({args.depth_band_anchor} anchor; "
        f"ROI median {float(np.median(depths)):.3f} m)."
    )
    return valid & keep


def run_dots_hardware(args, calibration):
    projector_pattern, _ = generate_coded_dot_pattern(
        (args.projector_height, args.projector_width),
        seed=args.seed,
        dot_spacing=args.dot_spacing,
        dot_radius=args.dot_radius,
        density=args.dot_density,
    )
    projector, camera = create_hardware_devices(args, "Coded dots", calibration)
    try:
        args.camera_roi = select_camera_roi(camera, projector, projector_pattern, args)
        projector.show(projector_pattern)
        shown_at = time.monotonic()
        if not args.no_preview:
            cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)
        print(capture_prompt("Pattern", args))
        frame, frame_time = None, 0.0
        first_frame_deadline = time.monotonic() + 5.0
        while True:
            candidate = camera.get_frame()
            if candidate is not None:
                frame, frame_time = candidate, time.monotonic()
                show_camera_frame(frame, args)
            key = wait_key(1) & 0xFF
            if key == ord("q"):
                return
            if key == ord(" ") or auto_capture_ready(args, shown_at, frame_time):
                if frame is None:
                    if time.monotonic() < first_frame_deadline:
                        print("Waiting for the first camera frame...")
                        continue
                    raise RuntimeError(
                        "Camera opened but produced no frames. Check the camera index, "
                        "resolution, and whether another application is using it."
                    )
                camera_image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                break

        capture_dir = Path(args.output).parent
        capture_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(capture_dir / "dots_camera_capture.png"), camera_image)
        cv2.imwrite(str(capture_dir / "dots_projector_pattern.png"), projector_pattern)
        camera_points, projector_points, confidence, diagnostics = decode_coded_dots(
            projector_pattern,
            camera_image,
            camera_mask=build_camera_roi_mask(args),
            geometric_filter=False,
            return_diagnostics=True,
        )
        roi = camera_roi_mask(camera_points, args)
        camera_points = camera_points[roi]
        projector_points = projector_points[roi]
        confidence = confidence[roi]
        print(
            "Coded-dot features: "
            f"detector={diagnostics['detector']}; "
            f"projector={diagnostics['projector_keypoints']}, "
            f"camera={diagnostics['camera_keypoints']}; "
            f"ratio={diagnostics['ratio_matches']}, "
            f"mutual={diagnostics['mutual_matches']}"
        )
        print(f"Accepted coded-dot correspondences: {len(camera_points)}")
        if len(camera_points) < 4:
            raise RuntimeError("Too few coded-dot matches for triangulation.")

        triangulator = make_triangulator(args, calibration)
        points = triangulator.triangulate(camera_points, projector_points)
        valid = (
            np.isfinite(points[2])
            & (points[2] > args.min_depth)
            & (points[2] < args.max_depth)
        )
        valid = filter_background_plane(
            points, camera_points, valid, args, "coded-dot"
        )
        if not np.any(valid):
            raise RuntimeError("Calibration produced no points in front of the camera.")
        depths = points[2, valid]
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_ply(str(output_path), points[:, valid])
        print(
            f"Valid 3D points: {valid.sum()}/{len(valid)}; "
            f"depth range: {depths.min():.3f}-{depths.max():.3f} m; "
            f"median: {np.median(depths):.3f} m"
        )
        print(f"Point cloud written to {output_path}")
        print(f"Mean descriptor confidence: {confidence[valid].mean():.3f}")
    finally:
        camera.stop_cam()
        projector.close()


def run_hardware(args):
    calibration = load_calibration(args)
    if args.algorithm == "phase":
        run_phase_hardware(args, calibration)
    elif args.algorithm == "color_stripes":
        run_color_stripes_hardware(args, calibration)
    else:
        run_dots_hardware(args, calibration)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--camera-preview-file")
    parser.add_argument(
        "--projector-settle",
        type=float,
        default=1.0,
        help="Seconds to wait after showing a pattern before ROI detection.",
    )
    parser.add_argument(
        "--roi-timeout",
        type=float,
        default=0,
        help="Optional ROI detection timeout in seconds (0 waits until tags are found or the user quits).",
    )
    parser.add_argument(
        "--roi-preview-file",
        help="Write live ROI camera preview JPEGs here instead of opening a window.",
    )
    parser.add_argument(
        "--roi-cancel-file",
        help="Cancel ROI detection when this file appears.",
    )
    parser.add_argument("--projector-width", type=int, default=1280)
    parser.add_argument("--projector-height", type=int, default=720)
    parser.add_argument("--projector-x", type=int, default=1920)
    parser.add_argument(
        "--dot-spacing",
        type=int,
        default=20,
        help="Projector-space spacing between coded dots (default: 20).",
    )
    parser.add_argument(
        "--dot-radius",
        type=int,
        default=6,
        help="Projector-space coded-dot radius (default: 6).",
    )
    parser.add_argument(
        "--dot-density",
        type=float,
        default=0.65,
        help="Fraction of dot-grid cells that contain a dot (default: 0.65).",
    )
    parser.add_argument("--hardware", action="store_true")
    parser.add_argument(
        "--roi-only",
        action="store_true",
        help="Project only the AprilTag ROI target, detect it, and exit.",
    )
    parser.add_argument(
        "--hold-projector",
        action="store_true",
        help="After ROI detection, show a black projector image until released.",
    )
    parser.add_argument(
        "--projector-release-file",
        help="Release a held black projector window when this file appears.",
    )
    parser.add_argument(
        "--blank-projector",
        action="store_true",
        help="Show a fullscreen black projector image until released.",
    )
    parser.add_argument(
        "--projector-ready-file",
        help="Signal that the persistent blank projector window is ready.",
    )
    parser.add_argument(
        "--projector-finished-file",
        help="Signal that scanning is complete and the projector is showing black.",
    )
    parser.add_argument(
        "--projector-finish-release-file",
        help="Release the scan projector after the idle blank is ready.",
    )
    parser.add_argument(
        "--auto-capture",
        action="store_true",
        help="Capture each pattern automatically --projector-settle seconds after "
        "showing it, instead of waiting for SPACE (used by the dashboard).",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Do not open the camera preview window.",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="With --hardware: use a simulated projector and camera looking at a "
        "flat wall (simulated_rig.py), to check the pipeline runs without the rig.",
    )
    parser.add_argument(
        "--simulate-distance",
        type=float,
        default=0.6,
        help="Distance of the simulated wall from the camera in meters (default: 0.6).",
    )
    parser.add_argument(
        "--algorithm",
        choices=("dots", "phase", "color_stripes"),
        default="dots",
    )
    parser.add_argument("--camera-calibration", default="./data/calib_results/elp_camera")
    parser.add_argument("--projector-calibration", default="./data/calib_results/my_proj")
    parser.add_argument("--stereo-calibration", default="./data/calib_results/my_stereo")
    parser.add_argument("--projector-calibration-width", type=int, default=1280)
    parser.add_argument("--projector-calibration-height", type=int, default=720)
    parser.add_argument("--output", default="./data/point_clouds/coded_dots.ply")
    parser.add_argument("--min-depth", type=float, default=0.2)
    parser.add_argument("--max-depth", type=float, default=3.0)
    parser.add_argument(
        "--depth-outlier-tolerance",
        type=float,
        default=0.03,
        help="Reject isolated depth spikes beyond this local tolerance in meters.",
    )
    parser.add_argument(
        "--depth-band-tolerance",
        type=float,
        default=0.20,
        help=(
            "Minimum Z-depth half-band around the median (m); expands to "
            "four median absolute deviations, with adaptive expansion capped "
            "at 0.30 m."
        ),
    )
    parser.add_argument("--period", type=int, default=24)
    parser.add_argument("--fringe-order", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--phase-period-x", type=int, default=1280)
    parser.add_argument("--phase-period-y", type=int, default=720)
    parser.add_argument("--phase-fine-period-x", type=int, default=64)
    parser.add_argument("--phase-fine-period-y", type=int, default=64)
    parser.add_argument("--fringe-order-x", type=int, default=0)
    parser.add_argument("--fringe-order-y", type=int, default=0)
    parser.add_argument("--phase-mean", type=int, default=127)
    parser.add_argument("--phase-amplitude", type=int, default=100)
    parser.add_argument(
        "--color-stripe-period",
        type=int,
        default=1280,
        help="Projector pixels per RGB stripe cycle for both axes (default: 1280).",
    )
    parser.add_argument(
        "--color-stripe-fine-periods",
        type=int,
        nargs="*",
        default=[320, 128],
        help="Projector pixels per fine RGB stripe cycle, longest first; each "
             "is unwrapped against the one before it, costing one frame each "
             "(default: 320 128). Pass none to disable the fine pass. A single "
             "short period asks too much of the coarse decode and duplicates "
             "surfaces a fringe apart.",
    )
    parser.add_argument(
        "--no-color-stripe-reference",
        action="store_true",
        help="Skip the bright/dark reference frames and normalize the horizontal "
             "stripes from image percentiles instead. Faster by two frames, but "
             "the percentiles are biased wherever the projector lights only part "
             "of the frame, which shows up as depth smear.",
    )
    parser.add_argument(
        "--depth-band-anchor",
        choices=("foreground", "median"),
        default="foreground",
        help="Where to centre the Z band: on the nearest surface big enough to "
             "be the subject (default), or on the median depth, which lands on "
             "the background whenever it fills more of the scan than the subject.",
    )
    parser.add_argument(
        "--depth-band-min-fraction",
        type=float,
        default=0.10,
        help="Smallest share of points a surface must hold to be taken for the "
             "subject by --depth-band-anchor foreground (default: 0.10).",
    )
    parser.add_argument(
        "--color-stripe-phase-harmonics",
        type=int,
        default=8,
        help="How many harmonics of the repeating projector-nonlinearity phase "
             "error to remove (default: 8; 0 disables). It is estimated from "
             "the scan itself and skipped where the surface spans too few "
             "fringes to tell the projector apart from the scene.",
    )
    parser.add_argument(
        "--color-stripe-coarse-smoothing",
        type=float,
        default=8.0,
        help="Gaussian sigma, in camera pixels, for smoothing the coarse phase "
             "before it picks the fine fringe (default: 8; 0 disables). Only "
             "the fringe number comes from the coarse phase, so this costs no "
             "depth precision.",
    )
    parser.add_argument(
        "--color-stripe-min-span",
        type=float,
        default=24.0,
        help="Smallest bright/dark reference gap to accept, in camera counts "
             "(default: 24). Below this the gap is mostly sensor noise and "
             "dividing by it turns that noise into depth error.",
    )
    parser.add_argument(
        "--no-color-stripe-flat-reference",
        dest="color_stripe_flat_reference",
        action="store_false",
        help="Do not measure the leftover fringe-locked error against a flat "
             "surface in the scan. By default the largest flat surface found "
             "(usually the wall behind the subject) is used to measure what "
             "repeats with the fringe, and that is subtracted.",
    )
    parser.add_argument(
        "--color-stripe-pairing",
        choices=("finest", "all", "none"),
        default="finest",
        help="Project each fine pattern a second time, half a period along, "
             "and decode from the difference (default: finest period only). "
             "This cancels each colour channel's own brightness offset and "
             "every even harmonic of its response, which is what a three-step "
             "solve would otherwise turn into ripples. 'all' pairs every fine "
             "period, 'none' restores the single-frame behaviour.",
    )
    parser.add_argument(
        "--color-stripe-channel-blur",
        type=float,
        default=1.5,
        help="Horizontal blur applied to each colour channel before decoding, "
             "in camera pixels (default: 1.5, 0 disables). This removes the "
             "demosaic crosstalk a colour camera introduces when the stripes "
             "carry colour detail finer than its sampling grid.",
    )
    parser.add_argument(
        "--exposure",
        type=float,
        default=None,
        help="Fixed manual camera exposure, disabling the automatic search. "
             "Lower is darker. Note the value in the calibration guide suits "
             "calibration only, where projected dots must not wash out; it is "
             "too dark for scanning a face.",
    )
    parser.add_argument(
        "--no-auto-exposure",
        action="store_true",
        help="Do not adjust exposure before a color-stripe scan, even if the "
             "bright reference frame is clipping.",
    )
    parser.add_argument(
        "--exposure-clip-target",
        type=float,
        default=0.02,
        help="Largest clipped fraction of the scan area the exposure search "
             "will accept (default: 0.02).",
    )
    parser.add_argument(
        "--exposure-candidates",
        type=float,
        nargs="+",
        default=[-3.0, -4.0, -5.0, -6.0, -7.0, -8.0],
        help="Manual exposures the search tries, brightest first; it stops at "
             "the first that clears --exposure-clip-target, so the result is "
             "the brightest setting that does not clip.",
    )
    parser.add_argument("--modulation-threshold", type=float, default=0.15)
    parser.add_argument(
        "--phase-sample-step",
        type=int,
        default=1,
        help="Keep every Nth valid phase pixel (default: 1, keep all).",
    )
    parser.add_argument(
        "--camera-roi",
        type=int,
        nargs=4,
        metavar=("X", "Y", "WIDTH", "HEIGHT"),
        help="Restrict output to a camera rectangle before triangulation.",
    )
    parser.add_argument(
        "--full-frame",
        action="store_true",
        help="Skip ROI detection and scan the complete camera image.",
    )
    parser.add_argument(
        "--manual-roi",
        action="store_true",
        help="Use the interactive ROI selector instead of AprilTag detection.",
    )
    parser.add_argument(
        "--roi-tag-size",
        type=int,
        default=160,
        help="Projector pixels used for each automatic ROI AprilTag.",
    )
    parser.add_argument(
        "--roi-tag-margin",
        type=int,
        default=20,
        help="Projector-pixel margin between each ROI tag and the pattern edge.",
    )
    parser.add_argument(
        "--background-depth-tolerance",
        type=float,
        default=None,
        help="Remove points within this depth (m) of the ROI-border background.",
    )
    parser.add_argument(
        "--foreground-only",
        action="store_true",
        help="Keep only points in front of the estimated ROI-border background.",
    )
    parser.add_argument("--disparity", type=int, default=12)
    parser.add_argument("--noise", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.manual_roi and args.no_preview:
        parser.error("--manual-roi needs the camera preview; drop --no-preview.")
    if args.roi_timeout < 0:
        parser.error("--roi-timeout must be zero or greater.")
    if args.hold_projector and not args.roi_only:
        parser.error("--hold-projector requires --roi-only.")
    if args.hold_projector and not args.projector_release_file:
        parser.error("--hold-projector requires --projector-release-file.")
    if args.blank_projector and not args.projector_release_file:
        parser.error("--blank-projector requires --projector-release-file.")
    if args.blank_projector and not args.projector_ready_file:
        parser.error("--blank-projector requires --projector-ready-file.")
    if bool(args.projector_finished_file) != bool(args.projector_finish_release_file):
        parser.error(
            "--projector-finished-file and --projector-finish-release-file "
            "must be used together."
        )
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.blank_projector:
        run_blank_projector(arguments)
    elif arguments.roi_only:
        if not (arguments.hardware or arguments.simulate):
            raise SystemExit("--roi-only requires --hardware or --simulate.")
        try:
            run_roi_detection(arguments)
        except KeyboardInterrupt:
            print("ROI detection cancelled by user.", flush=True)
            raise SystemExit(130)
    elif arguments.hardware or arguments.simulate:
        run_hardware(arguments)
    else:
        run_synthetic(arguments)
