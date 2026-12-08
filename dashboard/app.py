from flask import Flask, Response, jsonify, redirect, request, session
import argparse
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import face_alignment as alignment

import capture
import database
import recognition

from werkzeug.security import check_password_hash
from datetime import timedelta

# Flask serves everything: the pages and scripts in public/, the camera
# feed, and the API. Run this one file and open http://127.0.0.1:3000.
app = Flask(__name__, static_folder="public", static_url_path="")
app.config.update(
    SECRET_KEY=os.environ.get("SESSION_SECRET"),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    PERMANENT_SESSION_LIFETIME=timedelta(minutes=30)
)

ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME")
ADMIN_PASSWORD_HASH = os.environ.get("ADMIN_PASSWORD_HASH")
HOST = "127.0.0.1"
PORT = 3000 # not 5000: macOS uses port 5000 for AirPlay Receiver
CAMERA_INDEX = 0 # the alignment feed's camera; set from --camera in main
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
NO_FACE_MESSAGE = "place your face in the box"
ALIGNED_MESSAGE = "aligned"
ALIGNED_SECONDS = 1.0 # how long a face must hold still before a scan may start
# How stale an alignment may be when a capture asks for one. The browser drops
# the alignment feed to show the scan feed, so alignment is always a moment
# old by the time the capture request arrives; this is the allowance for that
# and for the round trip, not a window to scan in.
ALIGNMENT_GRACE_SECONDS = 10.0

database.init()

# Camera feed state, shared with the API. The browser polls /api/alignment
# and starts the 3D scan once the face has stayed aligned. The scan stops
# the feed first so the scanner can use the camera.
feed_lock = threading.Lock()
feed_state = {"active": 0, "message": "", "aligned_since": None, "updated": 0.0,
              # When a face last finished holding still. Unlike aligned_since
              # this outlives the feed, because every capture path stops the
              # feed before it scans and then asks whether a face was aligned.
              "aligned_at": 0.0}
feed_stop = threading.Event()
face_detector_lock = threading.Lock()
face_detector = None

# There is one scanner, so only one capture runs at a time.
scan_lock = threading.Lock()


class ScanFailed(Exception):
    """A capture or enrollment that should become an error response."""

    def __init__(self, message, status):
        super().__init__(message)
        self.message = message
        self.status = status


def api_error(message, status):
    return jsonify({"ok": False, "error": message}), status

@app.before_request
def require_admin():
    path = request.path

    if path in ("/users", "/users.html"):
        if not session.get("is_admin"):
            return redirect("/login")

    if path == "/api/users" or path.startswith("/api/users/"):
        if not session.get("is_admin"):
            return jsonify({
                "error": "Unauthorized"
            }), 401

def update_alignment(message):
    """Record the latest alignment message from the camera feed."""
    now = time.time()

    with feed_lock:
        if message != ALIGNED_MESSAGE:
            feed_state["aligned_since"] = None
        elif feed_state["aligned_since"] is None:
            feed_state["aligned_since"] = now

        held = feed_state["aligned_since"]
        if held is not None and now - held >= ALIGNED_SECONDS:
            feed_state["aligned_at"] = now

        feed_state["message"] = message
        feed_state["updated"] = now


def stop_camera_feed(timeout=2.0):
    """Close running camera feeds and wait until the camera is released."""
    feed_stop.set()
    deadline = time.time() + timeout

    while time.time() < deadline:
        with feed_lock:
            if feed_state["active"] == 0:
                return
        time.sleep(0.05)

    app.logger.warning("The camera feed did not stop within %.1f s", timeout)


def open_camera():
    if sys.platform == "darwin":
        backend = cv2.CAP_AVFOUNDATION
    elif sys.platform.startswith("win"):
        backend = cv2.CAP_DSHOW
    else:
        backend = cv2.CAP_ANY
    camera = cv2.VideoCapture(CAMERA_INDEX, backend)
    if camera.isOpened():
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        if sys.platform.startswith("win"):
            camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
    return camera


def get_face_detector():
    global face_detector
    with face_detector_lock:
        if face_detector is None:
            started = time.perf_counter()
            app.logger.info("Loading the OpenCV face-alignment detector")
            detector = alignment.create_face_detector()
            if detector.empty():
                raise RuntimeError("Face detector could not be loaded.")
            face_detector = detector
            app.logger.info(
                "Face alignment detector loaded in %.2f s",
                time.perf_counter() - started,
            )
        return face_detector


def crop_alignment_frame(frame):
    roi = capture.get_camera_roi()
    if roi is None:
        return frame

    x, y, width, height = roi
    frame_height, frame_width = frame.shape[:2]
    scale_x = frame_width / CAMERA_WIDTH
    scale_y = frame_height / CAMERA_HEIGHT
    x0 = max(0, min(frame_width, int(x * scale_x)))
    y0 = max(0, min(frame_height, int(y * scale_y)))
    x1 = max(0, min(frame_width, int((x + width) * scale_x)))
    y1 = max(0, min(frame_height, int((y + height) * scale_y)))
    if x1 <= x0 or y1 <= y0:
        raise RuntimeError("Detected camera ROI is outside the alignment frame.")
    return frame[y0:y1, x0:x1]


def face_aligned_recently():
    """Did a face finish holding still just now?"""
    with feed_lock:
        aligned_at = feed_state["aligned_at"]
    return bool(aligned_at) and (time.time() - aligned_at) <= ALIGNMENT_GRACE_SECONDS


def capture_clouds(count, align=True):
    """Scan with the dashboard feed paused so the scanner can own the camera.

    ``align`` is on by default, so a scan of a person waits for that person
    to be in position: enrollment used to start scanning the moment the scan
    area was found, whoever happened to be in front of the rig and wherever
    they were looking, which is how it came to take face templates of people
    mid-turn. The access scan always waited, but only because the page it is
    driven from chose to; the check lives here now so it holds for every
    caller, and a new one has to say it does not want it.

    The wait itself still belongs to the page, because only a browser holding
    the feed open produces alignment at all, and the person needs to see
    themselves to get into position. What is checked here is that it
    happened: the page drops the alignment feed to show the scan feed, so by
    now the alignment is a moment old rather than live.

    The scanner test passes ``align=False``. It is there to tell you whether
    the rig works, which you want to know when you are pointing it at a wall
    and when nobody can get it to see a face at all.
    """
    if align and not capture.PLACEHOLDER and not face_aligned_recently():
        raise capture.ScannerError(
            "No aligned face to scan. Keep your face in the box on the camera "
            f"feed until it reads \"{ALIGNED_MESSAGE}\", then try again."
        )

    stop_camera_feed()

    try:
        if not capture.PLACEHOLDER and capture.get_camera_roi() is None:
            capture.release_projector_blank()
            roi = capture.detect_roi()
            if roi is None:
                raise capture.ScannerError("ROI detection did not return a scan area.")
            capture.set_camera_roi(roi)
        capture.begin_capture_batch(count)
        clouds = []
        for _ in range(count):
            clouds.append(capture.capture_cloud())
            capture.record_capture_done()
        return clouds
    finally:
        capture.end_capture_batch()
        capture.set_camera_roi(None)
        feed_stop.clear()

def generate_frames():
    """Capture, process, and stream webcam frames."""
    camera_started = time.perf_counter()
    camera = open_camera()
    app.logger.info(
        "Alignment camera opened in %.2f s",
        time.perf_counter() - camera_started,
    )

    if not camera.isOpened():
        camera.release()
        return

    with feed_lock:
        feed_state["active"] += 1

    try:
        face_cascade = get_face_detector()

        # A 3D scan sets feed_stop so the scanner gets the camera.
        while not feed_stop.is_set():
            success, frame = camera.read()
            if success:
                frame = cv2.flip(crop_alignment_frame(frame), 1)

            if not success:
                break

            frame_height, frame_width = frame.shape[:2]
            target = alignment.target_box(frame_width, frame_height)

            target_left, target_top, target_right, target_bottom = target

            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(
                gray_frame,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(80, 80),
            )

            # Draw the target box.
            cv2.rectangle(
                frame,
                (target_left, target_top),
                (target_right, target_bottom),
                (255, 200, 0),
                2,
            )

            if len(faces) == 0:
                update_alignment(NO_FACE_MESSAGE)

                alignment.draw_label(
                    frame,
                    NO_FACE_MESSAGE,
                    (0, 165, 255),
                    (20, 40),
                )
            else:
                face_x, face_y, face_width, face_height = max(
                    faces, key=lambda face: face[2] * face[3]
                )

                face_box = (
                    face_x,
                    face_y,
                    face_x + face_width,
                    face_y + face_height,
                )

                message, color = alignment.alignment_message(
                    face_box, target
                )

                update_alignment(message)

                cv2.rectangle(
                    frame,
                    (face_box[0], face_box[1]),
                    (face_box[2], face_box[3]),
                    color,
                    2,
                )

                alignment.draw_label(
                    frame, message, color, (20, 40)
                )

            # Convert the processed frame to JPEG.
            encoded, buffer = cv2.imencode(".jpg", frame)

            if not encoded:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

    finally:
        camera.release()

        with feed_lock:
            feed_state["active"] -= 1

            # Forget the last message so a new feed starts from scratch.
            if feed_state["active"] == 0:
                feed_state["message"] = ""
                feed_state["aligned_since"] = None


@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/users")
def users():
    return app.send_static_file("users.html")

@app.route("/login")
def login():
    if session.get("is_admin"):
        return redirect("/users")

    return app.send_static_file("login.html")


@app.route("/api/login", methods=["POST"])
def admin_login():
    body = request.get_json(silent=True) or {}

    username = body.get("username", "")
    password = body.get("password", "")

    if not ADMIN_USERNAME or not ADMIN_PASSWORD_HASH or not app.secret_key:
        return jsonify({
            "error": "Admin authentication is not configured."
        }), 503

    if (
        isinstance(username, str)
        and isinstance(password, str)
        and username == ADMIN_USERNAME
        and check_password_hash(ADMIN_PASSWORD_HASH, password)
    ):
        session.clear()
        session["is_admin"] = True
        session.permanent = True

        return jsonify({"ok": True})

    return jsonify({
        "error": "Invalid username or password."
    }), 401


@app.route("/api/logout", methods=["POST"])
def admin_logout():
    session.clear()
    return jsonify({"ok": True})


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/roi_feed")
def roi_video_feed():
    """Stream the scanner subprocess's live ROI camera preview into the page."""
    def frames():
        deadline = time.monotonic() + 3.0
        preview_path = None
        while time.monotonic() < deadline:
            preview_path = capture.get_roi_preview_path()
            if preview_path is not None:
                break
            time.sleep(0.05)
        if preview_path is None:
            return

        last_modified = None
        while capture.get_roi_preview_path() == preview_path:
            try:
                modified = Path(preview_path).stat().st_mtime_ns
                if modified != last_modified:
                    image = Path(preview_path).read_bytes()
                    last_modified = modified
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n"
                        + image
                        + b"\r\n"
                    )
            except FileNotFoundError:
                pass
            time.sleep(0.05)

    return Response(
        frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.route("/api/scan_progress")
def scan_progress():
    """Which scan of a run is being taken, for a page waiting on enrollment.

    Enrollment is one HTTP request that takes several scans, so the page it
    was started from cannot otherwise tell the difference between progress
    and a scanner stuck repeating itself.
    """
    return jsonify({"ok": True, **capture.capture_batch()})


@app.route("/api/scan_feed")
def scan_video_feed():
    """Stream frames published by the scanner processes during a run of scans.

    Enrollment is several scans in a row and each one is a separate scanner
    process with its own preview file, so following a single file ends the
    stream when the first scan does, leaving the page on a frozen frame for
    the rest of the run. This follows whichever preview is current and waits
    through the gaps between scans, for as long as the run is still going.
    """
    def frames():
        deadline = time.monotonic() + 15.0
        streaming = None
        last_modified = None

        while True:
            preview_path = capture.get_scan_preview_path()

            if preview_path is None:
                # Between two scans of a run, or before the first one starts.
                batch = capture.capture_batch()
                if not batch["active"] and (
                    streaming is not None or time.monotonic() >= deadline
                ):
                    return
                time.sleep(0.05)
                continue

            if preview_path != streaming:
                streaming, last_modified = preview_path, None

            try:
                path = Path(preview_path)
                modified = path.stat().st_mtime_ns
                if modified != last_modified:
                    image = path.read_bytes()
                    last_modified = modified
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n"
                        + image
                        + b"\r\n"
                    )
            except FileNotFoundError:
                pass
            time.sleep(0.05)

    return Response(
        frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.route("/health")
def health():
    camera = None

    try:
        get_face_detector()

        camera = open_camera()

        if not camera.isOpened():
            raise RuntimeError(
                f"Could not open camera index {CAMERA_INDEX}."
            )

        success, frame = camera.read()

        if not success or frame is None:
            raise RuntimeError("Could not read a camera frame.")

        return jsonify({
            "ok": True,
            "message": "Camera and face detector are ready."
        })

    except Exception as error:
        app.logger.exception("Health check failed")

        return jsonify({
            "ok": False,
            "error": str(error)
        }), 500

    finally:
        if camera is not None:
            camera.release()


@app.route("/api/alignment")
def alignment_status():
    """How long the face in the camera feed has been aligned."""
    now = time.time()

    with feed_lock:
        running = (
            feed_state["active"] > 0
            and now - feed_state["updated"] < 1.0
        )
        aligned_since = feed_state["aligned_since"]
        message = feed_state["message"]

    return jsonify({
        "ok": True,
        "feed": running,
        "aligned_seconds": ALIGNED_SECONDS,
        "message": message if running else "",
        "aligned_for": (
            round(now - aligned_since, 2)
            if running and aligned_since
            else 0.0
        ),
    })


@app.route("/api/roi", methods=["POST"])
def detect_roi():
    """Detect the projector scan area before starting face alignment."""
    if capture.PLACEHOLDER:
        capture.set_camera_roi(None)
        return jsonify({"ok": True, "skipped": True})

    if not scan_lock.acquire(blocking=False):
        return api_error("The scanner is busy. Try again in a moment.", 409)

    capture.begin_roi_detection()
    stop_camera_feed()
    roi_started = time.perf_counter()
    try:
        roi = capture.detect_roi(preview_to_dashboard=True)
        if roi is None:
            raise capture.ScannerError("ROI detection did not return a scan area.")
        app.logger.info(
            "ROI detection completed in %.2f s",
            time.perf_counter() - roi_started,
        )
        capture.set_camera_roi(roi)
        return jsonify({
            "ok": True,
            "roi": {
                "x": roi[0],
                "y": roi[1],
                "width": roi[2],
                "height": roi[3],
            },
        })
    except capture.ScannerError as error:
        capture.set_camera_roi(None)
        return api_error(str(error), 503)
    finally:
        capture.end_roi_detection()
        feed_stop.clear()
        scan_lock.release()


@app.route("/api/roi/cancel", methods=["POST"])
def cancel_roi():
    """Ask the ROI detector to stop and release the camera/projector."""
    try:
        if not capture.cancel_roi_detection():
            return api_error("No ROI detection is active.", 409)
    except capture.ScannerError as error:
        return api_error(str(error), 500)
    return jsonify({"ok": True})


@app.route("/api/roi/release", methods=["POST"])
def keep_projector_blank():
    """Keep older dashboard pages compatible with the persistent blank screen."""
    try:
        capture.start_projector_blank()
    except capture.ScannerError as error:
        return api_error(str(error), 503)
    return jsonify({"ok": True})


@app.route("/api/scan", methods=["POST"])
def scan():
    """Take one 3D scan and decide whether this person gets in."""
    if not scan_lock.acquire(blocking=False):
        return api_error("The scanner is busy. Try again in a moment.", 409)

    try:
        cloud = capture_clouds(1)[0]
        result = recognition.identify(cloud)
        points = recognition.display_points(cloud)
        thresholds = recognition.thresholds()

    except (capture.ScannerError, recognition.PipelineError) as error:
        return api_error(str(error), 503)

    finally:
        scan_lock.release()

    # faceid names people by user id; the closest match is only logged.
    user_id = int(result.name) if result.name else None
    closest_id = int(result.closest) if result.closest else None

    scan_id = database.add_scan(
        "access",
        cloud,
        user_id=user_id,
        closest_id=closest_id,
        decision=result.decision,
        score=result.score,
        live=result.live,
    )

    return jsonify({
        "ok": True,
        "scan_id": scan_id,
        "decision": result.decision,
        "access": result.decision == "accept",
        "user": database.get_user(user_id) if user_id else None,
        "score": round(result.score, 3),
        "live": round(result.live, 3),
        "thresholds": thresholds,
        "n_points": len(cloud),
        "points": points,
    })


@app.route("/api/scan/test", methods=["POST"])
def test_scan():
    """Take one scan the way an access scan takes it, and report what came back.

    This is the scanner test, and it is only worth anything if it tests the
    scanner people actually use: it goes through :func:`capture_clouds`, the
    same call `/api/scan` and enrollment both make, so it gets the same ROI
    detection, the same harness and the same flags. It used to check that the
    alignment camera opened, which told you nothing about the projector, the
    decode or the point cloud.

    It identifies nobody, decides nothing and records nothing -- a test
    should not land in the access log or grant anyone entry.
    """
    if not scan_lock.acquire(blocking=False):
        return api_error("The scanner is busy. Try again in a moment.", 409)

    try:
        cloud = capture_clouds(1, align=False)[0]
        points = recognition.display_points(cloud)
        found = recognition.face_found(cloud)

    except (capture.ScannerError, recognition.PipelineError) as error:
        return api_error(str(error), 503)

    finally:
        scan_lock.release()

    return jsonify({
        "ok": True,
        "n_points": len(cloud),
        "face_found": found,
        "points": points,
    })


def enroll_face(user_id, name):
    """Scan a person several times and save their face template."""
    if not scan_lock.acquire(blocking=False):
        raise ScanFailed("The scanner is busy. Try again in a moment.", 409)

    try:
        clouds = capture_clouds(recognition.enroll_scan_count())
        n_used = recognition.enroll(user_id, name, clouds)
        return n_used, len(clouds)

    except recognition.EnrollmentError as error:
        raise ScanFailed(f"Could not enroll {name}: {error}.", 422) from error

    except (capture.ScannerError, recognition.PipelineError) as error:
        raise ScanFailed(str(error), 503) from error

    finally:
        scan_lock.release()


@app.route("/api/users", methods=["GET"])
def list_users():
    return jsonify(database.list_users())


@app.route("/api/users", methods=["POST"])
def add_user():
    """Add a person and enroll their face in one sitting."""
    body = request.get_json(silent=True) or {}
    name = str(body.get("name") or "").strip()
    role = str(body.get("role") or "").strip()

    if not name:
        return api_error("Name is required.", 400)

    if len(name) > 100 or len(role) > 100:
        return api_error("Name and role must be 100 characters or fewer.", 400)

    user_id = database.add_user(name, role)

    try:
        n_used, n_taken = enroll_face(user_id, name)

    except ScanFailed as error:
        # Nobody is added without a usable face template.
        database.delete_user(user_id)
        return api_error(error.message, error.status)

    return jsonify({
        "ok": True,
        "user": database.get_user(user_id),
        "n_used": n_used,
        "n_taken": n_taken,
    }), 201


@app.route("/api/users/<int:user_id>/enroll", methods=["POST"])
def reenroll_user(user_id):
    """Replace a person's face template with new scans."""
    user = database.get_user(user_id)

    if user is None:
        return api_error("User not found.", 404)

    try:
        n_used, n_taken = enroll_face(user_id, user["name"])

    except ScanFailed as error:
        # A failed re-enrollment keeps the old template.
        return api_error(error.message, error.status)

    return jsonify({
        "ok": True,
        "user": database.get_user(user_id),
        "n_used": n_used,
        "n_taken": n_taken,
    })


@app.route("/api/users/<int:user_id>", methods=["DELETE"])
def delete_user(user_id):
    """Remove a person with their template and saved scans."""
    if not database.delete_user(user_id):
        return api_error("User not found.", 404)

    recognition.sync()
    return "", 204


@app.route("/api/scans")
def list_scans():
    """Recent enrollment scans and access attempts, newest first."""
    limit = request.args.get("limit", 50, type=int)
    return jsonify(database.recent_scans(max(1, min(limit, 500))))


@app.route("/api/scans/<int:scan_id>")
def get_scan(scan_id):
    """One saved scan with its points for the 3D viewer."""
    found = database.get_scan(scan_id)

    if found is None:
        return api_error("Scan not found.", 404)

    scan_row, cloud = found
    scan_row.pop("path", None)
    scan_row["points"] = (
        recognition.display_points(cloud) if cloud is not None else []
    )
    return jsonify(scan_row)


@app.route("/api/scanner", methods=["GET", "POST"])
def scanner_settings():
    """Which scanner runs; in placeholder mode, which synthetic person is in front of it.

    ``enroll_scans`` is how many separate captures enrolling one person takes.
    The pages show it because the projector runs its whole pattern sequence
    once per capture, and five sequences in a row looks like a scanner stuck
    in a loop unless you were told to expect them.
    """
    if not capture.PLACEHOLDER:
        return jsonify({
            "ok": True,
            "placeholder": False,
            "mode": capture.MODE,
            "enroll_scans": recognition.enroll_scan_count(),
        })

    try:
        if request.method == "POST":
            body = request.get_json(silent=True) or {}
            capture.set_subject(body.get("subject"))

        return jsonify({
            "ok": True,
            "placeholder": True,
            "mode": capture.MODE,
            "enroll_scans": recognition.enroll_scan_count(),
            "subject": capture.get_subject(),
            "subjects": capture.subjects(),
        })

    except ValueError as error:
        return api_error(str(error), 400)

    except capture.ScannerError as error:
        return api_error(str(error), 503)


def parse_args():
    parser = argparse.ArgumentParser(description="Tracen Instruments dashboard")
    parser.add_argument(
        "--scanner",
        choices=capture.MODES,
        default=os.environ.get("TRACEN_SCANNER", "color_stripes"),
        help="color_stripes: the real rig (default); simulated: the same code "
        "with a simulated projector and camera; placeholder: synthetic face scans",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="camera index for the alignment feed and the scanner "
        "(default: 0)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()

    # One camera for alignment and scanning, so "aligned" means aligned for the scanner.
    if arguments.camera is None:
        arguments.camera = 0
    CAMERA_INDEX = arguments.camera
    capture.configure(arguments.scanner, arguments.camera)
    print(f"Scanner: {arguments.scanner}, camera {arguments.camera}")

    try:
        capture.start_projector_blank()
    except capture.ScannerError as error:
        app.logger.error("Could not start the idle projector blank: %s", error)

    detector_started = time.perf_counter()
    app.logger.info("Loading the face-alignment detector")
    try:
        get_face_detector()
    except RuntimeError as error:
        app.logger.error("Face alignment is not available yet: %s", error)
    finally:
        app.logger.info(
            "Face-alignment detector initialization took %.2f s",
            time.perf_counter() - detector_started,
        )

    # Load the recognition model now, so setup problems show up here.
    recognition_started = time.perf_counter()
    app.logger.info("Loading the FaceID model and enrolled gallery")
    try:
        recognition.load()
    except recognition.PipelineError as error:
        print(f"Recognition is not available yet: {error}")
    finally:
        app.logger.info(
            "Recognition model and enrolled gallery initialization took %.2f s",
            time.perf_counter() - recognition_started,
        )

    print(f"Dashboard: http://{HOST}:{PORT}")

    app.run(
        host=HOST,
        port=PORT,
        debug=False,
        threaded=True,
    )