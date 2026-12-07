from flask import Flask, Response, jsonify, request
import argparse
import os
import threading
import time

import cv2
import face_alignment as alignment

import capture
import database
import recognition

# Flask serves everything: the pages and scripts in public/, the camera
# feed, and the API. Run this one file and open http://127.0.0.1:3000.
app = Flask(__name__, static_folder="public", static_url_path="")
HOST = "127.0.0.1"
PORT = 3000 # not 5000: macOS uses port 5000 for AirPlay Receiver
CAMERA_INDEX = 0 # the alignment feed's camera; set from --camera in main
NO_FACE_MESSAGE = "place your face in the box"
ALIGNED_MESSAGE = "aligned"

database.init()

# Camera feed state, shared with the API. The browser polls /api/alignment
# and starts the 3D scan once the face has stayed aligned. The scan stops
# the feed first so the scanner can use the camera.
feed_lock = threading.Lock()
feed_state = {"active": 0, "message": "", "aligned_since": None, "updated": 0.0}
feed_stop = threading.Event()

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


def update_alignment(message):
    """Record the latest alignment message from the camera feed."""
    now = time.time()

    with feed_lock:
        if message != ALIGNED_MESSAGE:
            feed_state["aligned_since"] = None
        elif feed_state["aligned_since"] is None:
            feed_state["aligned_since"] = now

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


def capture_clouds(count):
    """Take `count` 3D scans with the camera feed stopped."""
    stop_camera_feed()

    try:
        return [capture.capture_cloud() for _ in range(count)]
    finally:
        feed_stop.clear()

def generate_frames():
    """Capture, process, and stream webcam frames."""
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        camera.release()
        return

    with feed_lock:
        feed_state["active"] += 1

    try:
        face_cascade = alignment.create_face_detector()

        # A 3D scan sets feed_stop so the scanner gets the camera.
        while not feed_stop.is_set():
            success, frame = camera.read()
            if success:
                frame = cv2.flip(frame, 1)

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


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )

@app.route("/health")
def health():
    camera = None

    try:
        detector = alignment.create_face_detector()

        if detector.empty():
            raise RuntimeError("Face detector could not be loaded.")

        camera = cv2.VideoCapture(CAMERA_INDEX)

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
        "message": message if running else "",
        "aligned_for": (
            round(now - aligned_since, 2)
            if running and aligned_since
            else 0.0
        ),
    })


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
    """Which scanner runs; in placeholder mode, which synthetic person is in front of it."""
    if not capture.PLACEHOLDER:
        return jsonify({"ok": True, "placeholder": False, "mode": capture.MODE})

    try:
        if request.method == "POST":
            body = request.get_json(silent=True) or {}
            capture.set_subject(body.get("subject"))

        return jsonify({
            "ok": True,
            "placeholder": True,
            "mode": capture.MODE,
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
        "(default: 1, the ELP, for color_stripes; 0 otherwise)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()

    # One camera for alignment and scanning, so "aligned" means aligned for the scanner.
    if arguments.camera is None:
        arguments.camera = 1 if arguments.scanner == "color_stripes" else 0
    CAMERA_INDEX = arguments.camera
    capture.configure(arguments.scanner, arguments.camera)
    print(f"Scanner: {arguments.scanner}, camera {arguments.camera}")

    # Load the recognition model now, so setup problems show up here.
    try:
        recognition.load()
    except recognition.PipelineError as error:
        print(f"Recognition is not available yet: {error}")

    print(f"Dashboard: http://{HOST}:{PORT}")

    app.run(
        host=HOST,
        port=PORT,
        debug=False,
        threaded=True,
    )