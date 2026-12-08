"""
The scanner interface: everything that needs the structured-light rig goes through here.

    import capture
    capture.configure("color_stripes", camera=0)
    cloud = capture.capture_cloud() # (N, 3) float32, meters, camera frame (x right, y down, z away)

Three modes (python dashboard/app.py --scanner ...):

    color_stripes  the real rig. Before alignment, the dashboard runs the
                   harness's --roi-only mode to project AprilTags on a solid
                   background. After alignment, it runs the color-stripe
                   capture in its own process with that ROI and --auto-capture.
                   It reads the .ply the harness writes. app.py stops the
                   alignment feed to free the camera for both steps.
    simulated      the same, with --simulate: the harness's projector and camera
                   are replaced by a flat wall seen through the saved calibration
                   (scanning/simulated_rig.py). Checks that everything runs
                   without the rig; a wall is never a face, so expect "rescan"
                   or "denied".
    placeholder    synthetic face scans from facesim (generate_data/data/synth_v1,
                   test-split people the model never trained on). set_subject()
                   picks who is "in front of the scanner": a live person or a
                   printed photo of them (the dashboard's picker). Each capture
                   returns that subject's next scan.

Scans are read with read_cloud() = facesim.pointcloud.load_cloud, the same
loader faceid.import_scans uses for training data, so live and training scans
are read identically.

Settings (environment variables):
    SCANNER_ARGS      extra harness options, e.g. "--foreground-only --background-depth-tolerance 0.05"
    FACEID_CODE       folder with facesim (default: ../generate_data)
    PLACEHOLDER_DATA  dataset with index.csv (default: FACEID_CODE/data/synth_v1); a
                      folder of real .ply captures made with faceid.import_scans works too
"""
from __future__ import annotations

import atexit
import csv
import json
import os
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from database import DATA_DIR

FACEID_CODE = Path(os.environ.get("FACEID_CODE", Path(__file__).resolve().parent.parent / "generate_data"))
if str(FACEID_CODE) not in sys.path:
    sys.path.insert(0, str(FACEID_CODE)) # facesim isn't an installed package

from facesim.pointcloud import load_cloud as read_cloud # noqa: E402

MODES = ("color_stripes", "simulated", "placeholder")
MODE = "color_stripes" # set by configure()
PLACEHOLDER = False # True in placeholder mode: the dashboard shows the subject picker
CAMERA = 0 # the scanner camera's index

SCANNING_DIR = Path(__file__).resolve().parent.parent / "scanning"
HARNESS = SCANNING_DIR / "structured_light_harness.py"
CAPTURE_DIR = DATA_DIR / "last_capture" # the harness's .ply and camera images, replaced every scan
SCAN_TIMEOUT = 120 # s; one scan takes ~14 s: seven projected frames, each held
                   # --projector-settle seconds (the finest stripe pattern is
                   # projected twice, half a period apart)
MAX_POINTS = 150_000 # random subset of bigger clouds: plenty for the face crop, much faster

PLACEHOLDER_DATA = Path(os.environ.get("PLACEHOLDER_DATA", FACEID_CODE / "data" / "synth_v1"))
MAX_SUBJECTS = 8 # people offered in the dashboard's subject picker

_lock = threading.Lock()
_roi_lock = threading.Lock()
_camera_roi = None
_roi_preview_path = None
_scan_preview_lock = threading.Lock()
_scan_preview_path = None
_roi_cancel_path = None
_roi_detection_active = False
_roi_cancel_requested = False
_projector_lock = threading.Lock()
_projector_process = None
_projector_directory = None
_projector_release_path = None
_subject = None # "live:<identity>" or "spoof:<identity>"; None = the first person
_used = {} # subject -> how many of its scans were handed out
_rng = np.random.default_rng(0)


class ScannerError(RuntimeError):
    """A capture failed (no rig, no AprilTags found, nothing decoded, ...)."""


def release_projector_blank():
    global _projector_process, _projector_directory, _projector_release_path
    with _projector_lock:
        process = _projector_process
        directory = _projector_directory
        release_path = _projector_release_path
        if process is None:
            if directory is not None:
                directory.cleanup()
                _projector_directory = None
            return

        try:
            if process.poll() is None:
                if release_path is None:
                    raise ScannerError("The blank projector release signal is unavailable.")
                Path(release_path).touch(exist_ok=True)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired as error:
                        raise ScannerError(
                            "The blank projector window did not close."
                        ) from error
        except OSError as error:
            raise ScannerError(
                f"Could not release the blank projector window: {error}"
            ) from error

        if process.poll() is None:
            raise ScannerError("The blank projector window did not close.")
        if process.stdout is not None and not process.stdout.closed:
            process.stdout.close()
        if directory is not None:
            directory.cleanup()
        _projector_process = None
        _projector_directory = None
        _projector_release_path = None


def start_projector_blank():
    global _projector_process, _projector_directory, _projector_release_path
    if PLACEHOLDER or MODE != "color_stripes":
        return

    with _projector_lock:
        if _projector_process is not None:
            if _projector_process.poll() is None:
                return
            if _projector_process.stdout is not None:
                _projector_process.communicate()
            if _projector_directory is not None:
                _projector_directory.cleanup()
            _projector_process = None
            _projector_directory = None
            _projector_release_path = None

        directory = tempfile.TemporaryDirectory(prefix="tracen-projector-")
        ready_path = Path(directory.name) / "ready"
        release_path = Path(directory.name) / "release"
        command = [sys.executable, str(HARNESS)]
        command += shlex.split(os.environ.get("SCANNER_ARGS", ""))
        command += [
            "--blank-projector",
            "--projector-ready-file",
            str(ready_path),
            "--projector-release-file",
            str(release_path),
        ]
        try:
            process = subprocess.Popen(
                command,
                cwd=SCANNING_DIR,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except OSError as error:
            directory.cleanup()
            raise ScannerError(
                f"Could not start the persistent projector blank: {error}"
            ) from error

        deadline = time.monotonic() + 15
        while (
            not ready_path.exists()
            and process.poll() is None
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)

        if not ready_path.exists() or process.poll() is not None:
            timed_out = process.poll() is None
            if timed_out:
                try:
                    release_path.touch(exist_ok=True)
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired as error:
                        raise ScannerError(
                            "The projector blank failed to start and would not stop."
                        ) from error
                except OSError as error:
                    process.terminate()
                    raise ScannerError(
                        f"Could not stop the failed projector blank: {error}"
                    ) from error
            output = process.stdout.read() if process.stdout is not None else ""
            if process.stdout is not None and not process.stdout.closed:
                process.stdout.close()
            directory.cleanup()
            detail = output.strip().splitlines()
            reason = (
                detail[-1]
                if detail
                else "timed out while opening the projector"
                if timed_out
                else "the projector process exited before becoming ready"
            )
            raise ScannerError(f"Could not start the persistent projector blank: {reason}")

        _projector_process = process
        _projector_directory = directory
        _projector_release_path = release_path


def _release_projector_at_exit():
    try:
        release_projector_blank()
    except ScannerError as error:
        print(f"Scanner cleanup failed: {error}", file=sys.stderr)


atexit.register(_release_projector_at_exit)


def configure(mode, camera=None):
    """Pick the scanner (one of MODES) and the camera index the harness opens."""
    global MODE, PLACEHOLDER, CAMERA, _camera_roi
    if mode not in MODES:
        raise ValueError(f"scanner must be one of {', '.join(MODES)}, not {mode!r}")
    MODE, PLACEHOLDER = mode, mode == "placeholder"
    if camera is not None:
        CAMERA = camera
    with _roi_lock:
        _camera_roi = None


def begin_roi_detection():
    global _roi_detection_active, _roi_cancel_requested
    with _roi_lock:
        _roi_detection_active = True
        _roi_cancel_requested = False


def end_roi_detection():
    global _roi_detection_active, _roi_cancel_requested
    global _roi_preview_path, _roi_cancel_path
    with _roi_lock:
        _roi_detection_active = False
        _roi_cancel_requested = False
        _roi_preview_path = None
        _roi_cancel_path = None


def set_camera_roi(roi):
    global _camera_roi
    with _roi_lock:
        _camera_roi = tuple(int(value) for value in roi) if roi is not None else None


def get_camera_roi():
    with _roi_lock:
        return _camera_roi


def get_roi_preview_path():
    with _roi_lock:
        return _roi_preview_path


def get_scan_preview_path():
    with _scan_preview_lock:
        return _scan_preview_path


# One enrollment is several scans in a row, each its own scanner process with
# its own preview file. Both the live feed and the page need to know that a
# run of scans is still going when one of them ends, rather than treating the
# gap as the end of the capture.
_batch_lock = threading.Lock()
_batch = {"active": False, "done": 0, "total": 0}


def begin_capture_batch(total):
    with _batch_lock:
        _batch.update(active=True, done=0, total=int(total))


def record_capture_done():
    with _batch_lock:
        _batch["done"] += 1


def end_capture_batch():
    with _batch_lock:
        _batch["active"] = False


def capture_batch():
    """How far along a run of scans is: {active, done, total}."""
    with _batch_lock:
        return dict(_batch)


def cancel_roi_detection():
    global _roi_cancel_requested
    with _roi_lock:
        if not _roi_detection_active:
            return False
        _roi_cancel_requested = True
        cancel_path = _roi_cancel_path
    if cancel_path is None:
        return True
    try:
        Path(cancel_path).touch(exist_ok=True)
    except FileNotFoundError:
        return False
    except OSError as error:
        raise ScannerError(f"Could not cancel ROI detection: {error}") from error
    return True


def _roi_from_output(output):
    for line in output.splitlines():
        if not line.startswith("ROI_RESULT="):
            continue
        try:
            result = json.loads(line.partition("=")[2])
            roi = tuple(int(result[key]) for key in ("x", "y", "width", "height"))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ScannerError("ROI detection returned an invalid result.") from error
        if roi[2] <= 0 or roi[3] <= 0:
            raise ScannerError("ROI detection returned an empty camera rectangle.")
        return roi
    return None


def _stop_roi_process(process, cancel_path, release_path, directory):
    if process is not None and process.poll() is None:
        try:
            for path in (cancel_path, release_path):
                Path(path).touch(exist_ok=True)
        except OSError as error:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired as stop_error:
                raise ScannerError("The ROI detector did not stop.") from stop_error
            raise ScannerError(f"Could not signal the ROI detector to stop: {error}") from error
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired as error:
                raise ScannerError("The ROI detector did not stop.") from error
    if process is not None and process.stdout is not None and not process.stdout.closed:
        process.stdout.close()
    directory.cleanup()


def detect_roi(preview_to_dashboard=False):
    """Run the tag-only ROI preflight and return (x, y, width, height)."""
    global _roi_detection_active, _roi_cancel_requested
    global _roi_preview_path, _roi_cancel_path
    global _projector_process, _projector_directory, _projector_release_path
    if PLACEHOLDER:
        return None

    owns_detection = False
    if preview_to_dashboard:
        with _roi_lock:
            owns_detection = not _roi_detection_active
            if owns_detection:
                _roi_detection_active = True
                _roi_cancel_requested = False

    command = [
        sys.executable,
        str(HARNESS),
        "--hardware",
        "--algorithm",
        "color_stripes",
        "--roi-only",
        "--camera",
        str(CAMERA),
    ]
    if MODE == "simulated":
        command.append("--simulate")
    command += shlex.split(os.environ.get("SCANNER_ARGS", ""))

    if preview_to_dashboard:
        command.append("--no-preview")
        directory = tempfile.TemporaryDirectory(prefix="tracen-roi-")
        preview_path = Path(directory.name) / "preview.jpg"
        cancel_path = Path(directory.name) / "cancel"
        release_path = Path(directory.name) / "projector-release"
        ready_path = Path(directory.name) / "projector-ready"
        command += [
            "--roi-preview-file",
            str(preview_path),
            "--roi-cancel-file",
            str(cancel_path),
            "--projector-ready-file",
            str(ready_path),
            "--hold-projector",
            "--projector-release-file",
            str(release_path),
        ]
        process = None
        retained = False
        try:
            with _roi_lock:
                cancelled_before_start = _roi_cancel_requested
                if not cancelled_before_start:
                    _roi_preview_path = preview_path
                    _roi_cancel_path = cancel_path
            if cancelled_before_start:
                raise ScannerError("ROI detection was cancelled.")

            try:
                process = subprocess.Popen(
                    command,
                    cwd=SCANNING_DIR,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
            except OSError as error:
                raise ScannerError(f"Could not start ROI detection: {error}") from error

            output = []
            projector_handoff = False
            while True:
                line = process.stdout.readline()
                if not line:
                    break
                if line.strip() == "PROJECTOR_READY":
                    if not projector_handoff:
                        release_projector_blank()
                        projector_handoff = True
                    continue
                output.append(line)
                print(f"  scanner: {line.rstrip()}")
                roi = _roi_from_output(line)
                if roi is None:
                    continue
                if process.poll() is not None:
                    raise ScannerError(
                        "ROI detection exited before the blank projector was held."
                    )
                with _projector_lock:
                    if _projector_process is not None:
                        raise ScannerError("A blank projector window is already active.")
                    _projector_process = process
                    _projector_directory = directory
                    _projector_release_path = release_path
                retained = True
                return roi

            return_code = process.wait(
                timeout=max(0.0, deadline - time.monotonic())
            )
            completed = subprocess.CompletedProcess(command, return_code, "".join(output), "")
            if return_code == 130:
                raise ScannerError("ROI detection was cancelled.")
            if return_code != 0:
                raise ScannerError(f"ROI detection failed: {_last_error(completed)}")
            raise ScannerError("ROI detection completed without returning a camera rectangle.")
        finally:
            with _roi_lock:
                _roi_preview_path = None
                _roi_cancel_path = None
                if owns_detection:
                    _roi_detection_active = False
                    _roi_cancel_requested = False
            if not retained:
                try:
                    _stop_roi_process(process, cancel_path, release_path, directory)
                finally:
                    start_projector_blank()

    try:
        run = subprocess.run(
            command,
            cwd=SCANNING_DIR,
            capture_output=True,
            text=True,
        )
    except OSError as error:
        raise ScannerError(f"Could not start ROI detection: {error}") from error

    for line in (run.stdout + run.stderr).splitlines():
        print(f"  scanner: {line}")
    if run.returncode == 130:
        raise ScannerError("ROI detection was cancelled.")
    if run.returncode != 0:
        raise ScannerError(f"ROI detection failed: {_last_error(run)}")
    roi = _roi_from_output(run.stdout)
    if roi is None:
        raise ScannerError("ROI detection completed without returning a camera rectangle.")
    return roi


def capture_cloud():
    """One 3D scan of whoever is in front of the scanner."""
    cloud = _placeholder_cloud() if PLACEHOLDER else _harness_cloud()
    if len(cloud) > MAX_POINTS:
        cloud = cloud[_rng.choice(len(cloud), MAX_POINTS, replace=False)]
    return cloud


# the color-stripe scanner

def _harness_cloud():
    """Run one color-stripe scan in its own process and read the .ply it writes."""
    try:
        return _capture_harness_cloud()
    finally:
        start_projector_blank()


def _stop_capture_process(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired as error:
            raise ScannerError("The scanner process did not stop.") from error


def _run_capture_process(
    command,
    ready_path=None,
    finished_path=None,
    finish_release_path=None,
):
    deadline = time.monotonic() + SCAN_TIMEOUT
    with tempfile.TemporaryFile() as output_file:
        try:
            process = subprocess.Popen(
                command,
                cwd=SCANNING_DIR,
                stdout=output_file,
                stderr=subprocess.STDOUT,
            )
        except OSError as error:
            raise ScannerError(f"Could not start the scanner: {error}") from error

        while (
            ready_path is not None
            and not ready_path.exists()
            and process.poll() is None
            and time.monotonic() < deadline
        ):
            time.sleep(0.02)

        if ready_path is not None and ready_path.exists():
            try:
                release_projector_blank()
            except ScannerError:
                _stop_capture_process(process)
                raise
        elif ready_path is not None and process.poll() is None:
            _stop_capture_process(process)
            output_file.flush()
            output_file.seek(0)
            output = output_file.read().decode("utf-8", errors="replace").strip()
            detail = output.splitlines()[-1] if output else "no projector window became ready"
            raise ScannerError(f"Could not hand off to the scanner projector: {detail}")

        if finished_path is None:
            try:
                return_code = process.wait(
                    timeout=max(0.0, deadline - time.monotonic())
                )
            except subprocess.TimeoutExpired as error:
                _stop_capture_process(process)
                raise ScannerError(
                    f"The scanner did not finish within {SCAN_TIMEOUT} s."
                ) from error
        else:
            projector_handoff = False
            while process.poll() is None:
                if time.monotonic() >= deadline:
                    _stop_capture_process(process)
                    raise ScannerError(
                        f"The scanner did not finish within {SCAN_TIMEOUT} s."
                    )
                if (
                    finish_release_path is not None
                    and finished_path.exists()
                    and not projector_handoff
                ):
                    try:
                        start_projector_blank()
                        Path(finish_release_path).touch(exist_ok=True)
                    except ScannerError:
                        _stop_capture_process(process)
                        raise
                    except OSError as error:
                        _stop_capture_process(process)
                        raise ScannerError(
                            f"Could not release the completed scan projector: {error}"
                        ) from error
                    projector_handoff = True
                time.sleep(0.02)
            return_code = process.wait(
                timeout=max(0.0, deadline - time.monotonic())
            )

        output_file.flush()
        output_file.seek(0)
        output = output_file.read().decode("utf-8", errors="replace")
    return subprocess.CompletedProcess(command, return_code, output, "")


def _capture_harness_cloud():
    global _scan_preview_path
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    ply = CAPTURE_DIR / "color_stripes.ply"
    ply.unlink(missing_ok=True)
    command = [sys.executable, str(HARNESS), "--hardware", "--algorithm", "color_stripes",
               "--auto-capture", "--no-preview", "--camera", str(CAMERA), "--output", str(ply)]
    roi = get_camera_roi()
    if roi is not None:
        command += ["--camera-roi", *(str(value) for value in roi)]
    if MODE == "simulated":
        command.append("--simulate")
    command += shlex.split(os.environ.get("SCANNER_ARGS", ""))
    directory = None
    try:
        if MODE == "color_stripes":
            directory = tempfile.TemporaryDirectory(prefix="tracen-scan-")
            ready_path = Path(directory.name) / "projector-ready"
            preview_path = Path(directory.name) / "camera-preview.jpg"
            finished_path = Path(directory.name) / "projector-finished"
            finish_release_path = Path(directory.name) / "projector-finish-release"
            command += [
                "--projector-ready-file",
                str(ready_path),
                "--camera-preview-file",
                str(preview_path),
                "--projector-finished-file",
                str(finished_path),
                "--projector-finish-release-file",
                str(finish_release_path),
            ]
            with _scan_preview_lock:
                _scan_preview_path = str(preview_path)
            run = _run_capture_process(
                command,
                ready_path,
                finished_path,
                finish_release_path,
            )
        else:
            directory = None
            run = _run_capture_process(command)

        for line in (run.stdout + run.stderr).splitlines(): # the harness's report, for the terminal
            print(f"  scanner: {line}")
        if run.returncode != 0 or not ply.exists():
            message = f"Color-stripe scan failed: {_last_error(run)}"
            if MODE == "color_stripes" and _rig_missing(run):
                message += (" Is the rig connected (projector as an extended display, camera "
                            f"{CAMERA})? To run without it, start the dashboard with "
                            "--scanner simulated or --scanner placeholder.")
            raise ScannerError(message)
        return read_cloud(ply)
    except (OSError, ValueError) as error:
        raise ScannerError(f"Could not read the scan {ply}: {error}") from error
    finally:
        if MODE == "color_stripes":
            with _scan_preview_lock:
                _scan_preview_path = None
            if directory is not None:
                directory.cleanup()


def _last_error(run):
    """The harness's own error message (last line of its traceback), else its last output."""
    lines = [line.strip() for line in (run.stderr or run.stdout).splitlines() if line.strip()]
    if not lines:
        return f"the scanner exited with code {run.returncode}"
    errors = [line for line in lines if line.split(":")[0].endswith(("Error", "Exception"))]
    if errors:
        return errors[-1].split(": ", 1)[-1]
    if run.returncode < 0 or run.returncode > 128:
        return f"the scanner crashed (exit code {run.returncode}): {lines[-1]}"
    return lines[-1]


def _rig_missing(run):
    """Did the harness fail before scanning: no projector display, no camera, or a crash?"""
    text = (run.stdout + run.stderr).lower()
    return (run.returncode < 0 or run.returncode > 128
            or any(clue in text for clue in ("only one display", "could not open camera",
                                             "produced no frames", "could not connect to display")))


def _placeholder_cloud():
    """A synthetic scan of the chosen subject (placeholder mode)."""
    with _lock:
        subject = _subject or subjects()[0]["id"]
        kind, identity = subject.split(":")
        paths = _people()[int(identity)][kind]
        n = _used.get(subject, 0)
        _used[subject] = n + 1
    try:
        return read_cloud(paths[n % len(paths)])
    except (OSError, ValueError) as error:
        raise ScannerError(f"Placeholder scanner: could not read {paths[n % len(paths)]}: {error}") from error


# placeholder subjects

@lru_cache(maxsize=1)
def _people():
    """{identity: {"live": [scan paths], "spoof": [printed-photo paths]}} for test people on disk."""
    index = PLACEHOLDER_DATA / "index.csv"
    if not index.exists():
        raise ScannerError(f"Placeholder scanner: no synthetic dataset at {PLACEHOLDER_DATA}. "
                           "Set PLACEHOLDER_DATA to a facesim dataset (see README).")
    people = {}
    with open(index) as f:
        for row in csv.DictReader(f):
            path = PLACEHOLDER_DATA / row["path"]
            if row["split"] != "test" or not path.exists():
                continue
            kinds = people.setdefault(int(row["identity"]), {"live": [], "spoof": []})
            kinds["live" if row["kind"] == "live" else "spoof"].append(path)
    people = {i: k for i, k in sorted(people.items()) if k["live"]}
    if not people:
        raise ScannerError(f"Placeholder scanner: no test-split scans found in {PLACEHOLDER_DATA}.")
    return dict(list(people.items())[:MAX_SUBJECTS])


@lru_cache(maxsize=1)
def _names():
    """{identity: person} from people.csv (datasets made by faceid.import_scans), else {}."""
    path = PLACEHOLDER_DATA / "people.csv"
    if not path.exists():
        return {}
    with open(path) as f:
        return {int(row["identity"]): row["person"] for row in csv.DictReader(f)}


def subjects():
    """Choices for the dashboard: [{"id": "live:21", "label": "Person 1 (synthetic id 21)"}, ...]."""
    choices = []
    for n, (identity, kinds) in enumerate(_people().items(), 1):
        who = _names().get(identity, f"synthetic id {identity}")
        choices.append({"id": f"live:{identity}", "label": f"Person {n} ({who})"})
        if kinds["spoof"]:
            choices.append({"id": f"spoof:{identity}", "label": f"Printed photo of person {n}"})
    return choices


def get_subject():
    return _subject or subjects()[0]["id"]


def set_subject(subject):
    global _subject
    if subject not in {s["id"] for s in subjects()}:
        raise ValueError(f"unknown placeholder subject {subject!r}")
    with _lock:
        _subject = subject
