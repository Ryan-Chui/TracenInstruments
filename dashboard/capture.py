"""
The scanner interface: everything that needs the structured-light rig goes through here.

    import capture
    capture.configure("color_stripes", camera=1)
    cloud = capture.capture_cloud() # (N, 3) float32, meters, camera frame (x right, y down, z away)

Three modes (python dashboard/app.py --scanner ...):

    color_stripes  the real rig. Runs scanning/structured_light_harness.py
                   --hardware --algorithm color_stripes in its own process (macOS
                   needs the projector and camera windows on that process's main
                   thread, which a Flask request thread is not), with
                   --auto-capture so nobody has to press SPACE, then reads the
                   .ply it writes. The camera is free when this runs: app.py
                   stops the alignment feed first.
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

import csv
import os
import shlex
import subprocess
import sys
import threading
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
CAMERA = 1 # the ELP camera's index; the harness's default

SCANNING_DIR = Path(__file__).resolve().parent.parent / "scanning"
HARNESS = SCANNING_DIR / "structured_light_harness.py"
CAPTURE_DIR = DATA_DIR / "last_capture" # the harness's .ply and camera images, replaced every scan
SCAN_TIMEOUT = 120 # s; one scan takes ~5 s
MAX_POINTS = 150_000 # random subset of bigger clouds: plenty for the face crop, much faster

PLACEHOLDER_DATA = Path(os.environ.get("PLACEHOLDER_DATA", FACEID_CODE / "data" / "synth_v1"))
MAX_SUBJECTS = 8 # people offered in the dashboard's subject picker

_lock = threading.Lock()
_subject = None # "live:<identity>" or "spoof:<identity>"; None = the first person
_used = {} # subject -> how many of its scans were handed out
_rng = np.random.default_rng(0)


class ScannerError(RuntimeError):
    """A capture failed (no rig, no AprilTags found, nothing decoded, ...)."""


def configure(mode, camera=None):
    """Pick the scanner (one of MODES) and the camera index the harness opens."""
    global MODE, PLACEHOLDER, CAMERA
    if mode not in MODES:
        raise ValueError(f"scanner must be one of {', '.join(MODES)}, not {mode!r}")
    MODE, PLACEHOLDER = mode, mode == "placeholder"
    if camera is not None:
        CAMERA = camera


def capture_cloud():
    """One 3D scan of whoever is in front of the scanner."""
    cloud = _placeholder_cloud() if PLACEHOLDER else _harness_cloud()
    if len(cloud) > MAX_POINTS:
        cloud = cloud[_rng.choice(len(cloud), MAX_POINTS, replace=False)]
    return cloud


# the color-stripe scanner

def _harness_cloud():
    """Run one color-stripe scan in its own process and read the .ply it writes."""
    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    ply = CAPTURE_DIR / "color_stripes.ply"
    ply.unlink(missing_ok=True)
    command = [sys.executable, str(HARNESS), "--hardware", "--algorithm", "color_stripes",
               "--auto-capture", "--no-preview", "--camera", str(CAMERA), "--output", str(ply)]
    if MODE == "simulated":
        command.append("--simulate")
    command += shlex.split(os.environ.get("SCANNER_ARGS", ""))
    try:
        run = subprocess.run(command, cwd=SCANNING_DIR, capture_output=True, text=True, timeout=SCAN_TIMEOUT)
    except subprocess.TimeoutExpired as error:
        raise ScannerError(f"The scanner did not finish within {SCAN_TIMEOUT} s.") from error
    for line in (run.stdout + run.stderr).splitlines(): # the harness's report, for the terminal
        print(f"  scanner: {line}")
    if run.returncode != 0 or not ply.exists():
        message = f"Color-stripe scan failed: {_last_error(run)}"
        if MODE == "color_stripes" and _rig_missing(run):
            message += (" Is the rig connected (projector as an extended display, camera "
                        f"{CAMERA})? To run without it, start the dashboard with "
                        "--scanner simulated or --scanner placeholder.")
        raise ScannerError(message)
    try:
        return read_cloud(ply)
    except (OSError, ValueError) as error:
        raise ScannerError(f"Could not read the scan {ply}: {error}") from error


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
