"""
The scanner interface: everything that needs the structured-light rig goes through here.

    import capture
    cloud = capture.capture_cloud() # (N, 3) float32, meters, camera frame (x right, y down, z away)

PLACEHOLDER: the scanner code isn't in yet, so capture_cloud() returns synthetic
scans from facesim (generate_data/data/synth_v1, test-split people the model
never trained on). set_subject() picks who is "standing in front of the
scanner": a live person or a printed photo of them. The dashboard does this
through /api/scanner. Each capture returns that subject's next scan, so
enrollment and later access attempts use different scans, like a real rig.

When the scanner code lands, capture_cloud() should run the Gray-code capture
(scanning/src/3-capture_decode.py), triangulate it (4-triangulate.py), and
return pts_3d.T (that script saves (3, N)). The `scanner` package is installed
in the environment (requirements.txt), so it can be imported here. The camera
is free when capture_cloud() is called: app.py stops the alignment feed first.
Raise ScannerError when a capture fails. Then set PLACEHOLDER = False, and the
dashboard hides the subject picker.

Settings (environment variables):
    PLACEHOLDER_DATA  synthetic dataset with index.csv (default: ../generate_data/data/synth_v1)
"""
from __future__ import annotations

import csv
import os
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

PLACEHOLDER = True # False once capture_cloud() runs the real scanner
PLACEHOLDER_DATA = Path(os.environ.get(
    "PLACEHOLDER_DATA",
    Path(__file__).resolve().parent.parent / "generate_data" / "data" / "synth_v1",
))
MAX_SUBJECTS = 8 # people offered in the dashboard's subject picker

_lock = threading.Lock()
_subject = None # "live:<identity>" or "spoof:<identity>"; None = the first person
_used = {} # subject -> how many of its scans were handed out


class ScannerError(RuntimeError):
    """A capture failed (or, for now, the placeholder has no scans to hand out)."""


def capture_cloud():
    """One 3D scan of whoever is in front of the scanner. PLACEHOLDER: a synthetic scan."""
    with _lock:
        subject = _subject or subjects()[0]["id"]
        kind, identity = subject.split(":")
        paths = _people()[int(identity)][kind]
        n = _used.get(subject, 0)
        _used[subject] = n + 1
    with np.load(paths[n % len(paths)], allow_pickle=False) as scan:
        return scan["points"].astype(np.float32)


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


def subjects():
    """Choices for the dashboard: [{"id": "live:21", "label": "Person 1 (synthetic id 21)"}, ...]."""
    choices = []
    for n, (identity, kinds) in enumerate(_people().items(), 1):
        choices.append({"id": f"live:{identity}", "label": f"Person {n} (synthetic id {identity})"})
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
