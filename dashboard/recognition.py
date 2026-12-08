"""
The bridge between the dashboard and the recognition pipeline (generate_data/faceid).

    import recognition
    recognition.load()                            # model + gallery (slow the first time: torch)
    n = recognition.enroll(user_id, name, clouds) # template from 5 scans -> database
    result = recognition.identify(cloud)          # 1:N, a faceid.gallery.Result
    points = recognition.display_points(cloud)    # full scan for the 3D viewer

A cloud is what the scanner gives: an (N, 3) array in meters, camera frame
(x right, y down, z away from the camera). faceid preprocesses it the same way
as its training data. The decision order is faceid's: quality (else "rescan"),
liveness (else "reject_spoof"), best match >= threshold (else "reject_unknown"),
then "accept".

The enrolled people live in the database (users.template). FaceID's in-memory
gallery is rebuilt from it after every change, keyed by user id, so two people
with the same name never get mixed up. A template only means something to the
model that made it: when FACEID_RUN points at a new model, load() rebuilds every
template from the person's saved enrollment scans.

Settings (environment variables):
    FACEID_CODE  folder with the faceid and facesim packages (default: ../generate_data)
    FACEID_RUN   trained run with model.pt and thresholds.json (default: FACEID_CODE/runs/edgeconv)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np

import database

FACEID_CODE = Path(os.environ.get("FACEID_CODE", Path(__file__).resolve().parent.parent / "generate_data"))
FACEID_RUN = Path(os.environ.get("FACEID_RUN", FACEID_CODE / "runs" / "edgeconv"))

FACE_RADIUS = 0.095 # m, the crop preprocess_face uses; the viewer shows the same region
MAX_DISPLAY_POINTS = 20000 # keeps the JSON for the viewer small

_lock = threading.Lock() # one model, one gallery: inference and enrollment take turns
_fid = None # faceid.gallery.FaceID, made by load()
_model = None # model_id() of the loaded model

if str(FACEID_CODE) not in sys.path:
    sys.path.insert(0, str(FACEID_CODE)) # faceid and facesim aren't installed packages


class PipelineError(RuntimeError):
    """The recognition model can't be used (missing code, model, or packages)."""


class EnrollmentError(ValueError):
    """The scans can't become a template (bad captures, or the face is already enrolled)."""


# loading

def model_id():
    """Short id of the trained model: run name + hash of model.pt (None if it's missing)."""
    path = FACEID_RUN / "model.pt"
    if not path.exists():
        return None
    return f"{FACEID_RUN.name}:{hashlib.sha1(path.read_bytes()).hexdigest()[:12]}"


def enroll_scan_count():
    """How many scans enrollment takes: the number the thresholds were chosen for."""
    try:
        return int(json.loads((FACEID_RUN / "thresholds.json").read_text()).get("n_enroll", 5))
    except (OSError, ValueError):
        return 5


def load():
    """Load the model once and fill its gallery from the database. Returns the FaceID object."""
    global _fid, _model
    with _lock:
        if _fid is None:
            fid = _load_faceid()
            _model = model_id()
            _rebuild_stale_templates(fid)
            _sync(fid)
            _fid = fid
        return _fid


def _load_faceid():
    for path, what in [(FACEID_CODE / "faceid", "faceid code"), (FACEID_RUN / "model.pt", "trained model"),
                       (FACEID_RUN / "thresholds.json", "thresholds (run python -m faceid.evaluate)")]:
        if not path.exists():
            raise PipelineError(f"Recognition is not set up: no {what} at {path}. "
                                "Set FACEID_CODE / FACEID_RUN (see README).")
    try:
        from faceid.gallery import FaceID
    except ImportError as error:
        raise PipelineError(f"Could not import faceid ({error}). Install requirements.txt "
                            "in the environment running app.py.") from error
    try:
        fid = FaceID.load(FACEID_RUN)
    except Exception as error: # a broken checkpoint, a torch version mismatch, ...
        raise PipelineError(f"Could not load the model in {FACEID_RUN}: {error}") from error
    print(f"Recognition: {FACEID_RUN} on {fid.device}, match threshold {fid.match_threshold:.3f}, "
          f"liveness threshold {fid.live_threshold:.3f}")
    return fid


def thresholds():
    fid = load()
    return {"match": fid.match_threshold, "live": fid.live_threshold}


# gallery <-> database

def _sync(fid):
    """Copy the templates made by this model from the database into FaceID's gallery."""
    rows = database.templates(_model)
    fid.names = [str(user_id) for user_id, _, _ in rows]
    fid.counts = [n for _, _, n in rows]
    fid.templates = (np.stack([t for _, t, _ in rows]) if rows
                     else np.zeros((0, fid.model.config["emb_dim"]), np.float32))


def sync():
    """Call after the users table changes outside this module (e.g. a person was deleted)."""
    with _lock:
        if _fid is not None:
            _sync(_fid)


def _rebuild_stale_templates(fid):
    """Re-enroll people whose template came from another model, from their saved scans."""
    for user in database.stale_users(_model):
        clouds = database.enrollment_clouds(user["id"])
        try:
            template, n_used = _make_template(fid, user["name"], clouds)
        except EnrollmentError as error:
            print(f"Recognition: {user['name']} needs to be enrolled again ({error})")
            database.set_template(user["id"], None, None, 0)
            continue
        database.set_template(user["id"], template, _model, n_used)
        print(f"Recognition: rebuilt {user['name']}'s template for the new model from {n_used} scans")


# enrollment

def _make_template(fid, name, clouds):
    """(template, scans used) from a few scans of one person, without touching the gallery."""
    from faceid.gallery import FaceID
    if not clouds:
        raise EnrollmentError(f"no saved scans to enroll {name}")
    trial = FaceID(fid.model, fid.n_points, fid.match_threshold, fid.live_threshold, fid.views, fid.device)
    try:
        n_used = trial.enroll(name, clouds) # skips bad, spoofed, or inconsistent scans
    except ValueError as error:
        raise EnrollmentError(str(error)) from error
    return trial.templates[0], n_used


def enroll(user_id, name, clouds):
    """
    Make the person's template from `clouds` (several scans taken in one sitting),
    save it with the scans, and add it to the gallery. Returns how many scans were used.
    Raises EnrollmentError if the scans are unusable or the face is already enrolled
    as somebody else (they would match each other's scans).
    """
    fid = load()
    with _lock:
        template, n_used = _make_template(fid, name, clouds)
        others = [i for i, key in enumerate(fid.names) if key != str(user_id)]
        if others:
            scores = fid.templates[others] @ template
            best = int(scores.argmax())
            if scores[best] >= fid.match_threshold:
                other = database.get_user(int(fid.names[others[best]]))
                raise EnrollmentError(f"this face is already enrolled as {other['name'] if other else 'someone else'}")
        database.save_enrollment(user_id, template, _model, n_used, clouds)
        _sync(fid)
    return n_used


# decisions

def identify(cloud):
    """1:N: who is this, if anyone? faceid Result; .name / .closest are user ids as strings."""
    fid = load()
    with _lock:
        return fid.identify(cloud)


# display

def _format_display_points(cloud, limit, seed):
    pts = np.asarray(cloud, np.float64)
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) == 0:
        return []
    if len(pts) > limit:
        pts = pts[np.random.default_rng(seed).choice(len(pts), limit, replace=False)]
    view = np.stack([pts[:, 0], pts[:, 2], -pts[:, 1]], 1) * 1000
    return np.round(view, 1).tolist()


def display_points(cloud, limit=MAX_DISPLAY_POINTS, seed=0):
    """Full finite scan for the dashboard's viewer, capped to keep its JSON small."""
    return _format_display_points(cloud, limit, seed)


def face_found(cloud):
    """Could the preprocessing locate a face in this scan?

    The scanner test reports this so a scan that came back full of points but
    with no face in it reads as a failure rather than a success. It is the
    same step :func:`display_face_points` relies on to centre its crop, and
    the same one faceid runs before it will score anything.
    """
    from facesim.pointcloud import preprocess_face
    pts = np.asarray(cloud, np.float64)
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) == 0:
        return False
    try:
        preprocess_face(pts, 16, return_info=True)
    except ValueError:
        return False
    return True


def display_face_points(cloud, limit=MAX_DISPLAY_POINTS, seed=0):
    """
    Nose-centered face crop for focused viewing, in viewer-frame millimeters.
    """
    from facesim.pointcloud import preprocess_face
    pts = np.asarray(cloud, np.float64)
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) == 0:
        return []
    try:
        _, info = preprocess_face(pts, 16, return_info=True) # only the nose position is used here
        face = pts[np.linalg.norm(pts - info["nose"], axis=1) <= FACE_RADIUS]
        pts = face if len(face) else pts
    except ValueError:
        pass
    return _format_display_points(pts, limit, seed)
