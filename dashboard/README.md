# Dashboard

The Tracen Instruments web dashboard: face alignment, 3D scan, verification,
and verified-user management. One Python program serves all of it.

## Run

Set up the project environment once (see the README one folder up), then
from the project folder:

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python dashboard/app.py
```

Open http://127.0.0.1:3000. Flask serves the pages in `public/`, the camera
feed, and the API. There is no separate Node server anymore.

## Face alignment

`face_alignment.py` guides a person's face into a centered target box. The
dashboard's camera feed uses it, and it also runs on its own:

```bash
python dashboard/face_alignment.py --camera 1
```

Press `Q` while the camera window is focused to quit.

The camera window displays:

- A blue target box in the center of the frame
- A rectangle around the detected face
- A message to move closer or farther away when the face size is incorrect
- A message to move left, right, up, or down when the face is off-center
- `aligned` when the face is within the target size and position tolerances

On first run, the script downloads the official OpenCV Haar cascade model into
the ignored `models` folder. It uses `cv2.xobjdetect.CascadeClassifier` when
that module is available (OpenCV 5) and `cv2.CascadeClassifier` otherwise
(OpenCV 4, which the project environment installs for the scanner's
calibration code).

## Recognition backend

`app.py` also connects the dashboard to the face recognition pipeline
(`faceid` in `generate_data`) and keeps users in SQLite.

- **Start Scan** shows the alignment feed. Once the face has stayed aligned
  for 1 second, the page takes a 3D scan, draws it in the 3D Point Cloud
  viewer, and shows "Access granted" or "Access denied" under
  Verification Status.
- **Adjust Verified Users** adds a person and enrolls their face from 5 scans
  taken in one sitting (Add and scan face), re-scans a face, or removes a
  person together with their template and saved scans.

### Paths

By default `app.py` looks for `../generate_data`, with the `faceid` and
`facesim` code, a trained run in `runs/edgeconv`, and synthetic scans in
`data/synth_v1`. For another layout, set these environment variables:

| Variable | Default | What it is |
|---|---|---|
| `FACEID_CODE` | `../generate_data` | folder with the `faceid` and `facesim` packages |
| `FACEID_RUN` | `FACEID_CODE/runs/edgeconv` | trained run: `model.pt` and `thresholds.json` |
| `PLACEHOLDER_DATA` | `FACEID_CODE/data/synth_v1` | synthetic scans for the placeholder scanner |
| `TRACEN_DATA` | `dashboard/data` | SQLite database and saved scans |

### Placeholder scanner

The structured-light scanner isn't connected yet. Until it is,
`capture.capture_cloud()` returns synthetic scans of test-split people that
the model never trained on. The "Placeholder scanner sees" menu (next to
Stop Scan, and on the users page) picks who is in front of the scanner: a
person, or a printed photo of them. To try it:

1. On Adjust Verified Users, pick Person 1, type a name, and click Add and scan face.
2. On the main page, keep Person 1 and click Start Scan: access granted.
3. Pick Person 2 (not enrolled) and scan again: access denied, face not recognized.
4. Pick Printed photo of person 1: access denied, not a live face.

To connect the real scanner, replace `capture_cloud()` in `capture.py` (its
docstring says what it must return) and set `PLACEHOLDER = False`; the
menu then disappears.

### Data

`dashboard/data/tracen.db` holds the users (name, role, face template) and a log of
every scan; the point clouds are saved in `dashboard/data/scans/`. This is biometric
data, so `data/` is in `.gitignore`. A face template only works with the
model that made it: after switching `FACEID_RUN` to a new model, `app.py`
rebuilds the templates from the saved enrollment scans at startup.

### API

Flask serves these next to the pages.

| Method | Path | What it does |
|---|---|---|
| GET | `/api/alignment` | how long the face in the camera feed has been aligned |
| POST | `/api/scan` | take a 3D scan and identify it: decision, scores, points for the viewer |
| GET | `/api/users` | users and whether their face is enrolled |
| POST | `/api/users` | `{name, role}`: add a user and enroll their face |
| POST | `/api/users/<id>/enroll` | re-scan a user's face |
| DELETE | `/api/users/<id>` | remove a user, their template, and their scans |
| GET | `/api/scans` | recent scans and access attempts (no points) |
| GET | `/api/scans/<id>` | one saved scan with points for the viewer |
| GET, POST | `/api/scanner` | placeholder scanner: who is in front of it (`{subject}`) |
