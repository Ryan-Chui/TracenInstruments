# Dashboard

The Tracen Instruments web dashboard: face alignment, 3D scan, verification,
and verified-user management. One Python program serves all of it.

## Run

Set up the project environment once (see the README one folder up), then
from the project folder:

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python dashboard/app.py          # add --scanner simulated or --scanner placeholder to run without the rig
```

Open http://127.0.0.1:3000. Flask serves the pages in `public/`, the camera
feed, and the API. There is no separate Node server anymore.
During a hardware scan, the dashboard switches to frames published by the
scanner's camera process and clears the preview when capture finishes.

## Face alignment

`face_alignment.py` guides a person's face into a centered target box. The
dashboard's camera feed uses it, and it also runs on its own:

```bash
python dashboard/face_alignment.py --camera 0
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

- **Start Scan** first projects a tag-only target and detects the scan ROI.
  The detector's live camera preview appears in the dashboard, and **Stop Scan**
  cancels detection. The projector stays fullscreen and black while the dashboard
  is idle and during face alignment; it shows ROI tags or scan stripes only while
  those patterns are being used. Once the face has stayed aligned for 1 second,
  the scanner captures the color-stripe patterns inside that ROI, draws the point
  cloud, and shows the verification result.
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
| `PLACEHOLDER_DATA` | `FACEID_CODE/data/synth_v1` | scans for the placeholder scanner; real `.ply` captures imported with `faceid.import_scans --everyone test` work too |
| `TRACEN_DATA` | `dashboard/data` | SQLite database, saved scans, and the last capture |
| `TRACEN_SCANNER` | `color_stripes` | default for `--scanner` |
| `SCANNER_ARGS` | (none) | extra options for the color-stripe harness |

### Scanner

`capture.py` takes the 3D scans, in one of three modes:

| `--scanner` | What a scan is |
|---|---|
| `color_stripes` (default) | The rig. Before alignment, the dashboard runs the harness in `--roi-only` mode, which projects AprilTags on a solid background. After alignment, it passes the detected `--camera-roi` to the color-stripe capture subprocess, then reads the `.ply` it writes. Enrollment also detects the ROI before its 5 scans. |
| `simulated` | The same ROI-then-capture flow with `--simulate`: a simulated projector and camera looking at a flat wall through the saved calibration. Everything runs without the rig. A wall is not a face, so it only checks the wiring. |
| `placeholder` | Synthetic face scans of test-split people the model never trained on. A "Placeholder scanner sees" menu (next to Stop Scan, and on the users page) picks a person or a printed photo of them. |

With the rig:

- Connect the projector as an extended display (not mirrored).
- The alignment feed and the scanner use the same camera, index 0 by default (`--camera N` to change it), so "aligned" means aligned for the scanner. The feed is stopped during each scan to free the camera.
- Clicking **Start Scan** runs ROI detection first; the live camera preview appears in the dashboard while the detector retries. **Stop Scan** cancels it. Only after ROI detection succeeds does the web alignment feed start.
- Extra harness options go in `SCANNER_ARGS`, for example `SCANNER_ARGS="--foreground-only --background-depth-tolerance 0.05"`.
- The last scan's `.ply` and camera images are kept in `dashboard/data/last_capture/` for checking.
- If a scan fails, the error appears in the dashboard status line, and the harness's full output is printed in the terminal running `app.py`.

The app loads the PyTorch FaceID model and synchronizes enrolled templates during
startup; rebuilding templates for users enrolled with a different model can add
startup time. The app logs how long model and gallery initialization takes.
The OpenCV face-alignment detector is also loaded at startup, moving its
initialization delay out of the scan workflow. During **Start Scan**, ROI
detection opens the camera once; the extra camera open from the old preflight
health check has been removed, and the face detector is cached for the alignment
feed. The alignment feed uses the same platform-specific camera backend as the
scanner (DirectShow on Windows).

To try the placeholder:

1. Start with `--scanner placeholder`.
2. On Adjust Verified Users, pick Person 1, type a name, and click Add and scan face.
3. On the main page, keep Person 1 and click Start Scan: access granted.
4. Pick Person 2 (not enrolled) and scan again: access denied, face not recognized.
5. Pick Printed photo of person 1: access denied, not a live face.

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
| POST | `/api/roi` | detect the scan area before starting face alignment |
| GET | `/api/roi_feed` | live camera preview while scan-area detection is running |
| GET | `/api/scan_feed` | live camera preview while a 3D scan is running |
| POST | `/api/roi/cancel` | cancel current scan-area detection |
| POST | `/api/roi/release` | keep the idle black projector window active (legacy client compatibility) |
| POST | `/api/scan` | take a 3D scan and identify it: decision, scores, points for the viewer |
| GET | `/api/users` | users and whether their face is enrolled |
| POST | `/api/users` | `{name, role}`: add a user and enroll their face |
| POST | `/api/users/<id>/enroll` | re-scan a user's face |
| DELETE | `/api/users/<id>` | remove a user, their template, and their scans |
| GET | `/api/scans` | recent scans and access attempts (no points) |
| GET | `/api/scans/<id>` | one saved scan with points for the viewer |
| GET, POST | `/api/scanner` | which scanner runs (`mode`); in placeholder mode, who is in front of it (`{subject}`) |
