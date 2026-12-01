# Structured Light 3D Biometric Security System

SMU CS Senior Design, sponsored by Texas Instruments. A USB camera and a DLP
projector scan a face into a 3D point cloud. A point cloud network decides
who it is (and whether it is a live face or a photo). A web dashboard shows
the scan and the decision and manages the verified users.

## Layout

| Folder | What it is |
|---|---|
| `dashboard/` | **The app.** Flask serves the web pages, the camera feed, and the API; SQLite keeps the users. See `dashboard/README.md`. |
| `scanning/` | Camera + projector calibration and structured-light scanning (the `scanner` package and the numbered scripts in `src/`). |
| `generate_data/` | Synthetic training scans (`facesim`) and the recognition model (`faceid`), with the trained run in `runs/edgeconv`. |
| `TracenInstruments-nayeli/` | An older copy of the dashboard (superseded by `dashboard/`). |

## Set up (once)

One Python environment runs everything: the dashboard, the scanner scripts,
and training. It needs Python 3.11+ (3.12 recommended).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the dashboard

```bash
source .venv/bin/activate
python dashboard/app.py
```

Then open http://127.0.0.1:3000. Until the scanner code is connected, 3D scans
come from a placeholder that hands out synthetic scans (see `dashboard/README.md`).

## Calibrate and scan

The scripts use paths relative to `scanning/`, so run them from there, in order:

```bash
cd scanning
python src/1-calibrate_camera.py # camera intrinsics from ChArUco photos (print charuco.pdf)
python src/2-calibrate_projcam.py # projector + camera-projector stereo calibration
python src/2b-recalibrate.py # optional: recompute part 2 from the saved photos
python src/3-capture_decode.py # project Gray codes, capture, decode -> data/recordings/
python src/4-triangulate.py # -> data/point_clouds/<recording>/
```

Calibration results are in `scanning/data/calib_results/`. The scanner code
is adapted from [3DScanner-GrayCode](https://github.com/guillaume-charron/3DScanner-GrayCode)
(MIT license, `scanning/LICENSE`).

## Train and evaluate the recognition model

From `generate_data/` (commands are also in `generate_data/command.txt`):

```bash
cd generate_data
python -m faceid.cache data/synth_v1 --workers 8 # once: preprocess every scan
python -m faceid.train data/synth_v1 --out runs/edgeconv
python -m faceid.evaluate runs/edgeconv # thresholds.json + report.txt
```

The dashboard uses `generate_data/runs/edgeconv` by default.

## Data

Biometric data never goes in git: the dashboard's database and saved scans
(`dashboard/data/`), the synthetic scans, and the scanner recordings are all
git-ignored.
