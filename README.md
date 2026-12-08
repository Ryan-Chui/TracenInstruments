# Structured Light 3D Biometric Security System

SMU CS Senior Design, sponsored by Texas Instruments. A USB camera and a DLP
projector scan a face into a 3D point cloud; a point-cloud network decides
who it is (and whether it is a live face or a photo); a web dashboard shows
the scan and the decision and manages the verified users.

## Layout

| Folder | What it is |
|---|---|
| `dashboard/` | **The app.** Flask serves the web pages, the camera feed, and the API; SQLite keeps the users. See `dashboard/README.md`. |
| `scanning/` | Camera + projector calibration (`calibration/`) and structured-light scanning: `structured_light_harness.py` with the color-stripe, phase-shift, and coded-dot algorithms, the `scanner` package, and the Gray-code scripts in `src/`. See `scanning/README.md`. |
| `generate_data/` | Synthetic training scans (`facesim`) and the recognition model (`faceid`), with the trained run in `runs/edgeconv`. See `generate_data/README.md`. |
| `TracenInstruments-nayeli/` | An older copy of the dashboard (superseded by `dashboard/`). |

## Set up (once)

One Python environment runs everything: the dashboard, the scanner scripts,
and training. It needs Python 3.11+ (3.12 recommended).

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the dashboard

```bash
source .venv/bin/activate
python dashboard/app.py                          # the rig: color-stripe scans, ELP camera 1
python dashboard/app.py --scanner simulated      # no rig: the same scan code, simulated projector + camera
python dashboard/app.py --scanner placeholder    # no rig: synthetic face scans (enroll / accept / deny demo)
```

Then open http://127.0.0.1:3000. With the rig, the projector must be connected
as an extended display; `--camera N` picks another camera index for the
alignment feed and the scanner. `dashboard/README.md` has the details.

## Calibrate and scan

The scripts use paths relative to `scanning/`, so run them from there:

```bash
cd scanning
python calibration/1-calibrate_camera.py --camera 0 --width 1280 --height 720 --fps 30 --exposure -7
python calibration/2-calibrate_projcam.py --camera 0 --fps 30 --exposure -7 --projector-width 1280 --projector-height 720 --projector-x 1920
python structured_light_harness.py --hardware --algorithm color_stripes \
    --output ./data/point_clouds/color_stripes.ply    # one color-stripe scan (SPACE captures each pattern)
```

`calibration/README.md` covers calibration and `scanning/README.md` the scan
options (other algorithms, ROI, background removal, `--simulate`). The
current rig calibration is in `scanning/data/calib_results/` (`elp_camera`,
`my_proj`, `my_stereo`); the October Gray-code setup is kept as
`my_proj_2026-10-07` and `my_stereo_2026-10-07`. The scanner code
is adapted from [3DScanner-GrayCode](https://github.com/guillaume-charron/3DScanner-GrayCode)
(MIT license, `scanning/LICENSE`).

## Train and evaluate the recognition model

From `generate_data/` (commands are also in `generate_data/command.txt`):

```bash
cd generate_data
python -m faceid.cache data/synth_v1 --workers 8   # once: preprocess every scan
python -m faceid.train data/synth_v1 --out runs/edgeconv
python -m faceid.evaluate runs/edgeconv            # thresholds.json + report.txt
```

Generating more synthetic data runs on SMU M3 with `make_dataset.sbatch`.
The dashboard uses `generate_data/runs/edgeconv` by default.

### Real scans (.ply from the scanner)

Put the scanner's `.ply` files in one folder per person (attacks such as
printed photos go in a subfolder, e.g. `alice/spoof/`), then turn them into a
dataset that `faceid.cache`, `train` and `evaluate` read like the synthetic one:

```bash
cd generate_data
python -m faceid.import_scans ~/captures data/rig_v1 --split 0 0.5 0.5
python -m faceid.cache data/rig_v1
cp -r runs/edgeconv runs/edgeconv_rig       # evaluate rewrites thresholds.json in the run
python -m faceid.evaluate runs/edgeconv_rig --cache data/rig_v1/cache_4096.npz
```

Every file is read by `facesim.pointcloud.load_cloud`, which also reads the
dashboard's live scans: binary or ASCII PLY (the scanner's `cloud.ply`,
Open3D, MeshLab), `.pcd`, `.npy` and `.npz`, in meters or millimeters, and in
the camera frame or a y-up viewer frame. `python -m faceid.import_scans -h`
lists the options.

## Data

Biometric data never goes in git: the dashboard's database and saved scans
(`dashboard/data/`), the synthetic scans, and the scanner recordings are all
git-ignored.
