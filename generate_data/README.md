# Synthetic data and face recognition

Two Python packages that turn the scanner's point clouds into a decision:

- **`facesim`** makes synthetic training data: FLAME heads scanned by a
  virtual copy of the rig (USB camera + DLP projector), with the same
  structured-light decoding and the same artifacts as the real rig.
- **`faceid`** is the recognition model: an EdgeConv point-cloud network that
  says who a scan is (or that it's nobody enrolled) and whether it is a live
  face or a printed photo.

The dashboard (`../dashboard/`) uses `faceid` through `gallery.FaceID` and
`runs/edgeconv`. Everything here runs from this folder, in the project
environment (see the README one folder up).

## Pipeline

```
    FLAME 2023 head model (models/flame2023_Open.pkl)
        |  random identity (shape), expression, head pose, skin, hair, room light
        V
    scene: a face in front of a wall, or a printed photo of it (spoof)
        |  virtual scanner: render the Gray-code frames the camera would capture,
        |  decode them, triangulate camera rays against projector columns
        V
    data/synth_v1/        id_XXXXX/scan_YYY.npz + attack_YYY.npz, index.csv     python -m facesim.generate
        |  preprocess every scan once: outlier removal, nose tip, 9.5 cm crop,
        |  center, 4096 points, divide by 0.1 m
        V
    data/synth_v1/cache_4096.npz                                               python -m faceid.cache
        |  train FaceNet: EdgeConv encoder -> 128-D embedding + liveness score
        V
    runs/edgeconv/model.pt                                                     python -m faceid.train
        |  pick thresholds on validation people, measure on test people
        V
    runs/edgeconv/thresholds.json, report.txt, scores.png                      python -m faceid.evaluate
        |
        V
    gallery.FaceID: enroll people (5 scans), identify a new scan               dashboard / python -m faceid.gallery

Real scans join at the dataset step: scanner .ply files -> python -m faceid.import_scans -> same layout as data/synth_v1
```

## Run

From this folder, with the project environment active:

```bash
# 1. synthetic data (synth_v1 was 500 people x (20 scans + 2 photo attacks), on M3)
python -m facesim.generate --flame models/flame2023_Open.pkl --masks models/FLAME_masks.pkl \
    --out data/synth_v1 --identities 500 --scans-per-identity 20 --attacks-per-identity 2 --workers 8
python -m facesim.preview data/synth_v1/id_0000*/scan_000.npz -o look.png   # quick look

# 2. recognition
python -m faceid.cache data/synth_v1 --workers 8   # once: preprocess every scan
python -m faceid.train data/synth_v1 --out runs/edgeconv
python -m faceid.evaluate runs/edgeconv            # thresholds.json, report.txt, scores.png
python -m faceid.gallery runs/edgeconv             # demo: enroll 5 test people, try every kind of attempt
```

Baseline for comparison (same losses, PointNet encoder):

```bash
python -m faceid.train data/synth_v1 --out runs/pointnet --encoder pointnet
python -m faceid.evaluate runs/pointnet
```

Every command has `-h`. `command.txt` has the same commands. Big datasets are
generated on SMU M3 with `make_dataset.sbatch` (settings at the top, or at
submit time: `IDENTITIES=4 SCANS=3 ATTACKS=1 NAME=test sbatch -p dev -c 8 --mem=16G -t 0:20:00 make_dataset.sbatch`).
Runs resume (scans already on disk are skipped), and each person is seeded by
number, so raising `IDENTITIES` on an existing run only adds the new people.

## Technology, and why

| What | Used for | Why |
|---|---|---|
| **FLAME 2023 Open** (`models/`) | Head shapes and expressions | A statistical 3D head model: random shape coefficients give new, realistic people. The Open version is CC-BY-4.0; the older FLAME versions are non-commercial only, which matters with TI as sponsor. |
| **NumPy** | FLAME forward pass, z-buffer rasterizer, virtual scanner, decoding | No PyTorch or chumpy needed to make data, so generation runs anywhere, including M3's CPU nodes. |
| **Gray-code structured light** (`facesim.patterns`) | Simulated scans | Same `PatternSet` makes the projector images and decodes the camera frames, so code tested on synthetic captures runs unchanged on real ones. |
| **SciPy** (`cKDTree`) | Outlier removal, nose search, crop | Fast neighbor queries on 30k-point clouds. SciPy 1.17+ is needed on recent macOS. |
| **PyTorch** | `faceid` model, training, inference | Runs on an NVIDIA GPU (`cuda`), an Apple-silicon Mac (`mps`), or the CPU, picked automatically. |
| **EdgeConv** (from DGCNN) | Point-cloud encoder | Learns from each point's neighborhood, where the shape of a nose bridge or brow ridge lives. Beat PointNet in every measure here (Results). |
| **CosFace** + embeddings | Identity | Open-set: strangers are rejected and new people are enrolled without retraining. |
| **Matplotlib, Pillow** | Previews, score histograms, saved pattern frames | Quick looks at clouds and results. |
| **Slurm on SMU M3** (`make_dataset.sbatch`) | Large datasets | One node, many cores: `facesim.generate --workers` already runs scans in parallel. |

## How the synthetic data is made (`facesim`)

**People.** Each identity is a random FLAME shape (100 coefficients,
seeded by identity number), skin albedo, and hair. Each scan of that person
adds a random expression, head pose, distance, and room light.

| Varies per scan | Range | Why |
|---|---|---|
| Head pose | yaw ±10°, pitch ±10°, roll ±5° | The subject faces the rig, so these are only the small misalignments a cooperating person still has. |
| Distance, offset | nose 0.40-0.65 m from the camera, within ±3 cm of the optical axis | The working range of the rig. |
| Expression | 30 coefficients, 30% neutral, jaw open up to 0.15 rad | Same person, different face. |
| Skin albedo | 0.18-0.70 | Wide on purpose: dark skin returns less light. |
| Room light | ambient 0-0.5 of projector white, a lamp in 40% of scans, 0-8% frame-to-frame flicker | Room light is what breaks structured light. |
| Wall | 0.4-1.5 m behind the nose | Something behind the face, like the real scene. |

**Spoofs.** `--attacks-per-identity` adds printed-photo attacks: a frontal
"photo" of the person on a flat or curved sheet held in front of the rig.

**The virtual scanner** (physical mode, the default) does what the real rig does:

1. figure out what the camera sees and which of it the projector can light
   (z-buffer from the camera, shadow map from the projector)
2. render every pattern frame the USB camera would capture: diffuse shading,
   projector falloff and black level, room light, lens blur, shot + read noise,
   8-bit quantization, auto exposure
3. decode the frames with `patterns.PatternSet.decode` (the same code you run on the real rig)
4. triangulate camera rays against projector column planes

So the point clouds come out with the real artifacts: holes where the
projector is shadowed (beside the nose), dropouts on dark hair and eyes,
stair-stepping from column quantization, noise growing with distance, flying
pixels at edges, and worse data under strong room light. On a test head at
0.5 m the median error is ~0.3 mm (Gray code). `--mode ideal` skips the images
and returns exact surface points + Gaussian noise; it's fast and good for debugging.

**The rig** is stored the way OpenCV's `stereoCalibrate` reports a
calibration (camera K, projector K, `X_projector = R @ X_camera + T`), so the
real rig's numbers can be pasted into `rig.json` and passed back with `--rig`.
The default is a 1280x720 camera (70° HFOV), a 1280x720 projector (40°), 15 cm
apart, aimed at 0.5 m. Lens distortion is not simulated.

**Output.** Each scan is an `.npz` in the camera frame (meters, x right,
y down, z away from the camera): `points`, `uv` (camera pixel of each point),
`intensity`, `label` (0 wall, 1 skin, 2 eye, 3 hair, 4 spoof medium), and
`meta` (pose, lighting, true nose position). Only points within 15 cm of the
true nose are kept, at most 30,000. `index.csv` lists every scan with its
person, kind (`live`, `print_flat`, `print_curved`), and split. Splits are by
person, never by scan (80/10/10%: 390 train, 54 validation, 56 test people
in synth_v1), so the model is always tested on people it never saw.
`config.json` stores every setting, so a dataset can be regenerated exactly.

Speed: ~1.5 s per scan per core on the Mac, ~2.1 s on M3. synth_v1 (11,000
scans, 3.3 GB) took 6 minutes on 64 cores.

## How recognition works (`faceid`)

**Preprocessing** (`facesim.pointcloud.preprocess_face`). Every source goes
through the same steps, so the network always sees the same kind of input,
whatever produced the cloud:

```
    raw cloud (meters, z away from the sensor)
      -> drop NaNs and stray points
      -> find the nose tip (closest well-supported point to the sensor,
         searched only where the points are face-sized crowds, so stray
         clumps of mis-decoded points in front of the face are skipped)
      -> keep a sphere around it (9.5 cm: the face)
      -> center on the nose tip, resample to a fixed number of points
      -> divide by a FIXED scale (0.1 m, not per-face: face size helps identify people)
```

**Why an embedding.** A classifier can only answer "which of the people I was
trained on is this?" and it always names somebody, even for a stranger. The
embedding head instead places every scan on a 128-D sphere so that scans of
the same person land close together. To recognize someone you compare their
embedding with the stored ones (cosine similarity) and only accept a match
above a threshold. New people are enrolled without retraining, and strangers
fall below the threshold instead of being forced into a class. (This is why
faceid replaced the TinyPointNet classifier in `firstrun.py`.)

**Why EdgeConv.** PointNet runs the same MLP on every point by itself, then
takes the max. It never sees how a point sits relative to its neighbors, and
that is where the shape of a nose bridge or brow ridge lives. EdgeConv gives
each point its 16 nearest neighbors and learns from the offsets
(neighbor - point), i.e. the local surface shape. Here the neighbors are found
once in 3D (DGCNN refinds them in feature space at every layer), which for a
face is simpler and nearly as good.

**The network** (`faceid.model.FaceNet`):

```
    points (B, 1024, 3);            nose at the origin, units of 0.1 m
        |
        |  encoder: 4 EdgeConv layers (64, 64, 128, 256), mixed to 512, max + mean pool
        V
    face summary (B, 1024)
        |----------------------------------|
        V                                  V
    embedding                          liveness (real vs photo)
    (B, 128), length 1                 (B,) one number: > 0 real face, < 0 printed photo
```

**Training** (`faceid.train`). Every epoch sees every training scan once, as
1024 random points of its 4096 cached ones, with noise added (±10° rotation,
0.5 mm jitter, a random hole, random dropout). There is no scale augmentation:
size is identity. Two losses:

- **CosFace** (s=30, m=0.35) on live scans: pulls a person's scans together and
  pushes different people apart. The margin is what lets a single threshold
  separate "same person" from "different person", including for people the
  model has never seen.
- **Liveness** (binary cross-entropy) on all scans: real face = 1, photo = 0.
  Live scans are weighted by spoofs / live, so the 2 photos per person count as
  much as the 20 live scans.

AdamW (lr 1e-3, weight decay 1e-4) with a one-cycle schedule, 60 epochs. Every
2 epochs the model is checked on the validation people: TAR at FAR 0.1% (set the
threshold so only 0.1% of different-person comparisons pass, count how many
same-person comparisons pass). The best epoch is saved as `model.pt`. Picking
the checkpoint by performance on unseen people at a low false-accept rate is
what we care about; training accuracy says little about it.

**Thresholds** (`faceid.evaluate`). The match threshold is the lowest value
that accepts at most 0.01% (FAR 1e-4) of validation impostor attempts
(template vs probe). The liveness threshold rejects every validation spoof
(and never goes below 0.5). Both go into `thresholds.json`, which
`gallery.FaceID` and the dashboard read. Evaluation averages 4 disjoint
1024-point slices of each scan ("views"), which steadies the embedding at
almost no extra cost.

**Decisions** (`faceid.gallery.FaceID`), in order:

1. quality: fewer than 3000 face points -> `rescan`
2. liveness below threshold -> `reject_spoof`
3. best cosine below the match threshold -> `reject_unknown`
4. otherwise -> `accept`, and say who

**Enrollment** averages 5 scans taken in one sitting into a template. Scans
with too few face points or that look like a spoof are skipped. A bad capture
would poison the template, so with 3+ scans any scan whose median similarity
to the person's other scans is below 0.5 is dropped too (same-person scans
usually score ~0.9, strangers ~0). One-scan
enrollment was measured and rejected: a single bad scan can't be checked
against anything, and to stay safe the threshold had to rise so far that 2 in
3 real users were turned away (vs 7% with 5 scans).

## Results

`runs/edgeconv` (1024 points, best epoch 42), thresholds from 54 validation
people, measured on 56 test people never trained on (`runs/edgeconv/report.txt`):

| | |
|---|---|
| 1:1 false accepts at the threshold (FAR) | 0.026% (12 of 46,200) |
| 1:1 real users rejected (FRR) | 2.14% |
| Equal error rate | 1.55% |
| Printed photos passed as live | 0% (0 of 112) |
| Live faces rejected as photos | 0% (0 of 1,120) |
| 1:N, 28 enrolled: right person / wrong person | 97.9% / 0% |
| 1:N strangers accepted | 0% (0 of 560) |

EdgeConv vs PointNet (CPU runs, 512 points, 20 epochs): TAR at FAR 1e-4 96.1%
vs 92.7%, FRR 4.3% vs 9.0%, EER 2.14% vs 2.26%. Note that false
identifications grow with the number of people enrolled (roughly gallery size
x FAR): for big galleries, lower `--far` or verify a claimed identity instead.

## Real scans

The scanner writes `.ply` files. `faceid.import_scans` turns a folder of them
(one subfolder per person, attacks in a subfolder like `alice/spoof/`) into the
same layout as `data/synth_v1`, so `faceid.cache`, `train`, and `evaluate`
work unchanged:

```bash
python -m faceid.import_scans ~/captures data/rig_v1 --split 0 0.5 0.5
python -m faceid.cache data/rig_v1
cp -r runs/edgeconv runs/edgeconv_rig       # evaluate rewrites thresholds.json in the run
python -m faceid.evaluate runs/edgeconv_rig --cache data/rig_v1/cache_4096.npz
```

Every file is read by `facesim.pointcloud.load_cloud`, which also reads the
dashboard's live scans: binary or ASCII PLY, `.pcd`, `.npy`, and `.npz`, in
meters or millimeters, in the camera frame or a y-up viewer frame.

## Files

| Path | What it is |
|---|---|
| `facesim/flame.py` | FLAME head model in plain NumPy (load .pkl, sample, forward pass) |
| `facesim/raster.py` | pinhole camera + z-buffer rasterizer used for ray casting |
| `facesim/rig.py` | camera + DLP projector geometry (matches OpenCV stereo calibration) |
| `facesim/patterns.py` | Gray-code / phase-shift patterns and the decoder (works on real captures too) |
| `facesim/scanner.py` | the virtual scanner: render pattern images, decode, triangulate |
| `facesim/scene.py` | place a face (or a printed-photo spoof) in front of the rig |
| `facesim/pointcloud.py` | PLY/PCD/NPZ I/O, `load_cloud`, outlier removal, nose-tip crop, resampling |
| `facesim/datasets.py` | PyTorch Dataset for synthetic scans + the training augmentation |
| `facesim/generate.py` | command-line dataset generator |
| `facesim/preview.py` | quick-look images of point clouds |
| `faceid/import_scans.py` | step 0: real `.ply` captures -> a dataset folder |
| `faceid/cache.py` | step 1: preprocess every scan once into one `.npz` |
| `faceid/model.py` | encoders, embedding + liveness heads, CosFace loss |
| `faceid/train.py` | step 2: training loop, checkpoint picked on validation people at low FAR |
| `faceid/evaluate.py` | step 3: thresholds, score distributions, open-set identification report |
| `faceid/gallery.py` | step 4: `FaceID` for the real system: enroll people, identify a scan |
| `examples/decode_frames.py` | decode a folder of captured pattern frames into a point cloud (synthetic or real) |
| `make_dataset.sbatch`, `command.txt` | M3 job script; command notes |
| `models/` | FLAME 2023 Open + FLAME vertex masks |
| `runs/edgeconv/` | the trained model the dashboard uses |
| `runs/edgeconv_512/`, `runs/pointnet_512/`, `firstrun.py`, `data/test/` | earlier runs, the old TinyPointNet classifier, and the first 5-person test dataset |

`data/synth_v1/` is not in git (3.3 GB of scans + the 272 MB cache). The
dashboard's placeholder scanner and the `faceid.gallery` demo read it, so copy
it over from M3 or generate it with the commands above.

## Limits

- Not simulated: beards, glasses, real hair geometry, specular highlights, lens
  distortion, and motion during the pattern sequence. Only printed-photo spoofs
  (no masks, screens, or 3D prints).
- Synthetic scans keep only the 15 cm around the true nose, so synthetic data
  never contains the wall or body; real scans do. The face-sized-crowd nose
  search is meant for that, but check `faceid.import_scans` warnings on the
  first real captures.
- The model has only seen faces and photos of faces. A flat wall from the
  dashboard's simulated scanner scored 0.99 live and was accepted; a check that
  a face is present is still needed.
- Not yet measured on real rig captures. `facesim/__init__.py` and
  `datasets.py` mention an FR3DK reader (`fr3dk.py`, `FR3DKScans`) that is not
  in this folder; FR3DK's `.pcd` files can be read with
  `facesim.pointcloud.read_pcd` / `load_cloud`.
- `faceid.train` always starts from scratch; fine-tuning `runs/edgeconv` on real
  scans would need a start-from-checkpoint option.
