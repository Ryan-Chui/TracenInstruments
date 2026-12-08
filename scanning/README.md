This program was updated from [this repository](https://github.com/guillaume-charron/3DScanner-GrayCode)
to work for my specific usecase. That being, on a mac machine.
It runs in the project's single environment (Python 3.12, OpenCV contrib 4.x;
see the README one folder up). It was developed on Python 3.10.22.

# Structured Light 3D Scanner

<p float="left">
  <img src="data/point_clouds/Groot/720/360view.gif" width="32%" />
  <img src="data/point_clouds/Bouda/600/360view.gif" width="32%" /> 
  <img src="data/point_clouds/Elephant/360view.gif" width="32%" />
</p>

## Table of content
- [Installation](#installation)
- [Scanner module](#scanner-module)
- [Application usage](#application-usage)
- [Disclaimer](#disclaimer)
- [Citation](#citation)

This repo uses a projector and camera to scan an objet using structured light (Gray codes). The projected patterns are captured by the camera and the 3D points are triangulated using the calibration info of the stereo setup. The project was made as a final assignment for the IFT6145 class at UdeM.

## Installation

1. Set up the project environment from the project folder (one level up):
   `pip install -r requirements.txt`. It also installs this folder's `scanner`
   module (`pip install -e ./scanning`).
2. Run the scripts here from this folder (`cd scanning`); their paths
   (`./data/...`) are relative to it.
3. Follow the camera/projector calibration workflow in
   [calibration/README.md](calibration/README.md), then run the scan scripts
   in `src/` or the harness below.

## Scanner module

The scanner module is used to open a camera with OpenCV, project, capture and decode Gray codes and triangulate the 3d points to make a point cloud.

Here's a list of the packages in this module:
- **acquisition** : Contains the Camera class to open a webcam on a separate thread
- **calibration** : Contains 2 classes
    1. **CameraCalibrator** : Used to calibrate the camera
    2. **ProjCamCalibrator** : Used to calibrate the projector and the stereo setup (projector + camera)
- **grayCode** : Functions to create the Gray code images and decode the captured frames
- **triangulation** : Triangulation class to compute the 3d points based on the camera and projector decoded points
- **utils** : Visualization functions for the decoding results and the 3d point cloud

## Application usage

The scan scripts are in `src/`: `3-capture_decode.py` captures Gray-code
patterns and `4-triangulate.py` reconstructs the point cloud. Camera and
projector calibration is documented separately in
[calibration/README.md](calibration/README.md).

The algorithm comparison harness is
[structured_light_harness.py](structured_light_harness.py). It compares
three-step phase shifting with single-shot coded-dot projection. The algorithm
implementations are separated into
[phase_shifting.py](phase_shifting.py) and
[coded_dots.py](coded_dots.py) for reuse by future camera/projector data
streams. The coded-dot decoder uses one camera image and the known projected
pattern to recover camera/projector correspondences; it does not require a
second camera.

```powershell
python .\structured_light_harness.py
```

For real 3D measurements, calibrate the camera and projector and triangulate
the returned correspondences. The synthetic coded-dot test uses a planar
homography only to evaluate matching quality.

When the projector is available, the hardware mode loads the saved
camera/projector calibration. The default `dots` algorithm captures one ELP
frame:

```powershell
python .\structured_light_harness.py --hardware `
  --camera 0 --width 1280 --height 720 `
  --projector-width 1280 --projector-height 720 `
  --camera-calibration .\data\calib_results\elp_camera `
  --projector-calibration .\data\calib_results\my_proj `
  --stereo-calibration .\data\calib_results\my_stereo
```

Press `Space` in the camera window to capture. `--width` and `--height` must
match the camera calibration and the actual frame size the camera delivers;
startup reports and rejects a mismatch rather than applying an ROI in the
wrong coordinate space. Projector dimensions are separate. If the projector
is currently run at another resolution, pass its original calibration
dimensions with `--projector-calibration-width` and
`--projector-calibration-height`. The projector must be extended rather than
mirrored, and the camera/projector must not move after calibration.

The default coded-dot pattern uses 20-pixel spacing, 6-pixel radius, and 65%
cell occupancy to increase point-cloud density. The
decoder uses SIFT when available (with ORB fallback), which is more tolerant of
projector-to-camera scale and blur. These
projector dots are still separated enough for the current camera scale. If the
diagnostic output reports weak camera features, increase the radius or reduce
density, for example:

```powershell
python .\structured_light_harness.py --hardware --algorithm dots `
  --dot-spacing 24 --dot-radius 8 --dot-density 0.55 `
  --output .\data\point_clouds\dots.ply
```

Each dots capture also saves `dots_camera_capture.png` and
`dots_projector_pattern.png` beside the requested output. The console reports
projector and camera feature counts, ratio-test matches, and mutual matches;
these counts identify whether the problem is dot visibility or descriptor
matching.

To reject wall points when the ROI border contains only the background, use:

```powershell
python .\structured_light_harness.py --hardware --algorithm dots `
  --foreground-only --background-depth-tolerance 0.05 `
  --output .\data\point_clouds\dots_foreground.ply
```

The harness fits a sloped background plane from the top and upper side borders
of the ROI, keeping points at least 5 cm closer to the local background depth.
It avoids the lower border because a subject's shoulders can overlap it. Keep
a visible strip of wall above and beside the subject when selecting the ROI.

The hardware run writes valid triangulated positions to
`data/point_clouds/coded_dots.ply` by default. The PLY contains geometry only,
without color. Override the destination and depth filter with `--output`,
`--min-depth`, and `--max-depth`. It can be opened in CloudCompare, MeshLab,
Blender, or Open3D. Synthetic mode evaluates decoding only; it does not
produce a meaningful 3D point cloud because it has no physical calibration.

To run the physical three-step phase path, capture each projected phase image
when prompted:

```powershell
python .\structured_light_harness.py --hardware --algorithm phase `
  --period 24 --output .\data\point_clouds\phase.ply
```

The phase path captures twelve real camera frames: coarse and fine sets of
three horizontal and three vertical phase shifts. The coarse full-frame phase
sets the absolute location, while the default 64-pixel fine phase improves
depth precision. Adjust the fine periods with `--phase-fine-period-x` and
`--phase-fine-period-y`.

Phase scans report projector-coordinate reprojection residuals in pixels.
Projector X is constrained by the light-sheet triangulation, so the Y residual
is the more informative consistency check. Alongside the PLY, the harness
saves the final unwrapped projector coordinates as `.projector_x.npy` and
`.projector_y.npy`, plus `.projector_valid.npy` for the decode-validity mask.

For the RGB color-stripe scan, use:

```powershell
python .\structured_light_harness.py --hardware --algorithm color_stripes `
  --output .\data\point_clouds\color_stripes.ply
```

The RGB channels carry three phase shifts in each image, so one image gives a
dense projector coordinate along one axis. This requires the color ELP camera
and is more geometrically complete than the single-axis version, though it
remains more sensitive to color-channel response and motion than monochrome
multi-frame phase shifting.

The default scan projects five frames, reported at startup: a bright and a dark
reference frame, a coarse horizontal and vertical stripe pattern, and a fine
horizontal pattern. Both additions exist because **depth comes almost entirely
from the projector column**. The triangulator intersects each camera ray with
the sheet of light of one projector column, so projector-X error maps straight
into Z, while projector-Y error barely moves the reconstructed point. With this
rig that sensitivity is about **0.9 mm of Z per projector-X pixel** at 0.6 m.

**Reference frames.** The three-step formula assumes its three samples share a
mean and amplitude. They do not: the projector, the surface and the camera all
treat the channels differently, and skin reflects red far more than blue. The
bright/dark pair measures that per pixel and per channel, and
`normalize_with_reference` divides it out. The previous approach estimated the
correction from whole-image percentiles, which is biased whenever the projector
lights only part of the frame -- at 0.6 m it lights about 15% of it, so the
percentiles were dominated by unlit background and each channel received a
different wrong correction. That rotated the three-step phasor and injected
tens of pixels of projector-X error, i.e. centimetres of Z smear, on a target
that was not moving at all.

Pixels whose bright/dark gap is smaller than `--color-stripe-min-span` camera
counts are dropped, because that gap is then mostly sensor noise. So are pixels
where the bright frame has clipped: measured on a real capture, 94-98% of the
pixels whose white reference clipped had clipped stripe frames too, so the
phase there is gone rather than merely distorted. Keeping them would put
invented geometry into the cloud.

**Exposure.** This is the setting that decides how much of a face survives.
Automatic exposure meters the whole room, which during a scan is mostly unlit,
so it opens up until the projected rectangle burns out. On a measured face
scan that discarded 40% of the face to clipping and left only 25% of it
usable; with no clipping the same capture would have kept 67%.

Before each color-stripe scan the harness therefore projects the bright
reference frame, measures what fraction of the scan area clips, and if that is
over `--exposure-clip-target` (default 2%) steps down through
`--exposure-candidates`. The candidates run **brightest first and the search
stops at the first one that clears the target**, so it settles on the
brightest exposure that does not clip -- darker than that needlessly loses the
dim parts of the subject. Pass `--exposure` to pin a value and skip the search,
or `--no-auto-exposure` to leave the camera alone.

The exposure in [calibration/README.md](calibration/README.md) is for
calibration only, where it keeps the projected dots from washing out. It is
too dark for scanning a face, so do not carry it over to a scan.

What no exposure can rescue is the subject's dark hair: its bright/dark gap is
near the noise floor even unclipped, so it stays below `--color-stripe-min-span`.
Structured light does not recover dark hair well, and the face geometry does
not need it.

**Fine pass.** The coarse period spans the whole projector
(`--color-stripe-period`, default 1280), so one degree of phase error is about
3 mm of Z. Finer patterns are unwrapped against it with the same
`unwrap_phase_coordinate` the phase algorithm uses, so the coarse decode only
has to pick the right fringe rather than carry the full-period phase error into
depth.

A wrong fringe puts those points on a duplicate surface one fine period away,
and the guide must therefore be accurate to within half the next period. Going
straight from 1280 to 128 asks it to be right to +/-64 px, which a measured
face scan could not manage: the face came back as two surfaces about 220 mm
apart, and so did the wall. `--color-stripe-fine-periods` is therefore a chain,
default `320 128`: 1280 only has to land within +/-160 px to pick the right
320-fringe, and the unwrapped 320 result is then accurate enough to pick the
right 128-fringe. Each period costs one frame, and passing no periods disables
the fine pass.

Before it picks a fringe the guide is smoothed with
`--color-stripe-coarse-smoothing` (Gaussian sigma in camera pixels, default 8).
Only the integer fringe number comes from the guide, so this costs no depth
precision; on the measured scan it cut neighbouring-pixel fringe disagreements
from 3.6% to 0.2% and improved wall flatness from 30 mm to 19 mm RMS.

### Projector gamma and the Z ripple

With the fringe chain in place a measured wall came back flat on average but
rippled, in regular waves of about 25 mm peak-to-peak. The ripple is projector
gamma. Three-step phase shifting assumes the projector emits the sinusoid it is
given; a gamma curve adds a third harmonic to it, which the three-step solution
reads as a phase error repeating three times per fringe. An FFT of the wall's
plane-fit residual put the dominant ripple at 43.2 projector px against the
42.7 px (128/3) that a third harmonic predicts -- a 1.2% match.

`--color-stripe-phase-harmonics` (default 8, 0 disables) corrects it, and needs
no gamma measurement or extra frames. A phase error of any shape makes the
decoded phase linger at some values and rush past others, so across a surface
spanning several fringes the histogram of wrapped phase is no longer flat, and
its deviation from flat is the negative derivative of the error. The harness
fits that deviation as a Fourier series and subtracts the implied error. The
correction is skipped where the valid region covers fewer than two fringes,
since the histogram then says nothing about phase the surface never visited.

On the measured face scan, fitting a plane to the wall behind the subject
(robust fit, 2.5 sigma trimming, ~33,000 inliers). "Ripple" is the residual
with everything smoother than 30 projector px removed, so it excludes any
genuine shape in the wall:

| | wall plane RMS | ripple |
|---|---|---|
| uncorrected | 28.2 mm | 25.7 mm |
| 3 harmonics | 17.3 mm | 15.6 mm |
| 8 harmonics | 14.6 mm | 12.7 mm |
| 12 harmonics | 13.9 mm | 11.9 mm |

Fitting more harmonics keeps helping slightly, but the gain after 8 is small
enough to be fitting noise in the histogram. The estimate is read off the
decoded phase rather than the true one, which makes each pass first-order and
leaves a residue at twice the frequency: one pass took the third harmonic of
the measured error from 0.605 to 0.050 but left a sixth at 0.157. The
correction therefore runs three times, after which both were gone and further
passes changed nothing. Half the ripple survives the
correction: the wall is lit at a grazing angle where the stripes are both
compressed and dim, which is the worst case for this estimator. If a future rig
has the projector's gamma curve to hand, correcting the patterns before they
are displayed is better still: this estimator can only remove error that shows
up as phase nonuniformity, and it cannot remove any error that is constant
across the whole fringe.

### Colour sampling and the channel blur

Correcting gamma left the wall half as rippled but still well short of the
sensor's own noise floor. The decoded projector-X disagreed between
neighbouring pixels by 2.8 px, where photon and read noise at the measured
modulation account for 0.27 px, and that disagreement did not shrink as the
stripes got brighter -- so it was not noise but a deterministic error.

It comes from colour sampling. A colour camera measures one primary per
photosite and interpolates the other two, which is harmless when colour
varies slowly -- the assumption every demosaic algorithm makes. Colour
stripes break it deliberately: the whole signal is in colour, and the three
channels are a third of a fringe apart. On a measured scan the decoded phase
differed by 3.37 px (+/- 0.03) between even and odd camera columns against
0.0006 px between even and odd rows, which the stripes run along, and the
strongest single period in the error was 2.01 camera px -- the column pitch
of the colour grid.

`--color-stripe-channel-blur` (default 1.5 camera px, 0 disables) blurs each
channel horizontally before decoding. A symmetric blur cannot shift the phase
of a sinusoid and all three channels get the same one, so the three-step
solve is untouched; at this sigma a 128 px stripe loses under 1% of its
amplitude. Measured on the same face scan, after the gamma correction:

| | wall plane RMS | ripple | neighbouring-pixel phase |
|---|---|---|---|
| no blur | 13.5 mm | 10.9 mm | 2.80 px |
| 1.0 px | 8.1 mm | 6.3 mm | 0.97 px |
| 1.5 px | 7.7 mm | 5.8 mm | 0.86 px |
| 2.0 px | 7.4 mm | 5.3 mm | 0.77 px |

The gain has mostly arrived by 1.5 px and the rest costs real detail, since
the blur is applied to the camera image and cannot tell a stripe from a
feature. It also smears the edge of the lit region: on the simulated wall it
left plane RMS unchanged (0.66 -> 0.62 mm) but pushed 5% more border pixels
out to the local-outlier filter.

Blurring the white and black reference frames instead changes nothing
(13.50 -> 13.45 mm), which is how the error was placed in the stripe frames
rather than in the per-pixel normalisation.

### Reading each channel twice

What survived both corrections was not noise. Three-step decoding assumes the
three channels share a brightness offset and an amplitude, sit exactly 120
degrees apart, and each hold a pure cosine. Fitting the channels of a measured
scan against the decoded phase, on a block of the wall behind the subject:

| | amplitude | brightness offset | phase step |
|---|---|---|---|
| blue | 117.8 | 163.3 | -- |
| green | 158.2 | 130.0 | 126.6 deg |
| red | 192.6 | 154.8 | 113.7 deg |

Amplitudes differ by 1.64x, offsets by 33 counts, the steps are not 120
degrees, and green and red carry 22% second harmonic against blue's 7%. Those
four deviations put an error on the phase at one, two and three times per
fringe -- which is exactly where the leftover ripple sat. Fed through this
model, they predict 11.3 degrees of phase error, or 7.3 mm of Z. The wall
measured 7.7 mm.

None of it can be corrected from the capture itself. Fitting the channels
needs a phase to fit against, and the only phase available is the one already
carrying the error, so the fit absorbs it and the correction is circular; a
generalised least-squares solve built this way changed nothing (7.68 -> 7.85
mm). Breaking that needs a second, independent reading.

`--color-stripe-pairing` (default `finest`) projects the finest stripe pattern
a second time, half a period along, and decodes from half the difference.
Reading a channel as ``DC + A*f(t)`` and again as ``DC + A*f(t + pi)`` makes
the difference free of ``DC`` and of every even harmonic of ``f`` -- and the
even harmonics are precisely the ones a three-step solve turns into phase
error. Dividing each channel by its own RMS then equalises the amplitudes.
With the channel model above:

| | phase error RMS | first harmonic | third harmonic | as Z |
|---|---|---|---|---|
| one frame | 11.26 deg | 10.25 deg | 10.69 deg | 7.3 mm |
| paired | 1.05 deg | 0.00 deg | 0.00 deg | 0.7 mm |

It costs one projected frame, so a scan is seven rather than six. Only the
finest period is paired by default, because the coarser ones only pick a
fringe and have whole pixels of margin for that; `all` pairs every fine
period and `none` restores the single-frame behaviour. On the simulated wall,
whose channels are already ideal, it still took plane RMS from 0.62 to 0.46 mm.

Confirmed on the rig on 2026-12-08, on a capture in a dark room. Pairing on
its own, with no other correction, took the wall's third harmonic from 26.43
to 2.85 mm -- the even-harmonic cancellation doing exactly what it is meant
to -- and wall plane RMS from 39.1 to 28.3 mm. The measured gain is real but
smaller than the 10x the channel model predicted, because the other two
corrections already remove part of the same error.

### How far away the subject stands

Depth comes from triangulating a camera ray against a projector plane, so a
fixed error in the decoded projector column costs more depth the further away
the surface is -- as the square of the distance. With this rig's projector
focal length of 1987 px and 182 mm baseline, one projector pixel is
``Z^2 / (f * b)``, or about ``2.77 * Z^2`` mm. Sampled through the actual
triangulation that holds to within 8% from 0.66 m to 3.0 m.

Brightness does not join in. Measured across one capture, the projector's
contribution held between 98 and 121 counts from 1.2 m to 3.4 m, and the
decoded phase stayed between 0.41 and 0.57 px. The projector's light spreads
as the square of distance but each camera pixel also covers that much more
area, and the two cancel. So in a dark room the phase precision is the same
everywhere and the whole distance dependence is geometric.

At the 0.45 px of phase error this rig achieves, for a 160 mm-wide face:

| subject distance | face in camera px | depth noise per pixel |
|---|---|---|
| 0.6 m | 188 | 0.45 mm |
| 0.8 m | 141 | 0.80 mm |
| 1.0 m | 113 | 1.24 mm |
| 1.25 m | 90 | 1.94 mm |
| 1.5 m | 75 | 2.80 mm |
| 2.0 m | 56 | 4.98 mm |
| 2.5 m | 45 | 7.78 mm |

Distance costs twice over: depth noise grows as the square of it, and the
face lands on fewer camera pixels, so fine detail goes as well. Moving a
subject from 1.25 m to 0.8 m is worth 2.4x in depth noise and 1.6x in
lateral resolution -- more than every correction in this file put together.

The near limit is the projected rectangle, which is ``1280 / f * Z`` across:
0.39 m wide at 0.6 m and 0.32 m at 0.5 m. Below about 0.5 m a head no longer
fits in it. **Stand the subject at 0.6 to 0.8 m**, and mark the floor, since
an unmarked distance is the largest uncontrolled variable left in the scan.

Nothing in the pipeline needs retuning for distance. The lit rectangle always
holds 1280/128 = 10 fringes of the finest pattern whatever the distance, so
the self-calibrating corrections keep their footing; the depth band finds its
own anchor; and `--min-depth` / `--max-depth` (0.2 and 3.0 m) already cover
the usable range. The one thing that does break is a subject standing within
about 0.2 m of the wall behind them, where no depth band can separate the two.

### Room light

The decode reads the projector's contribution and nothing else, so room light
is not a background to subtract -- it is noise to compete with, because its
shot noise lands on every stripe frame. A scan of the same rig with the
ceiling lights on measured 140 counts of room light inside the lit rectangle
against 64 from the projector, a per-pixel signal-to-noise of about 5. It
returned 31,429 usable pixels against 53,427 in the dark, and roughly twice
the depth roughness, with nothing in the output to say why. Every correction
above still helped on it; none of them can recover signal that was never
recorded.

The harness now prints an ambient check after the reference frames are
captured, and says plainly when room light dominates. Scan in the dark.

Two things this does not fix. Roughly 85% of the remaining high-frequency
error is not the column alternation, and while the channel model above
accounts for most of the error that is a fixed function of position, the rest
has no identified cause. And the subject moves: across the six frames of one capture the face drifted 1.3
camera px downwards while the wall held to 0.17 px. The stripes run
vertically, so a vertical drift barely moves the phase, but it does
misregister the per-pixel reference against a textured face.

### What the three corrections are worth together

All measured on one capture in a dark room, subject at 1.233 m where a
projector pixel is 4.14 mm of Z. Per-pixel depth noise is the disagreement
between neighbouring pixels on a solid block of the subject, which no real
surface shape contributes to; wall flatness is a robust plane fit behind him.

| | per-pixel depth noise | wall plane RMS |
|---|---|---|
| none of them | 12.45 mm | 39.1 mm |
| channel blur only | 4.75 mm | 32.1 mm |
| blur + gamma harmonics | 2.20 mm | 16.0 mm |
| all three | **1.66 mm** | **9.5 mm** |

Taking each away from the full set, to see what it is carrying:

| removed | per-pixel depth noise |
|---|---|
| channel blur | 10.06 mm |
| gamma harmonics | 2.22 mm |
| paired capture | 2.20 mm |

The channel blur does most of the work and the other two are worth about
half a millimetre each. Note the wall sits at 2.9 m here against the
subject's 1.2 m, where a projector pixel is 6.3x more depth, so its RMS is
not comparable to the subject's figures or to earlier captures at other
distances.

### Measuring against the wall behind the subject

After those three, what is left on the wall is not noise: folding its depth
residual by position within a fringe gave an amplitude of 9.1 mm out of a
9.8 mm plane RMS, so nearly all of it repeats with the pattern.

A flat surface in the frame measures that directly. Over a plane the
projector column should be a smooth low-order function of camera position, so
anything left after fitting one, and still locked to the fringe, is error.
The scan finds the wall itself, fits a cubic to it, averages the residual
into 36 bins of fringe phase, and subtracts that curve from every projector
column. It is on by default; `--no-color-stripe-flat-reference` turns it off,
and it costs no extra frames.

On the dark-room capture:

| | wall plane RMS | fringe-locked ripple |
|---|---|---|
| the three corrections above | 9.75 mm | 9.12 mm |
| and this one | **5.75 mm** | **0.70 mm** |

It skips itself rather than guess: the surface must be separated from the
subject in depth, hold at least 2000 points, span at least three fringes, and
yield a curve smaller than an eighth of a period. A scan with nothing behind
the subject is left exactly as it was.

**Finding the wall is the hard part, not measuring it.** A robust plane fit
started on the whole scan does not reject the subject. A person is too much
of the scan to be an outlier -- 22,000 of 54,000 points here -- so the fit
settles into a compromise between the person and the wall and stays there,
keeping 44,978 points of 54,547. Tightening the trim changed that by two
points. The curve measured off the blend had roughly the right size, 0.91 px
against 1.00, but the wrong shape, and removed only half the ripple.
Tightening the inlier band does not help either, and cannot: the ripple being
measured is 9 mm on a wall whose whole spread is 10 mm, so any band tight
enough to exclude the person also keeps only the points where the ripple
passes through zero. RANSAC from 6 to 20 mm showed exactly that -- the
tighter the band, the smaller the measured amplitude and the less came out.

So the subject is cut out by depth first, at the emptiest depth between it
and the background. Two things make that cut robust. The subject's peak comes
from the same histogram the depth band uses, but its *far edge* does not:
that walk stops at the first upturn in density, which on a person is still
inside the person -- the face peaked at 1.27 m, the chest at 1.42 m, and the
walk stopped at 1.32 m where the body ran to 1.66 m. And the far end of the
search cannot be the median, which is only on the background when the
background is larger; here the person held more pixels than the wall and the
median sat at 1.59 m, on him. A high percentile is on the background whenever
there is one, and the cut came out at the same 1.78 m for every percentile
from 70 to 95 and every histogram resolution tried.

Fitted on half the wall and applied to the other half, it removed 70% of the
ripple there; fitted on the near half and applied to the far half, 71%, the
two curves correlating 0.96 and 0.93. That the curve barely changes between
1.78 m and 3.00 m is the reason for applying it to the subject at all.

**What it does to the face is not measured, and one scan cannot measure it.**
A face has no flat reference, so folding its residual by fringe phase picks
up the face's own shape: that measurement returned amplitudes between 0.85
and 1.54 px depending only on which polynomial order was subtracted first,
which means it is measuring the fit, not the rig. Per-pixel depth noise over
the face did improve, 1.67 mm to 1.59 mm, and a few hundred more face points
survived. The case for the correction on a face rests on the wall evidence
being depth-independent, not on a measurement of the face.

On the simulated flat wall at 0.600 m (`--simulate`), fitting a plane to the
output gives:

| | plane RMS | max deviation | Z median |
|---|---|---|---|
| percentiles, no fine pass | 21.0 mm | 364 mm | 0.594 m |
| current defaults | 0.94 mm | 33.0 mm | 0.600 m |
| defaults without the channel blur | 0.58 mm | 4.0 mm | 0.600 m |

Those are software-only figures, since the simulator reconstructs with the same
calibration it renders with; real rig error and subject motion add to them.

The blur looking harmful here is not evidence against it. The simulator draws
each colour channel exactly, with no Bayer mosaic to undo, so blurring along x
only smears signal that was already clean. On the rig it is the single largest
correction of the four (10.06 mm of per-pixel noise down to 1.66 mm). Judge it
on the rig, not here.

The flat-surface correction does not run in simulation at all, and should not:
the simulated scene is one wall with nothing in front of it, so there is no
subject to separate from a background, and fitting the wall to correct the
wall would only measure itself. It reports that it is skipping and leaves the
coordinates alone.

To recover the earlier two-frame behaviour, for example to compare against an
older scan, disable both additions:

```powershell
python .\structured_light_harness.py --hardware --algorithm color_stripes `
  --no-color-stripe-reference --color-stripe-fine-periods
```

Decoded correspondences outside the active projector dimensions are rejected.
The pipeline also rejects isolated depth spikes using a local 5x5
depth-consistency check against valid neighboring points only. Adjust
`--depth-outlier-tolerance` if valid sharp edges are being removed or noise
remains.

Color-stripe output also applies a robust Z-depth band around the median
foreground depth. The default minimum half-band is ±20 cm; adaptive expansion
to four median absolute deviations is capped at ±30 cm to limit depth smear.
An explicitly larger `--depth-band-tolerance` is still respected. Set
`--depth-band-tolerance 0.10` for a narrower minimum, or increase it if the
subject's valid depth range is being clipped.

**Where the band is centred matters more than its width.** A scan of a person
in a room sees at least two surfaces, and the wall behind usually covers more
of the projected rectangle than the subject does. On a measured scan the face
sat at 0.96 m with 8,199 points and the wall at 1.90 m with 38,446, so the
median landed at 1.50 m and a band around it kept the wall and discarded the
entire face. `--depth-band-anchor` therefore defaults to `foreground`: it
centres on the nearest peak in the depth histogram that holds at least
`--depth-band-min-fraction` of the points (default 0.10), which skips sparse
near-field noise but stops at the subject. Pass `--depth-band-anchor median`
for the old behaviour.

The anchor is a histogram peak rather than a window walked inwards from the
nearest points, because such a window slides. A window wide enough to cover a
face is also wide enough to touch the wall behind it, and once it does the
larger surface drags it the rest of the way: on a capture with the face 200 mm
in front of the wall, a 200 mm window ended up on the wall every time. A peak
cannot slide, because the valley between the two surfaces holds it in place.

Whether a peak holds enough points is measured over the peak's own mode --
outwards to the valley on each side, not simply everything within the band.
A band around a small bump in front of the subject also covers the subject,
so counting everything the band reaches lets the bump pass: 700 points at
0.91 m, 1.4% of the scan, cleared a 10% threshold by leaning on a face at
1.05 m.

The band was widened to ±30 cm while the decode itself was producing
centimetres of smear. That is no longer what it absorbs, so a narrower band
should now be achievable -- tighten it against a measured capture rather than
by feel.

To keep only points in front of a wall or other background surface, use the
same border-based depth filter as the other hardware modes:

```powershell
python .\structured_light_harness.py --hardware --algorithm color_stripes `
  --foreground-only --background-depth-tolerance 0.05 `
  --output .\data\point_clouds\color_stripes_foreground.ply
```

Leave a strip of background visible around the subject inside the selected
ROI so the background depth can be estimated.
If the fitted plane would retain fewer than 5% of depth-valid points, the
harness logs that it is falling back to the ROI-border median depth. This
avoids near-empty scans when a plane fit extrapolates badly, though the
fallback can retain more background than a reliable plane fit.

By default, hardware mode projects four AprilTags on a solid dark background
(without scan stripes), detects them in the camera image, and automatically
computes the scan area. The live camera preview is then cropped to that area.
The underlying captured frames remain in full camera coordinates so the
existing calibration continues to apply. Use `--roi-only` to run just this
tag projection and detection step, then exit with the detected rectangle
reported as `ROI_RESULT`. If detection is not suitable for a setup, use
`--manual-roi` for the interactive selector, or use `--full-frame` to scan the
complete camera frame. The tag size and edge margin can be adjusted with
`--roi-tag-size` and `--roi-tag-margin`.
During automatic detection, the camera preview stays open and detection retries
until all four tags are visible; press Q or Escape to cancel. Use
`--roi-timeout SECONDS` to set a limit (0 means no timeout). With `--no-preview`,
detection defaults to a 30-second timeout unless one is specified.

For scripted runs, apply a camera-image rectangle `X Y WIDTH HEIGHT`:

```powershell
python .\structured_light_harness.py --hardware --algorithm phase `
  --camera-roi 250 100 700 520 `
  --output .\data\point_clouds\phase_roi.ply
```

The same option works with `--algorithm dots`. Coordinates refer to the
1280x720 camera image, with `(0, 0)` at the upper-left.

For physical coded-dot scans, ROI masking is applied before ORB feature
matching. The planar homography rejection used by the synthetic test is
disabled because a 3D face is not a single plane; mutual descriptor matching
and the ROI still reject unrelated features.

Phase decoding also reconstructs illuminated background surfaces by design.
For a mostly planar background around the ROI, remove points near its
estimated depth with:

```powershell
python .\structured_light_harness.py --hardware --algorithm phase `
  --background-depth-tolerance 0.03
```

The tolerance is in meters. This uses the ROI border as the background
estimate; keep some background visible around the object and do not use it
when the border contains the object.

For a face or other object in front of the background, discard all points on
the background side of that plane:

```powershell
python .\structured_light_harness.py --hardware --algorithm phase `
  --foreground-only --background-depth-tolerance 0.03 `
  --min-depth 0.30 --max-depth 1.20
```

Depth `z` is measured forward from the camera. Use `--min-depth` and
`--max-depth` to reject physically impossible near/far points for your setup.

Phase output keeps every valid camera pixel by default. If processing or file
size becomes excessive, use `--phase-sample-step 2` or `--phase-sample-step 4`
to decimate the point cloud.

## Running scans from the dashboard

The dashboard (`python dashboard/app.py`, from the project folder) runs the
color-stripe scan itself, as its own process, once the person's face has stayed
aligned for a second:

```bash
python structured_light_harness.py --hardware --algorithm color_stripes \
    --auto-capture --no-preview --camera 0 --output <dashboard/data/last_capture/color_stripes.ply>
```

It reads the `.ply` that writes. Three options exist for this, and all of them
work with every algorithm; without them the harness behaves as before:

- `--auto-capture`: capture each pattern `--projector-settle` seconds (default
  1.0) after showing it, instead of waiting for SPACE. ROI detection with the
  AprilTags is already automatic.
- `--no-preview`: do not open the camera preview window (`--manual-roi` needs it).
- `--simulate` (with `--simulate-distance`, default 0.6 m): replace the
  projector and camera with a flat wall seen through the saved calibration,
  lens distortion included (`simulated_rig.py`). It checks that capture,
  decoding, triangulation, and everything downstream run without the rig, for
  example:

  ```bash
  python structured_light_harness.py --hardware --simulate --algorithm color_stripes \
      --auto-capture --no-preview --output ./data/point_clouds/simulated.ply
  ```

  A correct scan of it is a plane at that distance. It says nothing about the
  real rig's accuracy.

Extra harness options for dashboard scans (for example `--foreground-only
--background-depth-tolerance 0.05`) go in the `SCANNER_ARGS` environment
variable.

Unit tests: `python -m unittest discover -s tests` (from this folder).

## Disclaimer

This repository is for educational purposes only. The code and algorithm implemented are derived from the original authors' repositories and papers. All rights are reserved to the original authors of the papers and repositories this code is based on.

## Citation
This code is based on the implementation that can be found in this [repository](https://github.com/sjnarmstrong/gray-code-structured-light/tree/master?fbclid=IwAR3WoIdu-mVJEMWzUqAHYBba239Xw2OCyVLBepdD05pllM9HTA3PPwxCibw) and on this [tutorial](https://www.morethantechnical.com/blog/2017/11/17/projector-camera-calibration-the-easy-way/).
If you find this work useful, please ensure that you cite the original authors:
```
@INPROCEEDINGS{7781767,
  author={Yang, Liming and Normand, Jean-Marie and Moreau, Guillaume},
  booktitle={2016 IEEE International Symposium on Mixed and Augmented Reality (ISMAR)}, 
  title={Practical and Precise Projector-Camera Calibration}, 
  year={2016},
  volume={},
  number={},
  pages={63-70},
  doi={10.1109/ISMAR.2016.22}
}

@inproceedings{3D-Modeling,
	author = {Xu, Yi and Aliaga, Daniel G.},
	title = {Robust Pixel Classification for 3D Modeling with Structured Light},
	booktitle = {Proceedings of Graphics Interface 2007},
	series = {GI '07},
	year = {2007},
	isbn = {978-1-56881-337-0},
	location = {Montreal, Canada},
	pages = {233--240},
	numpages = {8},
	acmid = {1268556},
	publisher = {ACM},
	address = {New York, NY, USA},
	keywords = {3D reconstruction, direct and global separation, structured light},
} 

@INPROCEEDINGS{calib, 
	author={D. Moreno and G. Taubin}, 
	booktitle={2012 Second International Conference on 3D Imaging, Modeling, Processing, Visualization Transmission}, 
	title={Simple, Accurate, and Robust Projector-Camera Calibration}, 
	year={2012}, 
	volume={}, 
	number={}, 
	pages={464-471}, 
	doi={10.1109/3DIMPVT.2012.77}, 
	ISSN={1550-6185}, 
	month={Oct},}

@inproceedings{NayarSeperation,
	author = {Nayar, Shree K. and Krishnan, Gurunandan and Grossberg, Michael D. and Raskar, Ramesh},
	title = {Fast Separation of Direct and Global Components of a Scene Using High Frequency Illumination},
	booktitle = {ACM SIGGRAPH 2006 Papers},
	series = {SIGGRAPH '06},
	year = {2006},
	isbn = {1-59593-364-6},
	location = {Boston, Massachusetts},
	pages = {935--944},
	numpages = {10},
	acmid = {1141977},
	publisher = {ACM},
	address = {New York, NY, USA},
	keywords = {coded illumination, direct illumination, global illumination, image decomposition, image manipulation, interreflections, subsurface scattering, translucency, volumetric scattering},
} 
```
