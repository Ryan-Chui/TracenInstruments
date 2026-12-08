"""Three-step phase-shifting structured-light algorithm."""

import cv2
import numpy as np


def three_step_patterns(
    shape, period_pixels=24, mean=127, amplitude=100, axis="x"
):
    """Return three phase-shifted patterns varying along one image axis."""
    height, width = shape
    if axis == "x":
        coordinate = np.arange(width, dtype=np.float32)[None, :]
        phase = 2 * np.pi * coordinate / period_pixels
    elif axis == "y":
        coordinate = np.arange(height, dtype=np.float32)[:, None]
        phase = 2 * np.pi * coordinate / period_pixels
    else:
        raise ValueError("axis must be 'x' or 'y'")
    return [
        np.broadcast_to(
            mean + amplitude * np.cos(phase + offset), (height, width)
        ).astype(np.uint8)
        for offset in (0, 2 * np.pi / 3, 4 * np.pi / 3)
    ]


def decode_three_step(images, modulation_threshold=0.08):
    """Decode wrapped phase and a confidence mask from three camera images."""
    if len(images) != 3:
        raise ValueError("Three-step decoding requires exactly three images.")
    first, second, third = (np.asarray(image, dtype=np.float32) for image in images)
    if first.shape != second.shape or first.shape != third.shape:
        raise ValueError("All phase images must have the same dimensions.")

    numerator = np.sqrt(3.0) * (third - second)
    denominator = 2.0 * first - second - third
    phase = np.mod(np.arctan2(numerator, denominator), 2 * np.pi)
    modulation = np.sqrt(numerator**2 + denominator**2) / 3.0
    brightness = (first + second + third) / 3.0
    confidence = modulation / np.maximum(brightness, 1.0)
    return phase, confidence >= modulation_threshold


def phase_to_projector_x(phase, period_pixels, fringe_order=0):
    """Convert wrapped phase to projector x coordinates for one known order."""
    return (np.asarray(phase) / (2 * np.pi) + fringe_order) * period_pixels


def smooth_phase_coordinate(coordinate, period_pixels, valid, sigma):
    """Average a coarse phase map locally, as a unit vector per pixel.

    Only the integer fringe order is taken from the coarse phase, so smoothing
    it costs no precision -- the fine phase still sets the value inside the
    fringe -- while making the order far less likely to be picked wrongly.
    Averaging the phase as a complex unit vector keeps the 0/2*pi seam from
    pulling values to the middle of the range, and weighting by ``valid``
    keeps undecoded pixels from dragging their neighbours.
    """
    if sigma <= 0:
        return np.asarray(coordinate, dtype=np.float64)
    phase = np.asarray(coordinate, dtype=np.float64) / period_pixels * 2 * np.pi
    weight = np.asarray(valid, dtype=np.float32)
    real = cv2.GaussianBlur((np.cos(phase) * weight).astype(np.float32), (0, 0), sigma)
    imaginary = cv2.GaussianBlur((np.sin(phase) * weight).astype(np.float32), (0, 0), sigma)
    total = cv2.GaussianBlur(weight, (0, 0), sigma)
    smoothed = np.asarray(coordinate, dtype=np.float64).copy()
    usable = total > 1e-3
    angle = np.arctan2(imaginary[usable] / total[usable], real[usable] / total[usable])
    smoothed[usable] = np.mod(angle, 2 * np.pi) / (2 * np.pi) * period_pixels
    return smoothed


def correct_phase_nonlinearity(
    coordinate, period_pixels, valid, harmonics=8, bins=72, minimum_cycles=2.0,
    passes=3,
):
    """Remove the repeating phase error a non-sinusoidal projector leaves behind.

    Three-step decoding assumes the projected intensity is a pure cosine. A
    projector's gamma curve makes it something else, and the harmonics that adds
    show up as a phase error that repeats within every fringe -- mostly three
    times per fringe, which is what a measured scan showed as ripples across an
    otherwise flat wall.

    The error is recovered without a calibration target. Across a surface
    spanning several fringes the true wrapped phase is close to uniformly
    distributed, so any lumpiness in the histogram of the decoded phase is the
    error's doing: a phase that is compressed somewhere piles pixels up there.
    Density and error are related by ``density - 1 = -d(error)/d(phase)``, so
    integrating the measured lumpiness gives the error back.

    That reasoning needs the surface to cover at least ``minimum_cycles``
    fringes, counted from how often the decoded coordinate wraps across the
    image; with fewer, the histogram describes the scene rather than the
    projector and correcting from it would bend real geometry. The coordinate
    is then returned unchanged.

    Reading the error off the decoded phase rather than the true one makes
    each pass a first-order correction, which leaves a residue at twice the
    frequency when the error is large: a measured 38 degree error removed the
    third harmonic but left a sixth. ``passes`` repeats the estimate on the
    corrected coordinate, which clears it; on that scan both harmonics were
    gone after three, and further passes changed nothing.
    """
    coordinate = np.asarray(coordinate, dtype=np.float64)
    if harmonics < 1 or passes < 1:
        return coordinate
    for _ in range(passes):
        corrected = _one_nonlinearity_pass(
            coordinate, period_pixels, valid, harmonics, bins, minimum_cycles
        )
        if corrected is None:
            break
        coordinate = corrected
    return coordinate


def _one_nonlinearity_pass(
    coordinate, period_pixels, valid, harmonics, bins, minimum_cycles
):
    """One first-order estimate, or None when the histogram cannot be trusted."""
    mask = np.asarray(valid, dtype=bool)
    sample = coordinate[mask]
    if sample.size < bins * 20:
        return None
    if coordinate.ndim == 2 and coordinate.shape[1] > 1:
        step = np.diff(coordinate, axis=1)
        both = mask[:, :-1] & mask[:, 1:]
        rows = max(int(np.any(mask, axis=1).sum()), 1)
        crossings = np.count_nonzero((np.abs(step) > 0.5 * period_pixels) & both)
        if crossings / rows < minimum_cycles:
            return None

    angle = np.mod(sample / period_pixels * 2 * np.pi, 2 * np.pi)
    counts, _ = np.histogram(angle, bins=bins, range=(0, 2 * np.pi))
    density = counts / (sample.size / bins) - 1.0
    centres = (np.arange(bins) + 0.5) / bins * 2 * np.pi

    theta = np.mod(coordinate / period_pixels * 2 * np.pi, 2 * np.pi)
    error = np.zeros_like(theta)
    for order in range(1, harmonics + 1):
        cosine = 2 * np.mean(density * np.cos(order * centres))
        sine = 2 * np.mean(density * np.sin(order * centres))
        # error = -integral(density), term by term
        error += -(cosine * np.sin(order * theta) - sine * np.cos(order * theta)) / order
    return coordinate - error * period_pixels / (2 * np.pi)


def synthetic_phase_capture(shape, period, disparity, noise_std, rng):
    """Simulate three camera captures with a horizontal projector displacement."""
    patterns = three_step_patterns(shape, period)
    captures = []
    for pattern in patterns:
        shifted = cv2.warpAffine(
            pattern,
            np.float32([[1, 0, disparity], [0, 1, 0]]),
            (shape[1], shape[0]),
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32)
        captures.append(np.clip(shifted + rng.normal(0, noise_std, shape), 0, 255))
    return captures
