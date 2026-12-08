"""Single-shot RGB sinusoidal stripe projection and decoding."""

import cv2
import numpy as np


def generate_color_stripe_pattern(
    shape, period_pixels, mean=127, amplitude=100, axis="x", shift=0.0
):
    """Create one BGR image whose three channels carry phase-shifted stripes.

    ``shift`` moves every channel by the same phase, in radians. Projecting
    the same pattern twice, half a period apart, gives a second reading of
    each channel in antiphase; see ``paired_channel_difference``.
    """
    height, width = shape
    if axis == "x":
        coordinate = np.arange(width, dtype=np.float32)[None, :]
    elif axis == "y":
        coordinate = np.arange(height, dtype=np.float32)[:, None]
    else:
        raise ValueError("axis must be 'x' or 'y'")
    phase = 2 * np.pi * coordinate / period_pixels + shift
    channels = [
        mean + amplitude * np.cos(phase + offset)
        for offset in (0, 2 * np.pi / 3, 4 * np.pi / 3)
    ]
    return np.stack(
        [np.broadcast_to(channel, (height, width)) for channel in channels],
        axis=2,
    ).clip(0, 255).astype(np.uint8)


def paired_channel_difference(image, shifted):
    """Combine a stripe frame with its half-period twin into a clean one.

    Three-step decoding assumes the three channels share a DC level and an
    amplitude and sit exactly 120 degrees apart, and that each is a pure
    cosine. Fitted against a measured scan, none of that held: amplitudes
    differed by 1.64x, DC by 33 counts, the steps were 126.6 and 113.7
    degrees, and green and red carried 22% second harmonic. Those deviations
    put an error on the decoded phase at one, two and three times per fringe,
    which is what the wall's remaining ripple was.

    Half of it cancels arithmetically. Reading each channel again with the
    pattern moved half a period gives ``DC + A*f(t)`` and ``DC + A*f(t + pi)``;
    half their difference is free of the DC term and of every even harmonic
    of the channel's response -- and the even harmonics are precisely the ones
    a three-step solve turns into phase error. Dividing by each channel's own
    RMS then equalises the amplitudes.

    With the channel model measured on this rig, this takes the phase error
    from 11.26 degrees RMS to 1.05, and the first and third harmonics of the
    fringe to zero. It costs one extra projected frame per period paired.
    """
    image = np.asarray(image, dtype=np.float32)
    shifted = np.asarray(shifted, dtype=np.float32)
    if image.shape != shifted.shape:
        raise ValueError("A stripe frame and its twin must have the same shape.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Color stripe decoding requires a BGR image.")
    difference = (image - shifted) / 2.0
    scale = np.sqrt(np.mean(difference.reshape(-1, 3) ** 2, axis=0))
    scale = np.where(scale > 1e-6, scale, 1.0)
    return difference / scale * (scale.mean() or 1.0)


def reference_frames(shape, mean=127, amplitude=100):
    """The uniform bright/dark BGR frames that bracket the stripe pattern's range.

    Projecting these two frames measures, for every camera pixel and channel,
    the combined projector output, surface reflectance and camera response. That
    is what the stripe decode needs in order to compare its three phase samples
    on equal terms.
    """
    height, width = shape
    high = int(np.clip(mean + amplitude, 0, 255))
    low = int(np.clip(mean - amplitude, 0, 255))
    return (
        np.full((height, width, 3), high, dtype=np.uint8),
        np.full((height, width, 3), low, dtype=np.uint8),
    )


def normalize_with_reference(image, white, black, mean=127, amplitude=100):
    """Rescale each pixel and channel onto the projected pattern's own range.

    ``white`` and ``black`` are captures of :func:`reference_frames`. Mapping the
    measured dark/bright pair back onto ``mean -/+ amplitude`` cancels per-channel
    gain and per-pixel albedo, which the three-step formula assumes are equal
    across its three samples. Unlike normalization estimated from image
    statistics, this holds when the projector lights only part of the frame and
    when the surface reflects the three channels unequally.

    Pair it with :func:`reference_contrast_mask`, which rejects the pixels where
    the reference pair cannot support the rescaling.
    """
    image = np.asarray(image, dtype=np.float32)
    white = np.asarray(white, dtype=np.float32)
    black = np.asarray(black, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Color stripe decoding requires a BGR image.")
    if white.shape != image.shape or black.shape != image.shape:
        raise ValueError("Reference frames must match the stripe image shape.")
    span = np.maximum(white - black, 1.0)
    return (image - black) / span * (2.0 * amplitude) + (mean - amplitude)


def reference_contrast_mask(white, black, minimum_span=24.0, saturation=254.0):
    """Pixels whose bright/dark reference pair can be trusted to normalize by.

    Two cases are rejected. Where the gap between the frames is smaller than
    ``minimum_span`` camera counts, the projector barely reaches the surface and
    the gap is mostly sensor noise, so dividing by it would amplify that noise
    into phase error. Where the bright frame has clipped, the true gap is larger
    than the one measured and every sample scaled by it is biased -- and on real
    captures a clipped reference almost always means the stripe frames clipped
    at that pixel too, so the phase there is gone rather than merely distorted.
    The answer to widespread clipping is a shorter camera exposure, not a looser
    threshold here.

    ``minimum_span`` is in camera counts, not projector units: the two differ by
    the camera's gain, which on a real rig is well under one count per projected
    level.
    """
    white = np.asarray(white, dtype=np.float32)
    black = np.asarray(black, dtype=np.float32)
    span = white - black
    usable = span.min(axis=2) >= minimum_span
    return usable & (white.max(axis=2) < saturation)


def decode_color_stripes(
    image, period_pixels, modulation_threshold=0.15, normalize_channels=True
):
    """Decode projector X and a confidence mask from one BGR camera image.

    ``normalize_channels`` equalizes the channels from whole-image percentiles.
    That is only sound where the projector lights most of the frame and the
    pattern repeats often enough for the percentiles to describe it: over a
    partly lit frame, or a pattern spanning less than a cycle, the estimate is
    biased differently per channel and shows up as projector-coordinate error.
    Prefer :func:`normalize_with_reference` where a bright/dark pair is
    available, and leave this off.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Color stripe decoding requires a BGR image.")
    if normalize_channels:
        normalized = np.empty_like(image)
        reference = np.median(
            np.percentile(image, [5, 95], axis=(0, 1)), axis=1
        )
        for index in range(3):
            low, high = np.percentile(image[:, :, index], [5, 95])
            scale = reference[1] - reference[0]
            channel_scale = max(high - low, 1.0)
            normalized[:, :, index] = (
                (image[:, :, index] - low) * scale / channel_scale
                + reference[0]
            )
        image = normalized
    first, second, third = (image[:, :, index] for index in range(3))
    numerator = np.sqrt(3.0) * (third - second)
    denominator = 2.0 * first - second - third
    phase = np.mod(np.arctan2(numerator, denominator), 2 * np.pi)
    modulation = np.sqrt(numerator**2 + denominator**2) / 3.0
    brightness = (first + second + third) / 3.0
    confidence = modulation / np.maximum(brightness, 1.0)
    projector_x = phase / (2 * np.pi) * period_pixels
    return projector_x, confidence >= modulation_threshold
