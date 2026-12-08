"""Color-stripe decoding: reference normalization and fine-period unwrapping.

The scene here is deliberately trivial -- camera pixel (x, y) sees projector
column x -- so the projector coordinate the decoder should return is known
exactly. What it does reproduce is the two conditions that made real scans
smear in depth: the projector lights only part of the camera frame, and the
surface returns the three channels unequally.
"""

import unittest
import unittest.mock
from types import SimpleNamespace

import cv2
import numpy as np

import phase_shifting
import structured_light_harness as harness
from colored_stripes import (
    decode_color_stripes,
    paired_channel_difference,
    generate_color_stripe_pattern,
    normalize_with_reference,
    reference_contrast_mask,
    reference_frames,
)

SHAPE = (240, 640)
COARSE = 640
MEAN, AMPLITUDE = 127, 100
# Only the middle band is lit, so whole-image percentiles see mostly background.
LIT = (slice(40, 200), slice(80, 560))
GAINS = (0.55, 0.85, 1.10)  # skin reflects red far more than blue


def stripe_args(**overrides):
    args = SimpleNamespace(
        projector_height=SHAPE[0],
        projector_width=SHAPE[1],
        color_stripe_period=COARSE,
        color_stripe_fine_periods=[64],
        no_color_stripe_reference=False,
        color_stripe_min_span=24.0,
        color_stripe_coarse_smoothing=0.0,
        color_stripe_phase_harmonics=0,
        color_stripe_channel_blur=0.0,
        color_stripe_pairing="none",
        phase_mean=MEAN,
        phase_amplitude=AMPLITUDE,
        modulation_threshold=0.15,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def render(pattern, gains=GAINS, albedo=None, noise=0.0, seed=0):
    """What the camera sees: the lit band only, scaled per channel."""
    frame = np.zeros((SHAPE[0], SHAPE[1], 3), dtype=np.float32)
    frame[LIT] = np.asarray(pattern, dtype=np.float32)[LIT]
    frame *= np.asarray(gains, dtype=np.float32)[None, None, :]
    if albedo is not None:
        frame *= albedo[:, :, None]
    if noise:
        frame += np.random.default_rng(seed).normal(0, noise, frame.shape)
    return frame.clip(0, 255).astype(np.uint8)


def capture_frames(args, **kwargs):
    return {
        name: render(pattern, **kwargs)
        for name, pattern in harness.build_color_stripe_patterns(args)
    }


def truth_x():
    return np.broadcast_to(np.arange(SHAPE[1], dtype=np.float64), SHAPE)


class ReferenceNormalizationTests(unittest.TestCase):
    def test_reference_frames_bracket_the_pattern_range(self):
        white, black = reference_frames(SHAPE, MEAN, AMPLITUDE)
        self.assertEqual(white.shape, (SHAPE[0], SHAPE[1], 3))
        self.assertTrue((white == MEAN + AMPLITUDE).all())
        self.assertTrue((black == MEAN - AMPLITUDE).all())

    def test_normalization_undoes_channel_gain_and_albedo(self):
        pattern = generate_color_stripe_pattern(
            SHAPE, COARSE, MEAN, AMPLITUDE, axis="x"
        )
        albedo = np.full(SHAPE, 0.6, dtype=np.float32)
        white, black = reference_frames(SHAPE, MEAN, AMPLITUDE)
        scaled = normalize_with_reference(
            render(pattern, albedo=albedo),
            render(white, albedo=albedo),
            render(black, albedo=albedo),
            MEAN,
            AMPLITUDE,
        )
        lit = reference_contrast_mask(
            render(white, albedo=albedo), render(black, albedo=albedo)
        )
        self.assertTrue(lit[LIT].all())
        # Recovers the projected values, not the attenuated ones. The residue is
        # 8-bit quantization, magnified by undoing the channel gain and albedo.
        self.assertLess(
            float(np.abs(scaled[LIT] - pattern[LIT].astype(np.float32)).max()), 4.0
        )

    def test_contrast_mask_rejects_unlit_pixels(self):
        white, black = reference_frames(SHAPE, MEAN, AMPLITUDE)
        lit = reference_contrast_mask(render(white), render(black))
        self.assertTrue(lit[LIT].all())
        self.assertFalse(lit[0, 0])
        self.assertFalse(lit[-1, -1])

    def test_contrast_mask_rejects_a_clipped_bright_reference(self):
        """An over-exposed white frame understates the gap it is divided by."""
        white, black = reference_frames(SHAPE, MEAN, AMPLITUDE)
        overexposed = render(white, gains=(2.0, 2.0, 2.0))
        lit = reference_contrast_mask(overexposed, render(black))
        self.assertFalse(lit[LIT].any())
        # The same surface at a workable exposure is kept.
        self.assertTrue(
            reference_contrast_mask(render(white), render(black))[LIT].all()
        )

    def test_mismatched_reference_shape_is_rejected(self):
        white, black = reference_frames(SHAPE, MEAN, AMPLITUDE)
        with self.assertRaisesRegex(ValueError, "match the stripe image shape"):
            normalize_with_reference(white, white[:, :10], black)


class FinePeriodTests(unittest.TestCase):
    def test_empty_disables_the_fine_pass(self):
        self.assertEqual(
            harness.color_stripe_fine_periods(
                stripe_args(color_stripe_fine_periods=[])
            ),
            [],
        )

    def test_fine_periods_must_be_shorter_than_coarse(self):
        with self.assertRaisesRegex(RuntimeError, "must all be smaller than"):
            harness.color_stripe_fine_periods(
                stripe_args(color_stripe_fine_periods=[COARSE])
            )

    def test_fine_periods_are_ordered_longest_first(self):
        self.assertEqual(
            harness.color_stripe_fine_periods(
                stripe_args(color_stripe_fine_periods=[64, 256, 128])
            ),
            [256, 128, 64],
        )

    def test_pattern_order_matches_the_enabled_passes(self):
        names = [name for name, _ in harness.build_color_stripe_patterns(stripe_args())]
        self.assertEqual(
            names, ["white", "black", "coarse_x", "coarse_y", "fine_x_64"]
        )

        chained = harness.build_color_stripe_patterns(
            stripe_args(color_stripe_fine_periods=[128, 64])
        )
        self.assertEqual(
            [name for name, _ in chained],
            ["white", "black", "coarse_x", "coarse_y", "fine_x_128", "fine_x_64"],
        )

    def test_pairing_adds_one_frame_for_the_finest_period(self):
        names = lambda **kw: [
            name for name, _ in harness.build_color_stripe_patterns(stripe_args(**kw))
        ]
        self.assertEqual(
            names(color_stripe_fine_periods=[128, 64], color_stripe_pairing="finest"),
            ["white", "black", "coarse_x", "coarse_y",
             "fine_x_128", "fine_x_64", "fine_x_64_shifted"],
        )
        self.assertEqual(
            names(color_stripe_fine_periods=[128, 64], color_stripe_pairing="all"),
            ["white", "black", "coarse_x", "coarse_y", "fine_x_128",
             "fine_x_128_shifted", "fine_x_64", "fine_x_64_shifted"],
        )
        self.assertEqual(
            names(color_stripe_fine_periods=[], color_stripe_pairing="finest"),
            ["white", "black", "coarse_x", "coarse_y"],
        )

    def test_the_twin_is_the_pattern_half_a_period_along(self):
        patterns = dict(harness.build_color_stripe_patterns(
            stripe_args(color_stripe_fine_periods=[64], color_stripe_pairing="finest")
        ))
        plain = patterns["fine_x_64"].astype(np.float32)
        twin = patterns["fine_x_64_shifted"].astype(np.float32)
        np.testing.assert_allclose(twin[:, 32:, :], plain[:, :-32, :], atol=1.5)

        reduced = harness.build_color_stripe_patterns(
            stripe_args(no_color_stripe_reference=True, color_stripe_fine_periods=[])
        )
        self.assertEqual([name for name, _ in reduced], ["coarse_x", "coarse_y"])

    def test_every_pattern_has_projector_dimensions(self):
        for _, pattern in harness.build_color_stripe_patterns(stripe_args()):
            self.assertEqual(pattern.shape, (SHAPE[0], SHAPE[1], 3))
            self.assertEqual(pattern.dtype, np.uint8)


class DecodeAccuracyTests(unittest.TestCase):
    """Projector-X error drives depth, so these bound it directly."""

    def error(self, args, **kwargs):
        projector_x, _, mask, _ = harness.decode_color_stripe_frames(
            capture_frames(args, **kwargs), args
        )
        self.assertTrue(mask[LIT].any())
        return np.abs(projector_x - truth_x())[mask & self._lit_mask()]

    def _lit_mask(self):
        mask = np.zeros(SHAPE, dtype=bool)
        mask[LIT] = True
        return mask

    def test_reference_and_fine_pass_recover_projector_x(self):
        error = self.error(stripe_args())
        self.assertLess(float(np.percentile(error, 95)), 2.0)

    def test_survives_noise_and_varying_albedo(self):
        rng = np.random.default_rng(3)
        albedo = rng.uniform(0.55, 1.0, SHAPE).astype(np.float32)
        error = self.error(stripe_args(), albedo=albedo, noise=2.0)
        self.assertLess(float(np.percentile(error, 95)), 6.0)

    def test_reference_normalization_beats_image_percentiles(self):
        """The regression: percentile normalization invents projector-X error."""
        with_reference = self.error(stripe_args(color_stripe_fine_periods=[]))
        percentiles = self.error(
            stripe_args(color_stripe_fine_periods=[], no_color_stripe_reference=True)
        )
        self.assertLess(
            float(np.percentile(with_reference, 95)),
            float(np.percentile(percentiles, 95)) / 4.0,
        )

    def test_fine_pass_sharpens_the_coarse_estimate(self):
        coarse_only = self.error(stripe_args(color_stripe_fine_periods=[]), noise=2.0)
        with_fine = self.error(stripe_args(), noise=2.0)
        self.assertLess(
            float(np.percentile(with_fine, 95)),
            float(np.percentile(coarse_only, 95)),
        )

    def test_fine_unwrapping_picks_the_right_fringe(self):
        """A wrong fringe order would land points on a duplicate surface."""
        args = stripe_args()
        error = self.error(args, noise=2.0)
        fringe = np.rint(error / args.color_stripe_fine_periods[0])
        self.assertLess(float((fringe != 0).mean()), 0.01)

    def test_coverage_reports_each_pattern(self):
        args = stripe_args()
        *_, coverage = harness.decode_color_stripe_frames(capture_frames(args), args)
        self.assertEqual(
            list(coverage),
            ["coarse x", "coarse y", "fine x 64", "reference contrast", "both axes"],
        )
        for mask in coverage.values():
            self.assertEqual(mask.shape, SHAPE)

    def test_vertical_coordinate_is_decoded(self):
        args = stripe_args()
        _, projector_y, mask, _ = harness.decode_color_stripe_frames(
            capture_frames(args), args
        )
        truth_y = np.broadcast_to(np.arange(SHAPE[0], dtype=np.float64)[:, None], SHAPE)
        error = np.abs(projector_y - truth_y)[mask & self._lit_mask()]
        self.assertLess(float(np.percentile(error, 95)), 3.0)


if __name__ == "__main__":
    unittest.main()


class FakeCamera:
    """A camera whose clipping falls as the exposure is stepped down."""

    def __init__(self, clip_by_exposure, supports=True):
        self.clip_by_exposure = clip_by_exposure
        self.supports = supports
        self.exposure = None
        self.tried = []
        self.settled = 0
        self.SECONDS_PER_IMAGE = 0.01

    def set_exposure(self, exposure):
        if not self.supports:
            return False
        self.tried.append(exposure)
        self.exposure = exposure
        return True

    def settle(self, frames=4, timeout=2.0):
        self.settled += 1
        return frames

    def get_frame(self):
        clipped = self.clip_by_exposure[self.exposure]
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        frame[: int(round(clipped * 10))] = 255
        return frame


def exposure_args(**overrides):
    args = stripe_args(
        exposure=None,
        no_auto_exposure=False,
        exposure_clip_target=0.02,
        exposure_candidates=[-3.0, -4.0, -5.0],
        projector_settle=0,
        camera_roi=None,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class ExposureSearchTests(unittest.TestCase):
    def setUp(self):
        self.projector = SimpleNamespace(show=lambda image: None)
        self._patch = unittest.mock.patch.object(harness, "wait_key", return_value=255)
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def test_clipped_fraction_counts_any_saturated_channel(self):
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        frame[:2, :, 2] = 255
        self.assertAlmostEqual(
            harness.clipped_fraction(frame, exposure_args()), 0.2, places=6
        )

    def test_clipped_fraction_is_measured_inside_the_roi(self):
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        frame[:5] = 255  # all of the clipping is above the ROI
        args = exposure_args(camera_roi=(0, 5, 10, 5))
        self.assertEqual(harness.clipped_fraction(frame, args), 0.0)

    def test_search_stops_at_the_brightest_acceptable_exposure(self):
        camera = FakeCamera({None: 0.40, -3.0: 0.20, -4.0: 0.01, -5.0: 0.0})
        chosen = harness.adjust_exposure_for_highlights(
            self.projector, camera, exposure_args()
        )
        self.assertEqual(chosen, -4.0)
        # It must not keep darkening once the target is met.
        self.assertEqual(camera.tried, [-3.0, -4.0])

    def test_no_change_when_nothing_clips(self):
        camera = FakeCamera({None: 0.0})
        self.assertIsNone(
            harness.adjust_exposure_for_highlights(
                self.projector, camera, exposure_args()
            )
        )
        self.assertEqual(camera.tried, [])

    def test_explicit_exposure_disables_the_search(self):
        camera = FakeCamera({None: 0.40})
        self.assertIsNone(
            harness.adjust_exposure_for_highlights(
                self.projector, camera, exposure_args(exposure=-6.0)
            )
        )
        self.assertEqual(camera.tried, [])

    def test_flag_disables_the_search(self):
        camera = FakeCamera({None: 0.40})
        self.assertIsNone(
            harness.adjust_exposure_for_highlights(
                self.projector, camera, exposure_args(no_auto_exposure=True)
            )
        )
        self.assertEqual(camera.tried, [])

    def test_driver_refusing_exposure_does_not_raise(self):
        camera = FakeCamera({None: 0.40}, supports=False)
        harness.adjust_exposure_for_highlights(
            self.projector, camera, exposure_args()
        )
        self.assertEqual(camera.tried, [])


class UnwrapChainTests(unittest.TestCase):
    """A chain tolerates coarse error that a single short period cannot.

    Reproduces what a measured face scan showed: the coarse decode was wrong by
    more than half a 128 px fringe over whole patches, so those patches came
    back one fringe out and the surface appeared duplicated.
    """

    COARSE_ERROR = 80  # px: over 128/2, under 320/2

    def frames_with_coarse_error(self, args):
        frames = {}
        for name, pattern in harness.build_color_stripe_patterns(args):
            if name == "coarse_x":
                pattern = np.roll(pattern, self.COARSE_ERROR, axis=1)
            frames[name] = render(pattern)
        return frames

    def decode(self, periods):
        args = stripe_args(color_stripe_fine_periods=periods)
        px, _, mask, _ = harness.decode_color_stripe_frames(
            self.frames_with_coarse_error(args), args
        )
        inner = np.zeros(SHAPE, dtype=bool)
        # Away from the rolled seam, the true projector column is still x.
        inner[LIT[0], 150:520] = True
        keep = mask & inner
        return (px - truth_x())[keep]

    def test_single_short_period_picks_the_wrong_fringe(self):
        error = self.decode([64])
        wrong = np.abs(np.rint(error / 64)) > 0
        self.assertGreater(float(wrong.mean()), 0.5)

    def test_chain_recovers_the_right_fringe(self):
        error = self.decode([256, 64])
        wrong = np.abs(np.rint(error / 64)) > 0
        self.assertLess(float(wrong.mean()), 0.01)
        self.assertLess(float(np.percentile(np.abs(error), 95)), 2.0)


class AmbientLightTests(unittest.TestCase):
    """Room light is not a background to subtract, it is noise to compete with.

    The decode reads only the projector's contribution, but the room's shot
    noise rides on every stripe frame. A scan taken with the ceiling lights on
    measured 140 counts of room light against 64 from the projector and came
    back with half the usable pixels and twice the roughness of the same rig
    in the dark -- with nothing in the output to say why.
    """

    def frames(self, ambient, projected):
        shape = (120, 160, 3)
        black = np.full(shape, ambient, dtype=np.float32)
        white = black.copy()
        white[30:90, 40:120, :] += projected          # the lit rectangle
        return {"white": white, "black": black}

    def test_a_dark_room_passes_quietly(self):
        share = harness.report_ambient_light(self.frames(8, 180))
        self.assertGreater(share, 0.9)

    def test_the_measured_bad_scan_is_called_out(self):
        share = harness.report_ambient_light(self.frames(140, 64))
        self.assertLess(share, 0.5)

    def test_the_share_is_of_everything_the_sensor_sees(self):
        share = harness.report_ambient_light(self.frames(100, 100))
        self.assertAlmostEqual(share, 0.5, places=2)

    def test_nothing_to_judge_without_a_lit_area(self):
        self.assertIsNone(harness.report_ambient_light(self.frames(140, 5)))

    def test_nothing_to_judge_without_reference_frames(self):
        self.assertIsNone(harness.report_ambient_light({}))


class PairedCaptureTests(unittest.TestCase):
    """Reading each channel twice, half a period apart, cancels what three steps assume.

    The numbers below are fitted from a measured face scan, on a block of the
    wall behind the subject: amplitudes 117.8 / 158.2 / 192.6, brightness
    offsets 163.3 / 130.0 / 154.8, phase steps of 126.6 and 113.7 degrees
    rather than 120, and second harmonics of 7, 23 and 22 percent of
    amplitude. The closed-form three-step solve assumes none of that, and the
    error it produced accounted for the wall's remaining ripple.
    """

    PERIOD = 128.0
    AMPLITUDE = np.array([117.8, 158.2, 192.6])
    OFFSET = np.array([163.3, 130.0, 154.8])
    STEP = np.radians(np.array([356.79, 123.41, 237.08]))
    SECOND = np.array([0.071, 0.231, 0.222])
    THIRD = np.array([0.068, 0.018, 0.019])

    def captured(self, shift=0.0, rows=8):
        """What the camera reads, with this rig's imperfections, for every phase."""
        x = np.arange(1024, dtype=np.float64)
        phase = 2 * np.pi * x / self.PERIOD + shift
        channels = []
        for index in range(3):
            angle = phase + self.STEP[index]
            channels.append(
                self.OFFSET[index]
                + self.AMPLITUDE[index] * (
                    np.cos(angle)
                    + self.SECOND[index] * np.cos(2 * angle)
                    + self.THIRD[index] * np.cos(3 * angle)
                )
            )
        frame = np.stack(channels, axis=1)[None, :, :]
        return np.repeat(frame, rows, axis=0).astype(np.float32)

    def error_of(self, coordinate):
        truth = np.mod(np.arange(1024, dtype=np.float64), self.PERIOD)
        delta = coordinate - truth[None, :]
        delta -= np.round(delta / self.PERIOD) * self.PERIOD
        return delta - np.median(delta)

    def test_one_frame_carries_the_rigs_error(self):
        coordinate, _ = decode_color_stripes(
            self.captured(), self.PERIOD, -1.0, normalize_channels=False
        )
        self.assertGreater(np.std(self.error_of(coordinate)), 3.0)

    def test_pairing_removes_most_of_it(self):
        plain = self.captured()
        twin = self.captured(shift=np.pi)
        single, _ = decode_color_stripes(
            plain, self.PERIOD, -1.0, normalize_channels=False
        )
        combined, _ = decode_color_stripes(
            paired_channel_difference(plain, twin),
            self.PERIOD, -1.0, normalize_channels=False,
        )
        self.assertLess(
            np.std(self.error_of(combined)), np.std(self.error_of(single)) / 5.0
        )

    def test_pairing_clears_the_odd_harmonics_of_the_fringe(self):
        """The first and third harmonics are what the ripple was made of."""
        combined, _ = decode_color_stripes(
            paired_channel_difference(self.captured(), self.captured(shift=np.pi)),
            self.PERIOD, -1.0, normalize_channels=False,
        )
        err = self.error_of(combined)[0]
        spectrum = np.abs(np.fft.rfft(err)) * 2 / len(err)
        cycles = len(err) / self.PERIOD        # bins per harmonic of the fringe
        for harmonic in (1, 3):
            self.assertLess(spectrum[int(harmonic * cycles)], 0.05)

    def test_the_difference_cancels_brightness_and_even_harmonics(self):
        combined = paired_channel_difference(
            self.captured(), self.captured(shift=np.pi)
        )
        flat = combined.reshape(-1, 3)
        np.testing.assert_allclose(flat.mean(axis=0), np.zeros(3), atol=1e-3)
        # all three channels end up carrying the same amount of signal
        amplitudes = np.sqrt((flat ** 2).mean(axis=0))
        self.assertLess(amplitudes.max() / amplitudes.min(), 1.01)

    def test_mismatched_twin_is_refused(self):
        with self.assertRaises(ValueError):
            paired_channel_difference(self.captured(), self.captured()[:, :10, :])


class DemosaicCrosstalkTests(unittest.TestCase):
    """A colour camera cannot sample colour as finely as it samples brightness.

    Each photosite measures one primary and the other two are interpolated
    from its neighbours. That is harmless when colour varies slowly, which is
    what every demosaic algorithm assumes -- but colour stripes put the entire
    signal in colour, and the three channels are deliberately a third of a
    fringe apart, so the assumption is false everywhere. The interpolation
    then guesses differently on even and odd columns.

    On a measured face scan this was a 3.37 px phase difference between
    neighbouring columns against 0.0006 px between neighbouring rows, which
    the stripes run along, and the strongest single period in the error was
    2.01 camera px -- the column pitch of the sensor's colour grid.
    """

    PERIOD = 48
    WIDTH = 960
    ROWS = 64
    MARGIN = 16

    def captured(self, bayer):
        """Three-step stripes in B, G, R, optionally through a colour sensor."""
        x = np.arange(self.WIDTH, dtype=np.float32)[None, :].repeat(self.ROWS, 0)
        phase = 2 * np.pi * x / self.PERIOD
        frame = np.stack(
            [127 + 100 * np.cos(phase + offset)
             for offset in (0, 2 * np.pi / 3, 4 * np.pi / 3)],
            axis=2,
        ).astype(np.float32)
        if not bayer:
            return frame
        eight = np.clip(frame, 0, 255).astype(np.uint8)
        raw = np.zeros((self.ROWS, self.WIDTH), dtype=np.uint8)
        raw[0::2, 0::2] = eight[0::2, 0::2, 0]       # blue sites
        raw[0::2, 1::2] = eight[0::2, 1::2, 1]       # green
        raw[1::2, 0::2] = eight[1::2, 0::2, 1]       # green
        raw[1::2, 1::2] = eight[1::2, 1::2, 2]       # red
        return cv2.cvtColor(raw, cv2.COLOR_BayerBG2BGR).astype(np.float32)

    def error(self, image):
        coordinate, _ = decode_color_stripes(
            image, self.PERIOD, 0.15, normalize_channels=False
        )
        truth = np.mod(np.arange(self.WIDTH, dtype=np.float64), self.PERIOD)
        delta = coordinate - truth[None, :]
        delta -= np.round(delta / self.PERIOD) * self.PERIOD
        return delta[:, self.MARGIN:-self.MARGIN]

    def test_a_colour_sensor_wrecks_the_decode(self):
        clean = np.std(self.error(self.captured(bayer=False)))
        through_sensor = np.std(self.error(self.captured(bayer=True)))
        self.assertLess(clean, 0.01)
        self.assertGreater(through_sensor, 5.0)

    def test_the_damage_is_along_columns_not_rows(self):
        err = self.error(self.captured(bayer=True))
        columns = np.arange(err.shape[1])
        rows = np.arange(err.shape[0])
        by_column = abs(
            err[:, columns % 2 == 0].mean() - err[:, columns % 2 == 1].mean()
        )
        by_row = abs(err[rows % 2 == 0].mean() - err[rows % 2 == 1].mean())
        self.assertGreater(by_column, 0.5)
        self.assertLess(by_row, by_column / 5.0)

    def test_channel_blur_removes_the_column_alternation(self):
        """The signature the fix targets: error that flips sign each column.

        A full Bayer round-trip is not used here. Its damage is far larger
        than this camera's and neither correction touches it, so it would
        test a sensor nobody is using; this camera demosaics and sharpens
        inside itself and sends the result as JPEG. What survives to the
        decode is the alternation measured above, which is what is injected.
        """
        clean = self.captured(bayer=False)
        alternating = clean.copy()
        # Red and blue are interpolated where green is measured, and the
        # other way round, so the alternation differs per channel. A term
        # common to all three would cancel in the three-step solve.
        alternating[:, 0::2, 0] += 6.0
        alternating[:, 1::2, 0] -= 6.0
        alternating[:, 0::2, 2] -= 6.0
        alternating[:, 1::2, 2] += 6.0

        before = np.std(self.error(alternating))
        after = np.std(self.error(harness.debayer_blur(alternating, 1.5)))

        self.assertGreater(before, 0.3)
        self.assertLess(after, before / 5.0)

    def test_blur_does_not_shift_a_clean_decode(self):
        """A symmetric blur costs amplitude, but it must not move the phase."""
        clean = self.captured(bayer=False)
        plain = self.error(clean).mean()
        blurred = self.error(harness.debayer_blur(clean, 1.5)).mean()
        self.assertAlmostEqual(blurred, plain, places=3)

    def test_blur_of_zero_is_the_identity(self):
        frame = self.captured(bayer=False)
        self.assertIs(harness.debayer_blur(frame, 0.0), frame)


class PhaseNonlinearityTests(unittest.TestCase):
    """Projector gamma leaves a phase error that repeats inside every fringe."""

    PERIOD = 64

    def decoded(self, gamma, width=4096, rows=40):
        """Wrapped coordinates a gamma-bent projector would yield over many fringes.

        Rows are offset by a fraction of a pixel so the fringe is sampled at
        many phases rather than the same handful, as a real surface would be.
        """
        true_x = (np.arange(width, dtype=np.float64)[None, :]
                  + np.arange(rows, dtype=np.float64)[:, None] * 0.37)
        phase = 2 * np.pi * true_x / self.PERIOD
        samples = [
            (0.5 + 0.5 * np.cos(phase + offset)) ** gamma
            for offset in (0, 2 * np.pi / 3, 4 * np.pi / 3)
        ]
        first, second, third = samples
        numerator = np.sqrt(3.0) * (third - second)
        denominator = 2.0 * first - second - third
        decoded = np.mod(np.arctan2(numerator, denominator), 2 * np.pi)
        return decoded / (2 * np.pi) * self.PERIOD, true_x

    def error_of(self, decoded, truth):
        wrapped = np.mod(truth, self.PERIOD)
        delta = decoded - wrapped
        delta -= np.round(delta / self.PERIOD) * self.PERIOD
        return delta

    def test_gamma_error_repeats_three_times_per_fringe(self):
        decoded, truth = self.decoded(2.2)
        err = self.error_of(decoded, truth)[0]
        err = err - err.mean()
        spectrum = np.abs(np.fft.rfft(err - err.mean()))
        cycles = len(err) / self.PERIOD
        self.assertEqual(int(np.argmax(spectrum) / cycles), 3)

    def test_correction_shrinks_the_gamma_error(self):
        decoded, truth = self.decoded(2.2)
        valid = np.ones_like(decoded, dtype=bool)
        before = np.abs(self.error_of(decoded, truth)).max()
        fixed = phase_shifting.correct_phase_nonlinearity(
            decoded, self.PERIOD, valid, harmonics=8
        )
        after = np.abs(self.error_of(fixed, truth)).max()
        self.assertGreater(before, 0.3)
        self.assertLess(after, before / 3)

    def test_linear_projector_is_left_alone(self):
        decoded, truth = self.decoded(1.0)
        valid = np.ones_like(decoded, dtype=bool)
        fixed = phase_shifting.correct_phase_nonlinearity(
            decoded, self.PERIOD, valid, harmonics=8
        )
        self.assertLess(float(np.abs(fixed - decoded).max()), 0.05)

    def test_too_few_fringes_leaves_the_coordinate_untouched(self):
        """Below the span limit the histogram describes the scene, not the rig."""
        decoded, _ = self.decoded(2.2, width=4096)
        # An interior slice, so the ends do not add spurious wraps.
        narrow = decoded[:, 10 : 10 + int(self.PERIOD * 1.5)]
        valid = np.ones_like(narrow, dtype=bool)
        fixed = phase_shifting.correct_phase_nonlinearity(
            narrow, self.PERIOD, valid, harmonics=8, minimum_cycles=2.0
        )
        np.testing.assert_array_equal(fixed, narrow)

    def test_zero_harmonics_disables_it(self):
        decoded, _ = self.decoded(2.2)
        valid = np.ones_like(decoded, dtype=bool)
        fixed = phase_shifting.correct_phase_nonlinearity(
            decoded, self.PERIOD, valid, harmonics=0
        )
        np.testing.assert_array_equal(fixed, decoded)
