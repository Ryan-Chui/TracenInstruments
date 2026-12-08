"""Tests for the fringe-locked correction measured against a flat surface."""

import unittest
from types import SimpleNamespace

import numpy as np

import structured_light_harness as harness


def scene(subject_depth=1.25, background_depth=2.4, subject_share=0.4,
          count=30000, seed=0):
    """Depths for a subject in front of a background, as the scans look."""
    rng = np.random.default_rng(seed)
    near = int(count * subject_share)
    subject = subject_depth + rng.normal(0.0, 0.04, near)
    background = background_depth + rng.normal(0.0, 0.12, count - near)
    return np.concatenate([subject, background])


def flat_scene(rows=240, columns=400, period=128.0, tilt=0.0006, curve=None,
               subject=True, seed=0):
    """A plane filling the frame, optionally with a subject blob in front.

    Returns the camera pixels, the projector columns and the triangulated
    points, with ``curve`` injected into the projector columns as an error
    that repeats with the fringe.
    """
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:rows, 0:columns]
    ys = ys.ravel() * 3.0
    xs = xs.ravel() * 3.2
    # A plane in depth, and a projector column that varies smoothly over it.
    depth = 2.4 + tilt * (xs - 640.0) + 0.0002 * (ys - 360.0)
    column = 200.0 + 0.55 * xs + 0.02 * ys
    if subject:
        # Big enough to clear the share of the frame the foreground anchor
        # needs before it will call a peak the subject.
        blob = ((xs - 640.0) ** 2 / 280.0 ** 2 + (ys - 360.0) ** 2 / 180.0 ** 2) < 1.0
        depth = np.where(blob, 1.25 + 0.0004 * (xs - 640.0), depth)
        column = np.where(blob, column - 300.0, column)
    depth = depth + rng.normal(0.0, 0.0015, len(depth))
    if curve is not None:
        bins = len(curve)
        centres = np.arange(bins) + 0.5
        column = column + np.interp(
            np.mod(column, period) / period * bins,
            np.r_[centres - bins, centres, centres + bins],
            np.r_[curve, curve, curve],
        )
    cam = np.column_stack([xs, ys]).astype(np.float32)
    points = np.vstack([xs * depth / 700.0, ys * depth / 700.0, depth])
    proj = np.column_stack([column, np.full_like(column, 360.0)]).astype(np.float32)
    return cam, proj, points


class BehindTheSubjectTests(unittest.TestCase):
    def test_cuts_between_the_subject_and_the_background(self):
        depths = scene()
        usable = np.ones(len(depths), dtype=bool)

        keep = harness._behind_the_subject(depths, usable)

        self.assertIsNotNone(keep)
        self.assertTrue((depths[keep] > 1.5).all())
        # The whole background survives the cut, not just part of it.
        self.assertGreater(keep.sum(), 0.95 * (depths > 1.8).sum())

    def test_keeps_the_background_even_when_the_subject_is_the_larger_surface(self):
        # The median then sits on the subject, so it cannot be the far anchor.
        depths = scene(subject_share=0.7)
        self.assertLess(np.median(depths), 1.5)

        keep = harness._behind_the_subject(depths, np.ones(len(depths), bool))

        self.assertIsNotNone(keep)
        self.assertTrue((depths[keep] > 1.5).all())

    def test_declines_a_scene_with_only_one_surface(self):
        rng = np.random.default_rng(1)
        depths = 2.0 + rng.normal(0.0, 0.05, 20000)

        self.assertIsNone(
            harness._behind_the_subject(depths, np.ones(len(depths), bool))
        )

    def test_declines_a_subject_touching_the_background(self):
        rng = np.random.default_rng(2)
        depths = np.concatenate(
            [1.90 + rng.normal(0.0, 0.05, 8000),
             2.05 + rng.normal(0.0, 0.05, 12000)]
        )

        self.assertIsNone(
            harness._behind_the_subject(depths, np.ones(len(depths), bool))
        )

    def test_declines_too_few_points_to_build_a_histogram(self):
        depths = scene(count=500)

        self.assertIsNone(
            harness._behind_the_subject(depths, np.ones(len(depths), bool))
        )

    def test_respects_the_usable_mask(self):
        depths = scene()
        usable = np.ones(len(depths), dtype=bool)
        usable[: len(depths) // 3] = False

        keep = harness._behind_the_subject(depths, usable)

        self.assertIsNotNone(keep)
        self.assertFalse(keep[: len(depths) // 3].any())


class DominantPlaneTests(unittest.TestCase):
    def test_leaves_the_subject_out_of_the_plane(self):
        # The bug this guards: a fit started on everything settles into a
        # compromise between the subject and the background and keeps both.
        cam, proj, points = flat_scene()
        usable = np.isfinite(points[2])

        plane = harness._dominant_plane(points, usable)

        self.assertIsNotNone(plane)
        self.assertEqual(int((points[2][plane] < 1.5).sum()), 0)
        self.assertGreater(plane.sum(), 0.8 * (points[2] > 1.5).sum())

    def test_declines_when_there_is_no_surface_behind_the_subject(self):
        rng = np.random.default_rng(3)
        points = np.vstack([
            rng.normal(0.0, 0.2, 20000),
            rng.normal(0.0, 0.2, 20000),
            1.3 + rng.normal(0.0, 0.03, 20000),
        ])

        self.assertIsNone(
            harness._dominant_plane(points, np.isfinite(points[2]))
        )


class FringeLockedCurveTests(unittest.TestCase):
    def test_recovers_an_injected_curve(self):
        bins = 36
        wanted = 0.9 * np.sin(2 * np.pi * np.arange(bins) / bins * 3.0)
        cam, proj, points = flat_scene(curve=wanted, subject=False)
        plane = np.isfinite(points[2])

        found = harness._fringe_locked_curve(
            proj[:, 0].astype(np.float64), cam, plane, 128.0
        )

        self.assertIsNotNone(found)
        self.assertGreater(np.corrcoef(found, wanted)[0, 1], 0.95)
        self.assertAlmostEqual(found.std(), wanted.std(), delta=0.15)

    def test_reports_nothing_on_a_surface_too_small_to_fill_the_bins(self):
        cam, proj, points = flat_scene(rows=8, columns=8, subject=False)
        plane = np.isfinite(points[2])

        self.assertIsNone(
            harness._fringe_locked_curve(
                proj[:, 0].astype(np.float64), cam, plane, 128.0
            )
        )


class FlatSurfaceCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            color_stripe_flat_reference=True, min_depth=0.2, max_depth=4.0
        )

    def test_removes_a_fringe_locked_error_from_a_plane(self):
        bins = 36
        wanted = 0.8 * np.sin(2 * np.pi * np.arange(bins) / bins * 3.0)
        cam, proj, points = flat_scene(curve=wanted)

        fixed = harness.correct_against_flat_surface(
            points, cam, proj, [320, 128], self.args
        )

        plane = harness._dominant_plane(points, np.isfinite(points[2]))
        before = harness._fringe_locked_curve(
            proj[:, 0].astype(np.float64), cam, plane, 128.0
        )
        after = harness._fringe_locked_curve(
            fixed[:, 0].astype(np.float64), cam, plane, 128.0
        )
        self.assertLess(after.std(), 0.25 * before.std())

    def test_moves_the_subject_by_no_more_than_the_measured_error(self):
        bins = 36
        wanted = 0.8 * np.sin(2 * np.pi * np.arange(bins) / bins * 3.0)
        cam, proj, points = flat_scene(curve=wanted)
        subject = points[2] < 1.5
        self.assertGreater(subject.sum(), 1000)

        fixed = harness.correct_against_flat_surface(
            points, cam, proj, [320, 128], self.args
        )

        shift = np.abs(fixed[subject, 0] - proj[subject, 0])
        self.assertLessEqual(shift.max(), 1.05 * np.abs(wanted).max())

    def test_leaves_the_coordinates_alone_when_switched_off(self):
        cam, proj, points = flat_scene(curve=np.full(36, 0.5))
        self.args.color_stripe_flat_reference = False

        fixed = harness.correct_against_flat_surface(
            points, cam, proj, [320, 128], self.args
        )

        np.testing.assert_array_equal(fixed, proj)

    def test_leaves_the_coordinates_alone_without_a_flat_surface(self):
        rng = np.random.default_rng(4)
        count = 20000
        points = np.vstack([
            rng.normal(0.0, 0.2, count),
            rng.normal(0.0, 0.2, count),
            1.3 + rng.normal(0.0, 0.03, count),
        ])
        cam = (rng.random((count, 2)) * [1280, 720]).astype(np.float32)
        proj = np.column_stack(
            [rng.random(count) * 1280, rng.random(count) * 720]
        ).astype(np.float32)

        fixed = harness.correct_against_flat_surface(
            points, cam, proj, [320, 128], self.args
        )

        np.testing.assert_array_equal(fixed, proj)

    def test_leaves_the_coordinates_alone_when_the_surface_spans_few_fringes(self):
        cam, proj, points = flat_scene()
        narrow = proj.copy()
        # Squeeze every column into a little over one period.
        narrow[:, 0] = 200.0 + (proj[:, 0] - proj[:, 0].min()) * (
            150.0 / (proj[:, 0].max() - proj[:, 0].min())
        )

        fixed = harness.correct_against_flat_surface(
            points, cam, narrow, [320, 128], self.args
        )

        np.testing.assert_array_equal(fixed, narrow)

    def test_refuses_a_curve_too_large_to_be_phase_error(self):
        bins = 36
        huge = 40.0 * np.sin(2 * np.pi * np.arange(bins) / bins)
        cam, proj, points = flat_scene(curve=huge)

        fixed = harness.correct_against_flat_surface(
            points, cam, proj, [320, 128], self.args
        )

        np.testing.assert_array_equal(fixed, proj)

    def test_leaves_the_coordinates_alone_without_a_fine_period(self):
        cam, proj, points = flat_scene(curve=np.full(36, 0.5))

        fixed = harness.correct_against_flat_surface(
            points, cam, proj, [], self.args
        )

        np.testing.assert_array_equal(fixed, proj)


if __name__ == "__main__":
    unittest.main()
