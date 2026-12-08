"""Re-scanning an enrolled face must do what a first enrollment does.

Both are the same user action with the same requirements -- the same scan
area detection, the same wait for the person to be in position, the same
number of captures, the same live feed and progress -- and the only thing
that should differ is that one replaces a template and the other creates
one. These tests fail if the two ever drift apart.
"""

import re
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

import app as dashboard_app
import capture
import database
import recognition

PAGE = Path(__file__).resolve().parent.parent / "public" / "users.html"

# The steps that make up the enrollment experience, in the order they run.
UI_STEPS = (
    "await prepareRoiForEnrollment()",
    "await awaitAlignment(",
    "showScanFeed(",
    "trackScanProgress(",
)


def a_cloud(count=5000, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.05, (count, 3)) + [0.0, 0.0, 0.6]


def a_template(fill=0.1, dim=512):
    template = np.full(dim, fill, np.float32)
    return template / np.linalg.norm(template)


def function_body(source, name):
    """The text of ``async function name(...) { ... }``, by matching braces."""
    start = source.index(f"async function {name}(")
    opening = source.index("{", start)
    depth = 0
    for index in range(opening, len(source)):
        if source[index] == "{":
            depth += 1
        elif source[index] == "}":
            depth -= 1
            if depth == 0:
                return source[opening:index + 1]
    raise AssertionError(f"{name} is not closed")


class PageParityTests(unittest.TestCase):
    """One handler serves both buttons, so neither can lose a step."""

    def setUp(self):
        self.page = PAGE.read_text(encoding="utf-8")

    def test_both_buttons_run_the_same_handler(self):
        # The label changes with the person's state; the handler does not.
        self.assertIn('u.enrolled ? "Re-scan face" : "Scan face"', self.page)
        bindings = re.findall(r"enroll\.addEventListener\(\s*\"click\",([^;]+)\);", self.page)
        self.assertEqual(len(bindings), 1, "the row button should bind once")
        self.assertIn("enrollUser(u, enroll)", bindings[0])
        self.assertNotIn("u.enrolled ?", bindings[0])

    def test_the_row_handler_runs_every_step_of_the_enrollment_flow(self):
        body = function_body(self.page, "enrollUser")
        for step in UI_STEPS:
            self.assertIn(step, body, f"re-scanning skips {step}")

    def test_the_steps_run_in_the_same_order_as_adding_someone(self):
        row = function_body(self.page, "enrollUser")
        positions = [row.index(step) for step in UI_STEPS]
        self.assertEqual(positions, sorted(positions))


class RescanPipelineTests(unittest.TestCase):
    def setUp(self):
        capture.configure("color_stripes", camera=0)
        capture.end_capture_batch()
        self.addCleanup(capture.end_capture_batch)
        self.client = dashboard_app.app.test_client()
        if not dashboard_app.app.secret_key:
            dashboard_app.app.secret_key = "test-only"
            self.addCleanup(setattr, dashboard_app.app, "secret_key", None)
        with self.client.session_transaction() as browser_session:
            browser_session["is_admin"] = True
        self.align()
        self.addCleanup(self.unalign)

    def tearDown(self):
        capture.set_camera_roi(None)

    def align(self):
        import time
        with dashboard_app.feed_lock:
            dashboard_app.feed_state["aligned_at"] = time.time()

    def unalign(self):
        with dashboard_app.feed_lock:
            dashboard_app.feed_state["aligned_at"] = 0.0

    def an_enrolled_user(self):
        user_id = database.add_user("Already Enrolled", "tester")
        self.addCleanup(database.delete_user, user_id)
        database.set_template(user_id, a_template(), "test-model", 5)
        self.assertTrue(database.get_user(user_id)["enrolled"])
        return user_id

    def rig(self, stack, scans=5):
        stack.enter_context(patch.object(dashboard_app, "stop_camera_feed"))
        stack.enter_context(patch.object(capture, "release_projector_blank"))
        stack.enter_context(
            patch.object(capture, "detect_roi", return_value=(10, 20, 300, 200))
        )
        stack.enter_context(
            patch.object(recognition, "enroll_scan_count", return_value=scans)
        )
        return stack.enter_context(
            patch.object(capture, "capture_cloud", return_value=a_cloud())
        )

    def test_a_rescan_takes_as_many_scans_as_a_first_enrollment(self):
        enrolled = self.an_enrolled_user()
        fresh = database.add_user("Never Enrolled", "tester")
        self.addCleanup(database.delete_user, fresh)

        with ExitStack() as stack:
            captured = self.rig(stack)
            stack.enter_context(patch.object(recognition, "enroll", return_value=5))
            self.client.post(f"/api/users/{fresh}/enroll")
            first = captured.call_count
            captured.reset_mock()
            self.align()
            self.client.post(f"/api/users/{enrolled}/enroll")
            again = captured.call_count

        self.assertEqual(first, 5)
        self.assertEqual(again, first)

    def test_a_rescan_waits_for_an_aligned_face(self):
        enrolled = self.an_enrolled_user()
        self.unalign()

        with ExitStack() as stack:
            captured = self.rig(stack)
            stack.enter_context(patch.object(recognition, "enroll", return_value=5))
            response = self.client.post(f"/api/users/{enrolled}/enroll")

        self.assertEqual(response.status_code, 503)
        self.assertIn("aligned face", response.get_json()["error"])
        captured.assert_not_called()

    def test_a_rescan_reports_progress_the_same_way(self):
        enrolled = self.an_enrolled_user()
        seen = []

        with ExitStack() as stack:
            self.rig(stack, scans=4)
            stack.enter_context(patch.object(recognition, "enroll", return_value=4))
            real = capture.record_capture_done

            def watch():
                real()
                seen.append(capture.capture_batch())

            stack.enter_context(patch.object(capture, "record_capture_done", watch))
            self.client.post(f"/api/users/{enrolled}/enroll")

        self.assertEqual([b["done"] for b in seen], [1, 2, 3, 4])
        self.assertTrue(all(b["total"] == 4 for b in seen))
        self.assertFalse(capture.capture_batch()["active"])

    def test_a_rescan_turns_away_while_the_scanner_is_busy(self):
        enrolled = self.an_enrolled_user()
        self.assertTrue(dashboard_app.scan_lock.acquire(blocking=False))
        try:
            response = self.client.post(f"/api/users/{enrolled}/enroll")
        finally:
            dashboard_app.scan_lock.release()

        self.assertEqual(response.status_code, 409)


class RescanTemplateTests(unittest.TestCase):
    """A re-scan replaces the old template; a failed one leaves it alone."""

    def setUp(self):
        self.user_id = database.add_user("Template Owner", "tester")
        self.addCleanup(database.delete_user, self.user_id)

    def test_a_rescan_replaces_the_template_and_its_scans(self):
        database.save_enrollment(
            self.user_id, a_template(0.1), "test-model", 2, [a_cloud(10), a_cloud(10, 1)]
        )
        database.save_enrollment(
            self.user_id, a_template(0.9), "test-model", 3,
            [a_cloud(10, 2), a_cloud(10, 3), a_cloud(10, 4)],
        )

        user = database.get_user(self.user_id)
        self.assertEqual(user["n_scans"], 3)
        self.assertEqual(len(database.enrollment_clouds(self.user_id)), 3)
        stored = dict(
            (uid, t) for uid, t, _ in database.templates("test-model")
        )[self.user_id]
        np.testing.assert_allclose(stored, a_template(0.9), rtol=1e-6)

    def test_a_rescan_that_cannot_make_a_template_keeps_the_old_one(self):
        database.save_enrollment(
            self.user_id, a_template(0.1), "test-model", 2, [a_cloud(10), a_cloud(10, 1)]
        )
        before = database.get_user(self.user_id)

        with patch.object(
            recognition, "_make_template",
            side_effect=recognition.EnrollmentError("too few points"),
        ), patch.object(recognition, "load"):
            with self.assertRaises(recognition.EnrollmentError):
                recognition.enroll(self.user_id, "Template Owner", [a_cloud(10)])

        after = database.get_user(self.user_id)
        self.assertEqual(after["n_scans"], before["n_scans"])
        self.assertTrue(after["enrolled"])
        self.assertEqual(len(database.enrollment_clouds(self.user_id)), 2)


if __name__ == "__main__":
    unittest.main()
