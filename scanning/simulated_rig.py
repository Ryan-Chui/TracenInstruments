"""Simulated projector and camera for running the scan code without the rig.

The scene is a flat wall facing the camera at a fixed distance. Whatever the
projector shows lands on that wall, and the camera sees it through the saved
calibration, lens distortion included: every camera pixel looks up the
projector pixel that lights the same point of the wall. A scan of it should
come back as a plane at that distance, so this checks that capture, decoding,
triangulation, and everything after them run and agree with the calibration.
It says nothing about how accurate the real rig is.

    python structured_light_harness.py --hardware --simulate \
        --algorithm color_stripes --auto-capture --no-preview
"""

import time

import cv2
import numpy as np


class SimulatedProjector:
    """Remembers the image it was asked to show."""

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.image = np.zeros((height, width, 3), dtype=np.uint8)

    def show(self, image):
        image = np.asarray(image, dtype=np.uint8)
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        self.image = image.copy()

    def close(self):
        pass


class SimulatedCamera:
    """Sees the projector's current image on the wall, plus a little noise."""

    def __init__(self, projector, wall_map, fps=20, ambient=20, noise=2.0, seed=0):
        self.projector = projector
        self.map_x, self.map_y = wall_map
        self.period = 1.0 / fps
        self.ambient = ambient
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.last = 0.0

    def get_frame(self):
        """A new frame at the camera's frame rate, else None (like Camera.get_frame)."""
        now = time.monotonic()
        if now - self.last < self.period:
            return None
        self.last = now
        frame = cv2.remap(
            self.projector.image,
            self.map_x,
            self.map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        ).astype(np.float32)
        frame = frame * (255 - self.ambient) / 255 + self.ambient
        frame += self.rng.normal(0, self.noise, frame.shape)
        return frame.clip(0, 255).astype(np.uint8)

    def stop_cam(self, preserve_projector=False):
        pass


def wall_map(calibration, cam_size, proj_size, proj_calib_size, distance):
    """For every camera pixel, the projector pixel lighting the same point of a
    wall at z = distance (meters, camera frame): (map_x, map_y) for cv2.remap.
    Uses the same lens models as scanner.triangulation.Triangulate."""
    cam_mtx = np.asarray(calibration["cam_mtx"], dtype=np.float64)
    cam_dist = np.asarray(calibration["cam_dist"], dtype=np.float64)
    proj_mtx = np.asarray(calibration["proj_mtx"], dtype=np.float64).copy()
    proj_dist = np.asarray(calibration["proj_dist"], dtype=np.float64)
    sx = proj_size[0] / proj_calib_size[0] # same rescaling as Triangulate
    sy = proj_size[1] / proj_calib_size[1]
    proj_mtx[0, 0] *= sx
    proj_mtx[1, 1] *= sy
    proj_mtx[0, 2] = (proj_mtx[0, 2] + 0.5) * sx - 0.5
    proj_mtx[1, 2] = (proj_mtx[1, 2] + 0.5) * sy - 0.5

    width, height = cam_size
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    pixels = np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2)
    rays = cv2.undistortPoints(pixels, cam_mtx, cam_dist).reshape(-1, 2)
    wall = np.column_stack([rays * distance, np.full(len(rays), distance)]) # camera frame
    rvec, _ = cv2.Rodrigues(np.asarray(calibration["proj_R"], dtype=np.float64))
    tvec = np.asarray(calibration["proj_T"], dtype=np.float64).reshape(3, 1)
    proj_pixels, _ = cv2.projectPoints(wall.reshape(-1, 1, 3), rvec, tvec, proj_mtx, proj_dist)
    proj_pixels = proj_pixels.reshape(height, width, 2).astype(np.float32)
    return proj_pixels[:, :, 0], proj_pixels[:, :, 1]


def create_simulated_devices(args, calibration):
    """(projector, camera) stand-ins with the same methods the harness uses."""
    projector = SimulatedProjector(args.projector_width, args.projector_height)
    maps = wall_map(
        calibration,
        (args.width, args.height),
        (args.projector_width, args.projector_height),
        (args.projector_calibration_width, args.projector_calibration_height),
        args.simulate_distance,
    )
    camera = SimulatedCamera(projector, maps, fps=args.fps)
    print(f"Simulated rig: a flat wall {args.simulate_distance:.2f} m from the camera.")
    return projector, camera
