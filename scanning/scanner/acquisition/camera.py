import os
import sys
from threading import Thread
import time
import cv2
import numpy as np

class Camera(object):
    def __init__(
        self,
        src=0,
        width=1920,
        height=1080,
        fps=30,
        exposure=None,
        preview_file=None,
        preview_roi=None,
    ):
        # Pick the capture backend for this OS (DirectShow only exists on Windows)
        if sys.platform == 'darwin':
            backend = cv2.CAP_AVFOUNDATION
        elif sys.platform.startswith('win'):
            backend = cv2.CAP_DSHOW
        else:
            backend = cv2.CAP_ANY
        self.capture = cv2.VideoCapture(src, backend)
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open camera {src}. Check the camera index and the app's camera permission.")
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.capture.set(cv2.CAP_PROP_FPS, fps)
        if exposure is None and sys.platform.startswith('win'):
            # DirectShow keeps manual exposure state across VideoCapture handles.
            self.capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
        elif exposure is not None:
            # DirectShow uses 0.25 for manual exposure and 0.75 for automatic.
            self.capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            self.capture.set(cv2.CAP_PROP_EXPOSURE, exposure)
        self.exposure = exposure

        # Set FPS wait time
        self.fps = fps
        self.SECONDS_PER_IMAGE = 1/fps
        self.WAIT_MS = int(self.SECONDS_PER_IMAGE * 1000)
        self.preview_file = os.fspath(preview_file) if preview_file else None
        self.preview_roi = tuple(preview_roi) if preview_roi is not None else None
        self.preview_temp_file = (
            self.preview_file + ".tmp" if self.preview_file else None
        )
        self.preview_frame_count = 0
        self.preview_error = None
        self.preview_interval = max(1, int(fps / 10))
        
        # Start frame retrieval thread
        self.thread_active = True
        self.thread = Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()

        # Set Intrinsics parameters
        self.mtx = None
        self.dist = None

        self.isNewFrame = False

    def set_exposure(self, exposure):
        """Switch to manual exposure at ``exposure``, discarding stale frames.

        DirectShow applies the change a frame or two later, so the caller must
        not read the very next frame and assume it reflects the new setting;
        :meth:`settle` waits that out.
        """
        self.capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        applied = self.capture.set(cv2.CAP_PROP_EXPOSURE, exposure)
        self.exposure = exposure
        return bool(applied)

    def settle(self, frames=4, timeout=2.0):
        """Drop ``frames`` fresh frames so a new camera setting has taken hold."""
        deadline = time.monotonic() + timeout
        seen = 0
        while seen < frames and time.monotonic() < deadline:
            if self.get_frame() is not None:
                seen += 1
            else:
                time.sleep(self.SECONDS_PER_IMAGE / 4)
        return seen

    def update(self):
        """
        Update current frame  
        """
        while self.thread_active:
            frame_started = time.monotonic()
            if self.capture.isOpened():
                (self.status, self.frame) = self.capture.read()
                self.isNewFrame = True
                if self.preview_file and self.status and self.frame is not None:
                    self.preview_frame_count += 1
                    if self.preview_frame_count % self.preview_interval == 0:
                        self._write_preview_frame(self.frame)
            remaining = self.SECONDS_PER_IMAGE - (
                time.monotonic() - frame_started
            )
            if remaining > 0:
                time.sleep(remaining)

    def _write_preview_frame(self, frame):
        try:
            preview_frame = frame
            if self.preview_roi is not None:
                x, y, width, height = self.preview_roi
                preview_frame = frame[y : y + height, x : x + width]
                if preview_frame.size == 0:
                    raise ValueError("The scanner preview ROI is outside the camera frame.")
            encoded, image = cv2.imencode(
                ".jpg",
                cv2.flip(preview_frame, 1),
                [int(cv2.IMWRITE_JPEG_QUALITY), 75],
            )
            if not encoded:
                return
            with open(self.preview_temp_file, "wb") as preview:
                preview.write(image.tobytes())
            os.replace(self.preview_temp_file, self.preview_file)
        except (OSError, ValueError, cv2.error) as error:
            if self.preview_error is None:
                self.preview_error = error
    
    def get_frame(self):
        """
        Returns the current frame
        """
        if self.isNewFrame:
            self.isNewFrame = False
            return self.frame
        return None

    def show_frame(self):
        """
        Shows the current frame
        """
        cv2.imshow('frame', self.frame)

    def remove_dist(self, frame):
        """
        Removes distortion from a frame

        Parameters:
        ----------
        frame : np.array
            The frame to remove distortion from.
        
        Returns:
        -------
        dst : np.array
            The frame without distortion.
        """
        if self.mtx is None or self.dist is None:
            return frame
        else:
            h, w = frame.shape[:2]
            newcameramtx, roi = cv2.getOptimalNewCameraMatrix(self.mtx, self.dist, (w,h), 1, (w,h))
            dst = cv2.undistort(frame, self.mtx, self.dist, None, newcameramtx)
            # crop the image
            x, y, w, h = roi
            dst = dst[y:y+h, x:x+w]
            return dst
    
    def stop_cam(self, preserve_projector=False):
        """
        Stops the camera
        """
        self.thread_active = False
        self.capture.release()
        thread = getattr(self, "thread", None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=1)
        preview_error = getattr(self, "preview_error", None)
        if preview_error is not None:
            print(f"Scanner camera preview could not be updated: {preview_error}")
        if preserve_projector:
            try:
                cv2.destroyWindow("Camera")
            except cv2.error:
                pass
        else:
            cv2.destroyAllWindows()