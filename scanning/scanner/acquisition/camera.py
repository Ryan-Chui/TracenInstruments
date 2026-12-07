import os
import sys
from threading import Thread
import time
import cv2
import numpy as np

class Camera(object):
    def __init__(self, src=0, width=1920, height=1080, fps=30, exposure=None):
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
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.capture.set(cv2.CAP_PROP_FPS, fps)
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
        if exposure is not None:
            # DirectShow uses 0.25 for manual exposure and 0.75 for automatic.
            self.capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            self.capture.set(cv2.CAP_PROP_EXPOSURE, exposure)
       
        # Set FPS wait time
        self.fps = fps
        self.SECONDS_PER_IMAGE = 1/fps
        self.WAIT_MS = int(self.SECONDS_PER_IMAGE * 1000)
        
        # Start frame retrieval thread
        self.thread_active = True
        self.thread = Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()

        # Set Intrinsics parameters
        self.mtx = None
        self.dist = None

        self.isNewFrame = False

    def update(self):
        """
        Update current frame  
        """
        while self.thread_active:
            if self.capture.isOpened():
                (self.status, self.frame) = self.capture.read()
                self.isNewFrame = True
            time.sleep(self.SECONDS_PER_IMAGE)
    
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
        if preserve_projector:
            try:
                cv2.destroyWindow("Camera")
            except cv2.error:
                pass
        else:
            cv2.destroyAllWindows()