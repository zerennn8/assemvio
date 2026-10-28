"""Change gate: D_t = mean |I_t - I_ref| > tau. Only changed frames go to the (paid, slow) model API."""
import numpy as np
import cv2


class ChangeGate:
    def __init__(self, tau=4.0):
        self.tau, self.ref = tau, None

    def changed(self, frame):
        gray = (frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)).astype(np.float32)
        if self.ref is None or float(np.abs(gray - self.ref).mean()) > self.tau:
            self.ref = gray   # compare against the last frame we sent, so slow drift still adds up
            return True
        return False
