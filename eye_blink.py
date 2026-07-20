import numpy as np

class EyeBlinkDetector:
    """
    Detects eye blinks using Eye Aspect Ratio (EAR) from MediaPipe face mesh landmarks.
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    A blink is registered when EAR drops below threshold for at least consec_frames.
    """

    # MediaPipe face-mesh landmark indices for EAR calculation
    RIGHT_EYE = [33, 160, 158, 133, 153, 144]
    LEFT_EYE  = [362, 385, 387, 263, 373, 380]

    def __init__(self, ear_threshold=0.22, consec_frames=2):
        self.ear_threshold  = ear_threshold
        self.consec_frames  = consec_frames
        self.frame_counter  = 0   # consecutive frames with low EAR
        self.blink_count    = 0

    def _ear(self, landmarks, indices, iw, ih):
        pts = [
            (landmarks.landmark[i].x * iw,
             landmarks.landmark[i].y * ih)
            for i in indices
        ]
        A = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
        B = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
        C = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
        return (A + B) / (2.0 * C) if C > 0 else 0.0

    def process(self, landmarks, iw, ih):
        """Returns the cumulative blink count for this session."""
        right_ear = self._ear(landmarks, self.RIGHT_EYE, iw, ih)
        left_ear  = self._ear(landmarks, self.LEFT_EYE,  iw, ih)
        ear = (right_ear + left_ear) / 2.0

        if ear < self.ear_threshold:
            self.frame_counter += 1
        else:
            if self.frame_counter >= self.consec_frames:
                self.blink_count += 1
            self.frame_counter = 0

        return self.blink_count

    def reset(self):
        self.frame_counter = 0
        self.blink_count   = 0
