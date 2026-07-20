import cv2
import time
import threading
from camera import Camera
from face_detector import FaceDetector
from face_landmarks import FaceLandmarks
from emotion import EmotionDetector
from rppg import rPPG_POS
from heart_rate import HeartRateCalculator
from hrv import HRVCalculator
from stress import StressDetector
from eye_blink import EyeBlinkDetector

class StressPipeline:
    def __init__(self):
        self.cam = Camera(0)
        self.face_detector = FaceDetector()
        self.face_landmarks = FaceLandmarks()
        self.emotion_detector = EmotionDetector()
        self.rppg = rPPG_POS(window_length=48)
        self.hr_calc = HeartRateCalculator(fps=30)
        self.hrv_calc = HRVCalculator(fps=30)
        self.stress_detector = StressDetector()
        self.blink_detector = EyeBlinkDetector()

        self.current_frame = None
        self.start_time = time.time()   # session timer origin

        self.metrics = {
            "emotion": "Analyzing...",
            "bpm": "--",
            "hrv": "--",
            "stress": "Calculating...",
            "stress_score": None,
            "blinks": 0,
            "elapsed": 0,
            "fps": 0
        }

        self.running = False
        self.thread = None

    # ------------------------------------------------------------------ #
    #  Lifecycle                                                           #
    # ------------------------------------------------------------------ #
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run_loop)
        self.thread.daemon = True
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join()
        self.cam.release()

    # ------------------------------------------------------------------ #
    #  Main processing loop                                                #
    # ------------------------------------------------------------------ #
    def _run_loop(self):
        prev_time = time.time()

        emotion       = None
        bpm           = None
        hrv_metrics   = None
        blinks        = 0
        stress_result = {"level": "Calculating...", "score": None}

        while self.running:
            frame = self.cam.get_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            current_time = time.time()
            fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 30
            prev_time = current_time
            elapsed = int(current_time - self.start_time)

            try:
                fd_results = self.face_detector.process(frame)
                bbox = self.face_detector.get_bounding_box(frame, fd_results)

                if bbox:
                    frame = self.face_detector.draw_bounding_box(frame, bbox)

                    fl_results = self.face_landmarks.process(frame)
                    if fl_results.multi_face_landmarks:
                        landmarks = fl_results.multi_face_landmarks[0]

                        ih, iw, _ = frame.shape
                        x, y, w, h = bbox
                        x1, y1 = max(0, x), max(0, y)
                        x2, y2 = min(iw, x + w), min(ih, y + h)
                        face_crop = frame[y1:y2, x1:x2]

                        # Emotion
                        emotion_pred, conf = self.emotion_detector.predict(face_crop)
                        if emotion_pred:
                            emotion = emotion_pred

                        # Eye blinks
                        blinks = self.blink_detector.process(landmarks, iw, ih)

                        # rPPG → Heart rate → HRV
                        pulse = self.rppg.process_frame(frame, landmarks)
                        if pulse is not None:
                            self.hr_calc.update(pulse)
                            bpm_val, peaks, sig_len = self.hr_calc.calculate_bpm()
                            if bpm_val:
                                bpm = bpm_val
                                hrv_val = self.hrv_calc.calculate(peaks, sig_len)
                                if hrv_val:
                                    hrv_metrics = hrv_val

                    stress_result = self.stress_detector.estimate(emotion, bpm, hrv_metrics)

                self.metrics = {
                    "emotion":      emotion if emotion else "Analyzing...",
                    "bpm":          bpm if bpm else "--",
                    "hrv":          f"{hrv_metrics['RMSSD']:.1f}" if (hrv_metrics and "RMSSD" in hrv_metrics) else "--",
                    "stress":       stress_result.get("level", "Calculating..."),
                    "stress_score": stress_result.get("score"),
                    "blinks":       blinks,
                    "elapsed":      elapsed,
                    "fps":          int(fps)
                }

            except Exception as e:
                print(f"[Pipeline Warning] Frame processing error: {e}")

            # Always encode and serve the frame
            ret, buffer = cv2.imencode('.jpg', frame)
            if ret:
                self.current_frame = buffer.tobytes()

    def get_frame(self):
        return self.current_frame

    def get_metrics(self):
        return self.metrics
