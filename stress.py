class StressDetector:
    def __init__(self):
        pass

    def estimate(self, emotion, bpm, hrv_metrics):
        if bpm is None or hrv_metrics is None or emotion is None:
            return {"level": "Calculating...", "score": None}

        hrv = hrv_metrics.get("RMSSD", 0)

        # BPM contribution: 60 BPM = 0 pts, 120 BPM = 60 pts
        bpm_score = max(0.0, min(60.0, (float(bpm) - 60.0) * 1.0))

        # HRV contribution (inverse): low HRV → high stress
        # 100ms+ → 0 pts, 10ms → 40 pts
        hrv_clamped = max(10.0, min(100.0, float(hrv)))
        hrv_score = (1.0 - (hrv_clamped - 10.0) / 90.0) * 40.0

        raw_score = bpm_score + hrv_score

        # Emotion multiplier
        stress_emotions = ["Angry", "Fear", "Sad", "Disgust"]
        calm_emotions = ["Happy", "Neutral", "Surprise", "Contempt"]
        if emotion in stress_emotions:
            raw_score *= 1.3
        elif emotion in calm_emotions:
            raw_score *= 0.75

        score = int(max(0, min(100, raw_score)))

        if score <= 33:
            level = "Low"
        elif score <= 66:
            level = "Normal"
        else:
            level = "High"

        return {"level": level, "score": score}
