import cv2
import numpy as np

class rPPG_POS:
    def __init__(self, window_length=48):
        self.window_length = window_length
        self.rgb_buffer = [] # Store mean [R, G, B] values over time
        self.pulse_signal = []

    def extract_rois_mean_rgb(self, frame, landmarks):
        
        ih, iw, _ = frame.shape
        
        # Simple indices for Forehead and Cheeks (approximate for Mediapipe Face Mesh)
        # Forehead: 10, 338, 297, 332, 284, 251, 389, 356, 454, 323...
        # Let's use a small set of points for bounding boxes
        forehead_indices = [10, 107, 336, 9]
        left_cheek_indices = [117, 118, 119, 100]
        right_cheek_indices = [346, 347, 348, 329]

        rois_pixels = []
        
        for indices in [forehead_indices, left_cheek_indices, right_cheek_indices]:
            pts = []
            for idx in indices:
                landmark = landmarks.landmark[idx]
                x, y = int(landmark.x * iw), int(landmark.y * ih)
                pts.append((x, y))
            
            # Get bounding box of the points
            x_coords = [p[0] for p in pts]
            y_coords = [p[1] for p in pts]
            xmin, xmax = max(0, min(x_coords)), min(iw, max(x_coords))
            ymin, ymax = max(0, min(y_coords)), min(ih, max(y_coords))
            
            # Expand box slightly
            w, h = xmax - xmin, ymax - ymin
            xmin = max(0, xmin - int(w*0.2))
            xmax = min(iw, xmax + int(w*0.2))
            ymin = max(0, ymin - int(h*0.2))
            ymax = min(ih, ymax + int(h*0.2))

            roi = frame[ymin:ymax, xmin:xmax]
            if roi.size > 0:
                rois_pixels.append(roi)

        if not rois_pixels:
            return None

        # Calculate mean RGB across all ROIs
        total_b, total_g, total_r = 0, 0, 0
        total_pixels = 0
        for roi in rois_pixels:
            mean_c = np.mean(roi, axis=(0, 1))
            total_b += mean_c[0]
            total_g += mean_c[1]
            total_r += mean_c[2]
            total_pixels += 1
            
        if total_pixels == 0: return None
        
        # Return as [R, G, B]
        return [total_r / total_pixels, total_g / total_pixels, total_b / total_pixels]

    def process_frame(self, frame, landmarks):
        mean_rgb = self.extract_rois_mean_rgb(frame, landmarks)
        if mean_rgb is None:
            return None
            
        self.rgb_buffer.append(mean_rgb)
        
        if len(self.rgb_buffer) > self.window_length:
            self.rgb_buffer.pop(0)
            
        if len(self.rgb_buffer) == self.window_length:
            # POS Algorithm
            C = np.array(self.rgb_buffer) # shape: (L, 3), 0=R, 1=G, 2=B
            
            # Normalize each channel by its mean
            mean_C = np.mean(C, axis=0)
            if np.any(mean_C == 0):
                return 0.0
                
            Cn = C / mean_C
            
            # Projection
            S1 = Cn[:, 1] - Cn[:, 2] # G - B
            S2 = Cn[:, 1] + Cn[:, 2] - 2 * Cn[:, 0] # G + B - 2R
            
            # Alpha tuning
            std_S1 = np.std(S1)
            std_S2 = np.std(S2)
            if std_S2 == 0:
                alpha = 1
            else:
                alpha = std_S1 / std_S2
                
            h = S1 + alpha * S2
            
            # We return the latest value of the pulse signal
            # To avoid drift, we can subtract the mean
            pulse = h - np.mean(h)
            return pulse[-1]
            
        return 0.0
