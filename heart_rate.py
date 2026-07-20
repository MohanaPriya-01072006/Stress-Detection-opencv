import numpy as np
import scipy.signal as signal
from scipy.signal import find_peaks

class HeartRateCalculator:
    def __init__(self, fps=30, min_hr=45, max_hr=180):
        self.fps = fps
        self.min_hr = min_hr
        self.max_hr = max_hr
        # Buffer to hold pulse signal to find peaks over a longer window (e.g., 10 seconds)
        self.buffer_size = fps * 10 
        self.signal_buffer = []

    def update(self, pulse_value):
        self.signal_buffer.append(pulse_value)
        if len(self.signal_buffer) > self.buffer_size:
            self.signal_buffer.pop(0)

    def calculate_bpm(self):
        if len(self.signal_buffer) < self.fps * 3: # Need at least 3 seconds of data
            return None, None, None

        data = np.array(self.signal_buffer)
        
        # Bandpass filter (0.7 - 4.0 Hz corresponding to 42 - 240 BPM)
        lowcut = 0.7
        highcut = 4.0
        nyq = 0.5 * self.fps
        low = lowcut / nyq
        high = highcut / nyq
        b, a = signal.butter(3, [low, high], btype='band')
        filtered_data = signal.filtfilt(b, a, data)
        
        # Peak detection
        # Distance between peaks based on max HR (240 bpm = 4 bps = 0.25s = 7.5 frames)
        distance = self.fps / (self.max_hr / 60)
        peaks, _ = find_peaks(filtered_data, distance=distance)
        
        if len(peaks) < 2:
            return None, None, len(self.signal_buffer)
            
        # Calculate BPM from RR intervals
        rr_intervals = np.diff(peaks) / self.fps # in seconds
        mean_rr = np.mean(rr_intervals)
        bpm = 60.0 / mean_rr
        
        return int(bpm), peaks, len(self.signal_buffer)
