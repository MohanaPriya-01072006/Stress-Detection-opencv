import numpy as np
import neurokit2 as nk
import pandas as pd

class HRVCalculator:
    def __init__(self, fps=30):
        self.fps = fps

    def calculate(self, peaks, signal_length):
        if peaks is None or len(peaks) < 4:
            return None
            
        try:
            # To use neurokit2, we can pass peak indices and sampling rate directly 
            # to nk.hrv_time() in some versions, or construct the dictionary.
            # We'll construct the dictionary format which is more stable across nk2 versions.
            peaks_dict = {"ECG_R_Peaks": peaks}
            
            hrv_time = nk.hrv_time(peaks_dict, sampling_rate=self.fps)
            
            # hrv_time is a pandas DataFrame
            if isinstance(hrv_time, pd.DataFrame) and not hrv_time.empty:
                return {
                    "RMSSD": float(hrv_time["HRV_RMSSD"].values[0]) if "HRV_RMSSD" in hrv_time else 0,
                    "SDNN": float(hrv_time["HRV_SDNN"].values[0]) if "HRV_SDNN" in hrv_time else 0,
                    "pNN50": float(hrv_time["HRV_pNN50"].values[0]) if "HRV_pNN50" in hrv_time else 0
                }
        except Exception as e:
            # Fallback to manual computation if neurokit fails on short segments
            rr_intervals = np.diff(peaks) / self.fps * 1000
            if len(rr_intervals) > 0:
                rmssd = np.sqrt(np.mean(np.square(np.diff(rr_intervals)))) if len(rr_intervals) > 1 else 0
                return {"RMSSD": rmssd, "SDNN": np.std(rr_intervals), "pNN50": 0}
            
        return None
