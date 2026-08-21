import numpy as np
from scipy import signal
import collections
from typing import Tuple, List, Optional

class HeartbeatDetector:
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        # Rolling deque for stable BPM output (moving average of last 5 readings)
        self.bpm_history = collections.deque(maxlen=5)
        self.current_bpm = 0.0

    def compute_shannon_envelope(self, sig: np.ndarray) -> np.ndarray:
        """
        Computes the Shannon energy envelope of the signal.
        Includes math safety (normalization and epsilon) to prevent log(0) errors.
        """
        # Normalize to [-1, 1]
        max_val = np.max(np.abs(sig))
        if max_val > 0:
            norm_sig = sig / max_val
        else:
            norm_sig = sig

        # Shannon energy: E(t) = -x(t)^2 * log(x(t)^2 + eps)
        eps = 1e-6
        sq_sig = norm_sig**2
        shannon_energy = -sq_sig * np.log(sq_sig + eps)
        
        # We only want the positive envelope (negative values could occur if sq_sig > 1 but we normalized)
        shannon_energy[shannon_energy < 0] = 0

        # Low-pass filter to get a smooth envelope covering S1/S2 bursts (~20Hz)
        nyquist = 0.5 * self.sample_rate
        b, a = signal.butter(2, 20.0 / nyquist, btype='low')
        smoothed_env = signal.filtfilt(b, a, shannon_energy)
        
        # Ensure it's strictly positive after filtering
        smoothed_env[smoothed_env < 0] = 0
        
        return smoothed_env

    def estimate_bpm_autocorr(self, envelope: np.ndarray, min_bpm: int = 40, max_bpm: int = 200) -> Optional[float]:
        """
        Estimates BPM using autocorrelation on the smoothed envelope.
        """
        if len(envelope) == 0:
            return None
            
        # Normalize envelope for stability
        env_norm = envelope - np.mean(envelope)
        if np.max(np.abs(env_norm)) > 0:
            env_norm = env_norm / np.max(np.abs(env_norm))
            
        max_lag = int(self.sample_rate * (60.0 / min_bpm))
        min_lag = int(self.sample_rate * (60.0 / max_bpm))
        
        # Fast autocorrelation using correlate
        autocorr = signal.correlate(env_norm, env_norm, mode='full')
        center = len(env_norm) - 1
        autocorr_onesided = autocorr[center:]
        
        if len(autocorr_onesided) < max_lag:
            # Signal too short for this low BPM bound
            max_lag = len(autocorr_onesided) - 1
            
        search_region = autocorr_onesided[min_lag:max_lag]
        if len(search_region) == 0:
            return None
            
        # Find peak in the search region
        peak_idx = np.argmax(search_region)
        true_lag = min_lag + peak_idx
        
        estimated_bpm = 60.0 / (true_lag / self.sample_rate)
        return estimated_bpm

    def find_envelope_peaks(self, envelope: np.ndarray) -> np.ndarray:
        """
        Finds candidate S1/S2 peaks in the envelope for UI visualization.
        """
        # Refractory period: ~150ms between any two sounds (S1 and S2)
        # 300ms would merge S1 and S2 into one.
        min_distance = int(0.15 * self.sample_rate) 
        
        # Height threshold relative to local maximum (e.g., 20% of max envelope)
        height_thresh = 0.2 * np.max(envelope) if np.max(envelope) > 0 else 0
        
        peaks, _ = signal.find_peaks(envelope, distance=min_distance, height=height_thresh)
        return peaks

    def process_window(self, denoised_signal: np.ndarray, sample_rate: int) -> Tuple[Optional[float], np.ndarray, np.ndarray]:
        """
        Processes a window (e.g., 4 seconds) to extract BPM and peaks.
        
        Returns:
            bpm: The smoothed BPM value (or None if no valid reading)
            envelope: The computed Shannon envelope (useful for plotting/debugging)
            peaks: Array of indices relative to the window where peaks were found
        """
        self.sample_rate = sample_rate
        
        envelope = self.compute_shannon_envelope(denoised_signal)
        
        # 1. Autocorrelation-based BPM
        instant_bpm = self.estimate_bpm_autocorr(envelope)
        
        # 2. Peak detection for UI markers
        peaks = self.find_envelope_peaks(envelope)
        
        # 3. State management for BPM
        if instant_bpm is not None and 40 <= instant_bpm <= 200:
            self.bpm_history.append(instant_bpm)
            self.current_bpm = np.mean(self.bpm_history)
        
        return self.current_bpm if len(self.bpm_history) > 0 else None, envelope, peaks
