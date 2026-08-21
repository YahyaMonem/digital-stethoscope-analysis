import numpy as np
from scipy import signal
from . import DenoisingMethod

class ButterworthBandpass(DenoisingMethod):
    """
    Butterworth band-pass filter.
    
    Tuned for 20-400 Hz by default, which captures the energy of normal
    S1/S2 heart sounds (20-150 Hz) and murmurs (up to ~400 Hz), while
    rejecting low-frequency baseline wander (respiration) and high-frequency
    hiss.
    """
    def __init__(self, lowcut: float = 20.0, highcut: float = 400.0, order: int = 4):
        self.lowcut = lowcut
        self.highcut = highcut
        self.order = order
        
    def process(self, sig: np.ndarray, sample_rate: int) -> np.ndarray:
        nyquist = 0.5 * sample_rate
        low = self.lowcut / nyquist
        high = self.highcut / nyquist
        
        # sos (second-order sections) is much more numerically stable for filtering
        # than standard b, a coefficients, especially for narrow bands or high order
        sos = signal.butter(self.order, [low, high], btype='bandpass', output='sos')
        
        # Apply forward-backward filter to ensure zero phase shift
        filtered_sig = signal.sosfiltfilt(sos, sig)
        
        if np.issubdtype(sig.dtype, np.integer):
            info = np.iinfo(sig.dtype)
            filtered_sig = np.clip(filtered_sig, info.min, info.max)
            
        return filtered_sig.astype(sig.dtype)
