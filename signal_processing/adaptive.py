import numpy as np
from . import DenoisingMethod

class AdaptiveLMS(DenoisingMethod):
    """
    Adaptive Least Mean Squares (LMS) filtering using Adaptive Line Enhancement (ALE).
    
    Limitation & Single-Channel Compromise:
    True Adaptive Noise Cancellation (ANC) requires a secondary reference microphone that 
    records ONLY the noise (correlated with the primary channel noise but not the signal). 
    Since we have a single-mic setup, we cannot do true ANC. We do not fabricate a fake 
    reference channel.
    
    Instead, we implement Adaptive Line Enhancement (ALE). We use a delayed version of the 
    primary signal as the reference. 
    
    Theory:
    Broadband signals (like the transient S1/S2 heart sounds) become decorrelated after a 
    short delay delta, while narrowband periodic noise (like 50/60 Hz powerline hum or 
    slow baseline wander) remains highly correlated with its delayed self.
    The LMS adaptive filter tries to predict the primary signal from the delayed reference.
    It will successfully predict the periodic noise, but fail to predict the heart sounds.
    Therefore, the filter's output (y) contains the estimated noise, and the error signal 
    (e = d - y) contains the unpredictable part: our desired transient heart sounds!
    
    We return the error signal (e) as the denoised output.
    """
    def __init__(self, filter_order: int = 32, step_size: float = 0.01, delay_samples: int = 64):
        self.filter_order = filter_order
        self.step_size = step_size
        self.delay_samples = delay_samples
        
    def process(self, sig: np.ndarray, sample_rate: int) -> np.ndarray:
        n_samples = len(sig)
        sig_float = sig.astype(np.float64)
        
        # We need a normalized step size (NLMS) to prevent instability, 
        # as raw audio amplitude can vary wildly.
        mu = self.step_size
        
        # Initialize filter weights
        w = np.zeros(self.filter_order, dtype=np.float64)
        
        # Output error signal (which contains our heart sounds)
        e = np.zeros(n_samples, dtype=np.float64)
        
        # Pad the input signal with zeros at the beginning for the delay
        # The reference signal x is the delayed version of the primary signal d
        d = sig_float
        x = np.pad(sig_float, (self.delay_samples, 0))[:n_samples]
        
        # Small constant to avoid division by zero in NLMS
        epsilon = 1e-6
        
        # We can't filter the first `filter_order` samples properly without padding,
        # but for simplicity and speed in Python, we'll start updating from index `filter_order`
        for n in range(self.filter_order, n_samples):
            # Extract the current window of the reference signal (reversed for dot product)
            x_window = x[n - self.filter_order + 1 : n + 1][::-1]
            
            # Filter output (predicted noise)
            y = np.dot(w, x_window)
            
            # Error signal (desired transient signal - predicted noise)
            e[n] = d[n] - y
            
            # Update weights using Normalized LMS (NLMS)
            norm = np.dot(x_window, x_window) + epsilon
            w = w + (mu / norm) * e[n] * x_window
            
        # The first `filter_order` samples of `e` are zero, so we just copy them from `sig`
        # or leave them as 0 (heart sounds rarely start at sample 0).
        e[:self.filter_order] = d[:self.filter_order]
        
        if np.issubdtype(sig.dtype, np.integer):
            info = np.iinfo(sig.dtype)
            e = np.clip(e, info.min, info.max)
            
        return e.astype(sig.dtype)
