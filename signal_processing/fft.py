import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import get_window

def compute_fft_spectrum(signal: np.ndarray, sample_rate: int, window_type: str = 'hann'):
    """
    Computes the one-sided magnitude spectrum of a signal using the real FFT.
    
    Args:
        signal: 1D numpy array of the audio signal.
        sample_rate: The sampling frequency in Hz.
        window_type: A scipy window type (e.g., 'hann', 'hamming', 'boxcar').
        
    Returns:
        freqs: 1D array of frequency bins.
        magnitudes: 1D array of the magnitude at each frequency bin.
    """
    n = len(signal)
    if n == 0:
        return np.array([]), np.array([])
        
    # Apply window function to minimize spectral leakage
    if window_type and window_type != 'boxcar':
        window = get_window(window_type, n)
        windowed_sig = signal * window
        # Compensate for amplitude loss due to windowing
        # The scale factor is 1.0 / mean(window)
        scale_factor = 1.0 / np.mean(window)
    else:
        windowed_sig = signal
        scale_factor = 1.0
        
    # Compute Real FFT
    # rfft automatically scales by 1/n? No, scipy fft does not normalize by 1/n by default.
    # We must normalize by 2/N (except DC which is 1/N) to get true amplitudes.
    yf = rfft(windowed_sig)
    freqs = rfftfreq(n, d=1.0/sample_rate)
    
    # Calculate magnitude and normalize
    # Using abs() directly
    magnitudes = np.abs(yf) * (2.0 / n) * scale_factor
    
    # DC component shouldn't be doubled
    if len(magnitudes) > 0:
        magnitudes[0] /= 2.0
        
    return freqs, magnitudes
