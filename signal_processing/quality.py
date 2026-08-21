import numpy as np
from scipy import signal
import time

def calculate_snr(clean_sig: np.ndarray, noisy_sig: np.ndarray) -> float:
    """
    Calculates the Signal-to-Noise Ratio (SNR) in dB, given the ground-truth clean signal.
    """
    noise = noisy_sig - clean_sig
    var_signal = np.var(clean_sig)
    var_noise = np.var(noise)
    if var_noise == 0:
        return float('inf')
    return 10.0 * np.log10(var_signal / var_noise)

def snr_improvement(clean_sig: np.ndarray, noisy_sig: np.ndarray, denoised_sig: np.ndarray) -> float:
    """
    Calculates the SNR improvement in dB (SNR_out - SNR_in).
    """
    snr_in = calculate_snr(clean_sig, noisy_sig)
    snr_out = calculate_snr(clean_sig, denoised_sig)
    return snr_out - snr_in

def measure_periodicity(sig: np.ndarray, sample_rate: int, min_bpm: int = 40, max_bpm: int = 180) -> float:
    """
    Measures how periodic a signal is using normalized autocorrelation.
    Heart sounds are quasi-periodic. This finds the peak of the autocorrelation 
    in the plausible human heart rate range.
    """
    # Normalize signal to avoid overflow in large arrays
    sig_norm = sig / (np.max(np.abs(sig)) + 1e-6)
    
    # Compute autocorrelation
    # We only need it up to the max lag corresponding to min_bpm
    max_lag = int(sample_rate * (60.0 / min_bpm))
    min_lag = int(sample_rate * (60.0 / max_bpm))
    
    # Restrict signal length to speed up autocorrelation if it's very long
    # Usually a few seconds is enough.
    eval_len = min(len(sig_norm), max_lag * 3)
    sig_eval = sig_norm[:eval_len]
    
    autocorr = signal.correlate(sig_eval, sig_eval, mode='full')
    # The center of 'full' correlation is at len(sig_eval) - 1
    center = len(sig_eval) - 1
    
    # Extract the one-sided autocorrelation
    autocorr_onesided = autocorr[center:]
    
    # Normalize by the zero-lag (maximum) value
    if autocorr_onesided[0] == 0:
        return 0.0
    autocorr_norm = autocorr_onesided / autocorr_onesided[0]
    
    if len(autocorr_norm) < max_lag:
        return 0.0 # Signal too short
        
    # Search for the maximum peak in the plausible heart rate range
    search_region = autocorr_norm[min_lag:max_lag]
    if len(search_region) == 0:
        return 0.0
        
    return float(np.max(search_region))

def heart_sound_preservation(clean_sig: np.ndarray, denoised_sig: np.ndarray, sample_rate: int) -> float:
    """
    Measures how well the transient heart sound envelopes (S1/S2) are preserved.
    Uses Normalized Cross-Correlation (NCC) of the smoothed envelopes.
    A score of 1.0 means perfect envelope match, 0.0 means completely uncorrelated.
    """
    # 1. Extract envelope (e.g. using a low-pass filter on the absolute signal)
    # A simple moving average or low-pass Butterworth works well for envelopes.
    nyquist = 0.5 * sample_rate
    # Lowpass at 20 Hz to get a smooth envelope covering the 50-100ms bursts
    b, a = signal.butter(2, 20.0 / nyquist, btype='low')
    
    env_clean = signal.filtfilt(b, a, np.abs(clean_sig))
    env_denoised = signal.filtfilt(b, a, np.abs(denoised_sig))
    
    # Normalize envelopes to zero-mean, unit-variance for NCC
    env_clean = env_clean - np.mean(env_clean)
    std_clean = np.std(env_clean)
    if std_clean > 0:
        env_clean /= std_clean
        
    env_denoised = env_denoised - np.mean(env_denoised)
    std_denoised = np.std(env_denoised)
    if std_denoised > 0:
        env_denoised /= std_denoised
        
    if std_clean == 0 or std_denoised == 0:
        return 0.0
        
    # Compute dot product and normalize by N
    ncc = np.dot(env_clean, env_denoised) / len(env_clean)
    return float(ncc)

def measure_processing_time(method, sig: np.ndarray, sample_rate: int, iterations: int = 5) -> float:
    """
    Measures average processing time per call in milliseconds.
    """
    # Warm-up run (compile Numba/JIT if applicable, load caches)
    _ = method.process(sig, sample_rate)
    
    start_time = time.perf_counter()
    for _ in range(iterations):
        _ = method.process(sig, sample_rate)
    end_time = time.perf_counter()
    
    return ((end_time - start_time) / iterations) * 1000.0
