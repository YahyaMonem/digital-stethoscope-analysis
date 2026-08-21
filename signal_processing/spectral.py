import numpy as np
from scipy import signal
from . import DenoisingMethod

class SpectralSubtraction(DenoisingMethod):
    """
    Spectral subtraction for broadband noise reduction.
    
    Assumption:
    Since we only have a single microphone, we do not have a dedicated noise reference channel.
    This implementation assumes that the first N milliseconds of the input signal contain ONLY 
    background noise (i.e., a brief silent/quiet segment before the first heartbeat). 
    We compute the average noise magnitude spectrum from this initial segment and subtract 
    it from the magnitude spectrum of the entire signal frame-by-frame.
    
    If the first N ms contains a heartbeat, this method may inadvertently suppress heart sound 
    frequencies.
    """
    def __init__(
        self, 
        noise_profile_ms: float = 200.0, 
        nperseg: int = 512, 
        overestimation_factor: float = 2.0,
        spectral_floor: float = 0.05
    ):
        self.noise_profile_ms = noise_profile_ms
        self.nperseg = nperseg
        self.overestimation_factor = overestimation_factor
        self.spectral_floor = spectral_floor
        
    def process(self, sig: np.ndarray, sample_rate: int) -> np.ndarray:
        # Number of samples for the noise profile
        noise_samples = int((self.noise_profile_ms / 1000.0) * sample_rate)
        
        # Fallback if the signal is shorter than the requested noise profile
        if len(sig) < noise_samples or noise_samples <= 0:
            noise_samples = min(len(sig), self.nperseg * 2)
            
        noise_segment = sig[:noise_samples]
        
        # Calculate STFT of the noise segment
        f, t, Zxx_noise = signal.stft(noise_segment, fs=sample_rate, nperseg=self.nperseg)
        
        # Estimate the noise magnitude spectrum (average across the time frames of the noise segment)
        noise_mag = np.mean(np.abs(Zxx_noise), axis=1, keepdims=True)
        
        # Calculate STFT of the full signal
        f, t, Zxx_sig = signal.stft(sig, fs=sample_rate, nperseg=self.nperseg)
        sig_mag = np.abs(Zxx_sig)
        sig_phase = np.angle(Zxx_sig)
        
        # Subtract noise magnitude (with overestimation factor)
        subtracted_mag = sig_mag - (self.overestimation_factor * noise_mag)
        
        # Apply spectral floor to prevent negative magnitudes and reduce musical noise
        subtracted_mag = np.maximum(subtracted_mag, sig_mag * self.spectral_floor)
        
        # Reconstruct the complex spectrum using the modified magnitude and original phase
        Zxx_denoised = subtracted_mag * np.exp(1j * sig_phase)
        
        # Inverse STFT to get the time-domain signal
        _, denoised_sig = signal.istft(Zxx_denoised, fs=sample_rate)
        
        # Ensure length matches exactly
        if len(denoised_sig) > len(sig):
            denoised_sig = denoised_sig[:len(sig)]
        elif len(denoised_sig) < len(sig):
            # Pad with zeros if istft returns a slightly shorter array due to windowing boundaries
            denoised_sig = np.pad(denoised_sig, (0, len(sig) - len(denoised_sig)))
            
        if np.issubdtype(sig.dtype, np.integer):
            info = np.iinfo(sig.dtype)
            denoised_sig = np.clip(denoised_sig, info.min, info.max)
            
        return denoised_sig.astype(sig.dtype)
