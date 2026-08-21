import numpy as np
import pywt
from . import DenoisingMethod

class WaveletDenoising(DenoisingMethod):
    """
    Wavelet denoising using Soft Thresholding.
    
    Choice of Wavelet Family:
    Heart sounds (S1 and S2) are transient, non-stationary signals. S1 typically lasts 
    ~100-150ms with frequencies around 50-100 Hz, while S2 lasts ~50-100ms with frequencies 
    around 100-200 Hz. They have sharp onsets and relatively rapid decay.
    Daubechies wavelets (like 'db6') or Symlets (like 'sym6') are excellent choices because 
    their mother wavelets resemble the asymmetric, transient burst nature of heart sounds 
    much better than Fourier sinusoids. We use 'db6' as default.
    
    Choice of Decomposition Level:
    With a 16 kHz sampling rate, the Nyquist frequency is 8 kHz.
    Level 1 detail: 4000 - 8000 Hz
    Level 2 detail: 2000 - 4000 Hz
    Level 3 detail: 1000 - 2000 Hz
    Level 4 detail: 500 - 1000 Hz
    Level 5 detail: 250 - 500 Hz
    Level 6 detail: 125 - 250 Hz (Captures upper range of S2 and murmurs)
    Level 7 detail: 62.5 - 125 Hz (Captures S1 and main energy of S2)
    Level 8 detail: 31.25 - 62.5 Hz (Captures lower energy of S1)
    
    Since we want to preserve signals primarily in the 20-400 Hz range and remove noise above it,
    a decomposition level of 8 isolates the core heart sound energy in the approximation (A8) 
    and lower-level details (D6-D8). Higher-frequency details (D1-D5) primarily contain noise 
    and can be aggressively thresholded.
    """
    def __init__(self, wavelet: str = 'db6', level: int = 8, threshold_mode: str = 'soft'):
        self.wavelet = wavelet
        self.level = level
        self.threshold_mode = threshold_mode
        
    def process(self, sig: np.ndarray, sample_rate: int) -> np.ndarray:
        # Decompose the signal
        coeffs = pywt.wavedec(sig, self.wavelet, level=self.level)
        
        # Level-dependent thresholding approach:
        # Instead of applying one universal VisuShrink threshold derived from D1 to all levels,
        # we calculate level-dependent thresholds based on MAD at each subband j.
        # Furthermore, for signal-bearing subbands (D6-D8, representing 31.25-250 Hz at 16kHz sr),
        # we scale down the threshold (e.g. by a factor of 0.2) to preserve the transient S1/S2 amplitudes
        # and murmur components. For noise-dominated subbands (D1-D5, representing 250-8000 Hz),
        # we apply full level-dependent thresholding to aggressively eliminate high-frequency noise.
        new_coeffs = [coeffs[0]]  # Leave approximation (A8) untouched
        
        for idx in range(1, len(coeffs)):
            detail_coeff = coeffs[idx]
            # Detail level: idx=1 corresponds to D8, idx=len(coeffs)-1 corresponds to D1
            detail_level = self.level - idx + 1
            
            # Level-dependent MAD noise estimate
            sigma_j = np.median(np.abs(detail_coeff - np.median(detail_coeff))) / 0.6745
            thresh_j = sigma_j * np.sqrt(2 * np.log(len(detail_coeff)))
            
            # Scale threshold depending on whether subband is signal-bearing (D6-D8) or noise-dominated (D1-D5)
            if detail_level >= 6:
                scale = 0.2  # Preserve signal transients in 31.25 - 250 Hz range
            else:
                scale = 1.0  # Full thresholding for high frequency noise (250 - 8000 Hz)
                
            effective_thresh = thresh_j * scale
            new_detail = pywt.threshold(detail_coeff, value=effective_thresh, mode=self.threshold_mode)
            new_coeffs.append(new_detail)
            
        # Reconstruct the signal
        denoised_sig = pywt.waverec(new_coeffs, self.wavelet)
        
        # Ensure length matches exactly (waverec can sometimes return N+1 due to padding)
        if len(denoised_sig) > len(sig):
            denoised_sig = denoised_sig[:len(sig)]
            
        if np.issubdtype(sig.dtype, np.integer):
            info = np.iinfo(sig.dtype)
            denoised_sig = np.clip(denoised_sig, info.min, info.max)
            
        return denoised_sig.astype(sig.dtype)
