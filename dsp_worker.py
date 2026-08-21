import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from signal_processing.wavelet import WaveletDenoising
from signal_processing.filters import ButterworthBandpass
from signal_processing.fft import compute_fft_spectrum
from signal_processing.heartbeat import HeartbeatDetector
from signal_processing.quality import measure_periodicity
import logging

log = logging.getLogger(__name__)

class DSPWorker(QThread):
    # Signals to pass data back to the main thread
    # 1. denoised_core (np.ndarray)
    # 2. bpm (float or None)
    # 3. peaks (np.ndarray)
    # 4. fft_freqs (np.ndarray)
    # 5. fft_mags (np.ndarray)
    # 6. noise_level (float)
    # 7. quality_score (str: 'GOOD', 'FAIR', 'POOR')
    # 8. actual_core_sec (float)
    # 9. bp_filtered (np.ndarray) - TEMPORARY for diagnostic
    result_ready = pyqtSignal(object, object, object, object, object, float, str, float, object)

    def __init__(self, sample_rate: int = 16000, parent=None):
        super().__init__(parent)
        self.sample_rate = sample_rate
        # Stage 1: zero-phase Butterworth BPF (20–400 Hz) — removes DC bias,
        #          baseline wander, and out-of-band tonal interference (AGC noise
        #          at ~1800–2734 Hz observed on real MAX9814 hardware).
        #          Uses sosfiltfilt (non-causal) — correct for this offline/windowed
        #          analysis path. Do NOT use the live-audio causal filter here.
        self.bandpass = ButterworthBandpass(lowcut=20.0, highcut=400.0, order=4)
        # Stage 2: Wavelet soft-thresholding — cleans remaining in-band broadband
        #          and impulsive noise after the BPF has removed the DC and OOB tones.
        self.denoiser = WaveletDenoising(wavelet='db6', level=8)
        self.heartbeat = HeartbeatDetector(sample_rate=sample_rate)
        
        # Thread safety flag / data holder
        self._is_running = True
        self._pending_data = None
        self._has_new_data = False

    def push_data(self, raw_window: np.ndarray, sample_rate: int):
        """
        Called by the main thread to push the latest buffer.
        """
        self.sample_rate = sample_rate
        self.heartbeat.sample_rate = sample_rate
        self._pending_data = raw_window
        self._has_new_data = True

    def run(self):
        while self._is_running:
            if self._has_new_data and self._pending_data is not None:
                raw_window = self._pending_data
                self._has_new_data = False
                
                try:
                    self._process(raw_window)
                except Exception as e:
                    log.error(f"DSP Worker error: {e}")
            
            # Sleep a tiny bit to avoid busy looping
            self.msleep(10)

    def _process(self, raw_window: np.ndarray):
        sr = self.sample_rate
        
        # Stage 1: Butterworth zero-phase BPF (20–400 Hz)
        #   - Removes DC ADC bias (~11 000 on int16 scale on real MAX9814 hardware)
        #   - Removes respiration baseline wander (<20 Hz)
        #   - Removes tonal AGC/switching interference observed at 1800–2734 Hz
        #   - Leaves wavelet with a zero-centred, band-limited signal where its
        #     MAD-sigma estimator can work correctly
        bp_filtered = self.bandpass.process(raw_window, sr)
        
        # Stage 2: Wavelet denoising on the already-band-limited signal
        denoised = self.denoiser.process(bp_filtered, sr)

        # 2. Extract core window (strip 0.1s margins)
        margin_sec = 0.1
        margin_samples = int(margin_sec * sr)
        if margin_samples > 0 and len(denoised) > 2 * margin_samples:
            core_denoised = denoised[margin_samples:-margin_samples]
            core_bpf = bp_filtered[margin_samples:-margin_samples]
        else:
            core_denoised = denoised
            core_bpf = bp_filtered

        # 3. Heartbeat processing
        bpm, envelope, peaks = self.heartbeat.process_window(core_denoised, sr)
        actual_core_sec = len(core_denoised) / sr

        # 4. Compute FFT on recent 1.0s window
        fft_samples = int(1.0 * sr)
        if len(core_denoised) >= fft_samples:
            fft_window = core_denoised[-fft_samples:]
        else:
            fft_window = core_denoised
            
        freqs, mags = compute_fft_spectrum(fft_window, sr, window_type='hann')

        # Restrict to 0-1000 Hz
        mask = freqs <= 1000
        f_disp = freqs[mask]
        m_disp = mags[mask]
        
        # 5. Out-of-Band Noise Level Calculation
        # In-band: 20-400 Hz
        # Out-of-band: <20 Hz or >400 Hz
        in_band_mask = (freqs >= 20) & (freqs <= 400)
        out_band_mask = ~in_band_mask
        
        total_energy = np.sum(mags)
        if total_energy > 0:
            noise_ratio = np.sum(mags[out_band_mask]) / total_energy
        else:
            noise_ratio = 0.0

        noise_level = noise_ratio * 100.0 # as percentage

        # 6. Signal Quality Score
        # Composite of Periodicity and Noise
        periodicity = measure_periodicity(core_denoised, sr)
        
        if periodicity > 0.4 and noise_level < 30.0:
            quality = 'GOOD'
        elif periodicity > 0.2 and noise_level < 60.0:
            quality = 'FAIR'
        else:
            quality = 'POOR'

        # Emit results back to main thread
        self.result_ready.emit(
            core_denoised, 
            bpm, 
            peaks, 
            f_disp, 
            m_disp, 
            noise_level, 
            quality,
            actual_core_sec,
            core_bpf
        )

    def stop(self):
        self._is_running = False
        self.wait()
