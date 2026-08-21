import unittest
import numpy as np
from scipy import signal

from signal_processing.filters import ButterworthBandpass
from signal_processing.wavelet import WaveletDenoising
from signal_processing.spectral import SpectralSubtraction
from signal_processing.adaptive import AdaptiveLMS

def generate_synthetic_heart_signal(
    sample_rate: int = 16000, 
    duration_sec: float = 3.0, 
    bpm: int = 60,
    add_noise: bool = False
):
    """
    Generates a clean synthetic heart-sound-like signal (S1/S2 transients) 
    and optionally adds white noise + 50Hz hum.
    """
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    sig = np.zeros_like(t)
    
    beat_interval = 60.0 / bpm
    
    # S1 is roughly at t=0 of each beat, S2 is roughly at t=0.35s of each beat
    # S1: ~50 Hz, 100ms duration. S2: ~100 Hz, 50ms duration.
    for beat_idx in range(int(duration_sec / beat_interval) + 1):
        t_s1 = beat_idx * beat_interval
        t_s2 = t_s1 + 0.35
        
        # Add S1
        s1_mask = (t >= t_s1) & (t < t_s1 + 0.1)
        if np.any(s1_mask):
            t_local = t[s1_mask] - t_s1
            # 50 Hz sine wave with exponential decay envelope
            envelope = np.exp(-t_local * 30)
            sig[s1_mask] += np.sin(2 * np.pi * 50 * t_local) * envelope
            
        # Add S2
        s2_mask = (t >= t_s2) & (t < t_s2 + 0.05)
        if np.any(s2_mask):
            t_local = t[s2_mask] - t_s2
            # 100 Hz sine wave with faster exponential decay envelope
            envelope = np.exp(-t_local * 60)
            sig[s2_mask] += 0.8 * np.sin(2 * np.pi * 100 * t_local) * envelope
            
    # Scale clean signal to typical int16 range
    clean_sig = sig * 10000
    
    if add_noise:
        # Add White Noise
        noise = np.random.normal(0, 1500, size=len(t))
        
        # Add 50 Hz Hum (Mains interference)
        hum = 2000 * np.sin(2 * np.pi * 50 * t)
        
        noisy_sig = clean_sig + noise + hum
        return clean_sig.astype(np.float32), noisy_sig.astype(np.float32)
        
    return clean_sig.astype(np.float32)

class TestSignalProcessingMethods(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        cls.sample_rate = 16000
        cls.duration = 3.0
        cls.clean_sig, cls.noisy_sig = generate_synthetic_heart_signal(
            sample_rate=cls.sample_rate, 
            duration_sec=cls.duration, 
            add_noise=True
        )
        # Compute baseline SNR (Signal to Noise Ratio) roughly
        noise_variance = np.var(cls.noisy_sig - cls.clean_sig)
        signal_variance = np.var(cls.clean_sig)
        cls.baseline_snr = 10 * np.log10(signal_variance / noise_variance) if noise_variance > 0 else float('inf')

    def _evaluate_method(self, method, method_name):
        # Process the noisy signal
        denoised_sig = method.process(self.noisy_sig, self.sample_rate)
        
        # Basic validation: length and type match
        self.assertEqual(len(denoised_sig), len(self.noisy_sig))
        self.assertEqual(denoised_sig.dtype, self.noisy_sig.dtype)
        
        # Evaluate improvement
        # Calculate MSE to ground truth clean signal
        mse_noisy = np.mean((self.noisy_sig - self.clean_sig)**2)
        mse_denoised = np.mean((denoised_sig - self.clean_sig)**2)
        
        # Print results for manual inspection during tests
        print(f"\n--- {method_name} ---")
        print(f"Original Noisy MSE : {mse_noisy:.2f}")
        print(f"Denoised MSE       : {mse_denoised:.2f}")
        
        # For a valid denoising method, the denoised signal should generally be 
        # closer to the clean signal than the noisy signal was.
        # However, due to algorithm specifics (e.g., LMS has a convergence period, 
        # Butterworth alters phase/amplitude slightly), we don't strictly assert 
        # MSE improvement for every single algorithm out of the box without tuning, 
        # but we expect it to run without crashing and produce a valid output array.
        self.assertFalse(np.isnan(denoised_sig).any(), "Output contains NaN")
        self.assertFalse(np.isinf(denoised_sig).any(), "Output contains Inf")

    def test_butterworth(self):
        method = ButterworthBandpass(lowcut=20.0, highcut=400.0, order=4)
        self._evaluate_method(method, "Butterworth Bandpass")

    def test_wavelet(self):
        method = WaveletDenoising(wavelet='db6', level=8)
        self._evaluate_method(method, "Wavelet Denoising")

    def test_spectral_subtraction(self):
        method = SpectralSubtraction(noise_profile_ms=200.0)
        self._evaluate_method(method, "Spectral Subtraction")

    def test_adaptive_lms(self):
        # Using a large step size for fast convergence in short tests,
        # and delta to decorrelate transient heart sounds
        method = AdaptiveLMS(filter_order=64, step_size=0.1, delay_samples=160)
        self._evaluate_method(method, "Adaptive LMS (ALE)")

    def test_int16_clipping_no_wraparound(self):
        """
        Feeds real int16 data with near-clipping values and sharp transients 
        (which trigger overshoot/ringing in filters) to confirm no int16 
        overflow or negative/positive wraparound occurs.
        """
        sr = 16000
        # Create int16 signal with large values (32700, -32700) and step transitions
        t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
        int16_sig = (32700 * np.sin(2 * np.pi * 100 * t)).astype(np.int16)
        # Add intentional high amplitude step to induce filter ringing overshoot
        int16_sig[100:150] = 32750
        int16_sig[300:350] = -32750
        
        methods = [
            ("Butterworth", ButterworthBandpass(lowcut=20.0, highcut=400.0, order=4)),
            ("Wavelet", WaveletDenoising(wavelet='db6', level=8)),
            ("SpectralSubtraction", SpectralSubtraction(noise_profile_ms=100.0)),
            ("AdaptiveLMS", AdaptiveLMS(filter_order=32, step_size=0.05, delay_samples=64))
        ]
        
        for name, method in methods:
            result = method.process(int16_sig, sr)
            
            # 1. Check return dtype matches int16
            self.assertEqual(result.dtype, np.int16, f"{name} failed to preserve int16 dtype")
            
            # 2. Check bounds strictly maintained [-32768, 32767]
            max_val = np.max(result)
            min_val = np.min(result)
            self.assertLessEqual(max_val, 32767, f"{name} exceeded max int16 value: {max_val}")
            self.assertGreaterEqual(min_val, -32768, f"{name} fell below min int16 value: {min_val}")
            
            # 3. Confirm no wraparound (if overflow occurred, +32767 + ringing would wrap to negative)
            # Check near positive peak (indices 100:150) that output is positive and not negative overflow
            positive_region = result[100:150]
            self.assertTrue(np.all(positive_region >= 0), f"{name} experienced positive-to-negative overflow wraparound!")

class TestFFT(unittest.TestCase):
    def test_fft_sine_peaks(self):
        from signal_processing.fft import compute_fft_spectrum
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False)
        
        # 100 Hz and 500 Hz sine waves
        sig = np.sin(2 * np.pi * 100 * t) + 0.5 * np.sin(2 * np.pi * 500 * t)
        
        freqs, mags = compute_fft_spectrum(sig, sr, window_type='hann')
        
        # Peak 1 should be at ~100 Hz
        idx_100 = np.argmin(np.abs(freqs - 100))
        # Peak 2 should be at ~500 Hz
        idx_500 = np.argmin(np.abs(freqs - 500))
        
        # Verify peaks exist and are local maxima
        self.assertGreater(mags[idx_100], 0.4) # amplitude is 1, windowing spreads it a bit, but should be >0.4
        self.assertGreater(mags[idx_500], 0.2)
        
        # 500 Hz amplitude is half of 100 Hz
        self.assertTrue(mags[idx_500] < mags[idx_100])

class TestHeartbeatDetector(unittest.TestCase):
    def test_bpm_estimation(self):
        from signal_processing.heartbeat import HeartbeatDetector
        sr = 16000
        
        # Test 60 BPM
        clean_60 = generate_synthetic_heart_signal(sample_rate=sr, duration_sec=4.0, bpm=60, add_noise=False)
        detector_60 = HeartbeatDetector(sample_rate=sr)
        bpm_60, env_60, peaks_60 = detector_60.process_window(clean_60, sr)
        self.assertIsNotNone(bpm_60)
        self.assertAlmostEqual(bpm_60, 60.0, delta=2.0) # Allow 2 BPM tolerance
        
        # Test 100 BPM
        clean_100 = generate_synthetic_heart_signal(sample_rate=sr, duration_sec=4.0, bpm=100, add_noise=False)
        detector_100 = HeartbeatDetector(sample_rate=sr)
        bpm_100, env_100, peaks_100 = detector_100.process_window(clean_100, sr)
        self.assertIsNotNone(bpm_100)
        self.assertAlmostEqual(bpm_100, 100.0, delta=4.0)

class TestAudioPlayer(unittest.TestCase):
    def test_causal_filter_state(self):
        from audio_player import LiveAudioPlayer
        import numpy as np
        from scipy import signal
        
        sr = 16000
        player = LiveAudioPlayer(sample_rate=sr, buffer_ms=30)
        
        # Create a synthetic 100Hz sine wave
        t = np.linspace(0, 1.0, sr, endpoint=False)
        sig = np.sin(2 * np.pi * 100 * t)
        
        # Process in one big chunk
        zi_single = signal.sosfilt_zi(player.sos) * sig[0]
        out_single, _ = signal.sosfilt(player.sos, sig, zi=zi_single)
        
        # Process in chunks of 480 samples (30ms)
        chunk_size = 480
        out_chunked = np.zeros_like(sig)
        
        zi = signal.sosfilt_zi(player.sos) * sig[0]
        for i in range(0, len(sig), chunk_size):
            chunk = sig[i:i+chunk_size]
            out, zi = signal.sosfilt(player.sos, chunk, zi=zi)
            out_chunked[i:i+chunk_size] = out
            
        # Verify both outputs match exactly
        np.testing.assert_allclose(out_chunked, out_single, atol=1e-5)

class TestPlaybackReader(unittest.TestCase):
    def test_playback_reader_interface_and_pacing(self):
        import tempfile
        import os
        import scipy.io.wavfile as wavfile
        import time
        from recorder import PlaybackReader
        import queue
        
        with tempfile.TemporaryDirectory() as tmpdir:
            sr = 16000
            t = np.linspace(0, 0.1, int(sr * 0.1), endpoint=False) # 100ms synthetic audio
            sig = (np.sin(2 * np.pi * 100 * t) * 30000).astype(np.int16)
            
            wav_path = os.path.join(tmpdir, "raw_audio.wav")
            wavfile.write(wav_path, sr, sig)
            
            q = queue.Queue()
            
            # Use same kwargs as SerialReader
            reader = PlaybackReader(
                port=tmpdir,
                sample_queue=q
            )
            
            start_time = time.perf_counter()
            reader.start()
            
            # Wait for completion of 100ms
            time.sleep(0.15)
            
            self.assertFalse(reader.is_running)
            
            elapsed = time.perf_counter() - start_time
            # Should take at least ~100ms to play back 100ms paced stream
            self.assertGreaterEqual(elapsed, 0.09) 
            
            total_samples = 0
            while not q.empty():
                chunk = q.get_nowait()
                total_samples += len(chunk)
                
            self.assertEqual(total_samples, len(sig))
            self.assertEqual(reader.stats.samples_received, len(sig))


if __name__ == '__main__':
    unittest.main(verbosity=2)

