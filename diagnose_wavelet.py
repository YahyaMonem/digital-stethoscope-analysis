"""
Diagnostic script â€” Phase D: BPF â†’ Wavelet pipeline verification.

Usage:
    python diagnose_wavelet.py [WAV_PATH]

If WAV_PATH is not given, captures CAPTURE_SECONDS of data from COM11.
If WAV_PATH IS given, loads the file directly.

Outputs (all in reports/):
    1. RMS + Peak-to-Peak: raw vs BPF only vs BPF+Wavelet
    2. Per-level wavelet thresholds on the BPF-conditioned signal
       vs. the previous (raw signal) thresholds
    3. Kurtosis of noise segment: raw vs BPF â€” confirms whether
       the impulsive character persists inside 20â€“400 Hz band
    4. Comparison plot: raw / BPF / BPF+Wavelet
    5. Panel wiring verification
"""
import sys
import os
import queue
import time
import threading
import numpy as np
import scipy.io.wavfile as wavfile
import scipy.signal as sp_signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pywt

# Add parent dir so we can import project modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from signal_processing.wavelet import WaveletDenoising
from signal_processing.filters import ButterworthBandpass

SAMPLE_RATE = 16000
CAPTURE_SECONDS = 10.0   # how long to capture from serial if no file given

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 1. Load or capture signal
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def load_wav(path: str) -> np.ndarray:
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data[:, 0]  # mono
    if sr != SAMPLE_RATE:
        print(f"[WARN] WAV sample rate is {sr} Hz, expected {SAMPLE_RATE} Hz. Diagnostics will use {sr} Hz.")
    return data.astype(np.float32), sr

def capture_from_serial(port: str = 'COM11', baud: int = 921600,
                        seconds: float = CAPTURE_SECONDS) -> np.ndarray:
    """Capture live samples from SerialReader, return as float32 array."""
    collected = []
    q = queue.Queue()
    from serial_reader import SerialReader
    reader = SerialReader(port=port, baud_rate=baud, sample_queue=q)
    reader.start()
    deadline = time.time() + seconds
    print(f"[INFO] Capturing {seconds}s from {port}...")
    while time.time() < deadline:
        try:
            chunk = q.get(timeout=0.1)
            collected.extend(chunk)
        except queue.Empty:
            pass
    reader.stop()
    return np.array(collected, dtype=np.float32), SAMPLE_RATE

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 2. Inspect per-level thresholds
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def inspect_wavelet_thresholds(sig: np.ndarray, label: str, wavelet='db6', level=8):
    print(f"\n{'='*60}")
    print(f"  Per-Level Wavelet Thresholds â€” {label}")
    print(f"{'='*60}")
    
    coeffs = pywt.wavedec(sig, wavelet, level=level)
    
    print(f"  {'Lv':>3}  {'Band (Hz)':>20}  {'N coeff':>8}  {'sigma_j':>12}  {'thresh_j':>12}  {'scale':>6}  {'eff_thresh':>12}")
    print(f"  {'-'*3}  {'-'*20}  {'-'*8}  {'-'*12}  {'-'*12}  {'-'*6}  {'-'*12}")
    
    sr = SAMPLE_RATE
    for idx in range(1, len(coeffs)):
        detail_coeff = coeffs[idx]
        detail_level = level - idx + 1  # D8=idx1, D1=idx8
        
        sigma_j = np.median(np.abs(detail_coeff - np.median(detail_coeff))) / 0.6745
        thresh_j = sigma_j * np.sqrt(2 * np.log(max(len(detail_coeff), 2)))
        
        scale = 0.2 if detail_level >= 6 else 1.0
        effective_thresh = thresh_j * scale
        
        # Frequency band (approximate)
        low_hz  = sr / (2 ** (detail_level + 1))
        high_hz = sr / (2 ** detail_level)
        band_str = f"{low_hz:.1f}â€“{high_hz:.1f} Hz"
        
        print(f"  D{detail_level:>1}   {band_str:>20}  {len(detail_coeff):>8}  {sigma_j:>12.4f}  {thresh_j:>12.4f}  {scale:>6.1f}  {effective_thresh:>12.4f}")
    
    return coeffs

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 3. Amplitude comparison
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def compare_amplitude(raw: np.ndarray, denoised: np.ndarray, label: str = ""):
    print(f"\\n{'='*60}")
    print(f"  Amplitude Comparison — {label}")
    print(f"{'='*60}")
    
    rms_raw    = float(np.sqrt(np.mean(raw**2)))
    rms_den    = float(np.sqrt(np.mean(denoised**2)))
    pp_raw     = float(np.max(raw) - np.min(raw))
    pp_den     = float(np.max(denoised) - np.min(denoised))
    peak_raw   = float(np.max(np.abs(raw)))
    peak_den   = float(np.max(np.abs(denoised)))
    
    diff_rms   = rms_raw - rms_den
    pct_change = (diff_rms / rms_raw * 100) if rms_raw > 0 else 0.0
    att_peak   = ((peak_raw - peak_den) / peak_raw * 100) if peak_raw > 0 else 0.0
    
    print(f"  {'Metric':<25} {'Raw':>12}  {'Filtered':>12}  {'Change':>15}")
    print(f"  {'-'*25} {'-'*12}  {'-'*12}  {'-'*15}")
    print(f"  {'RMS Amplitude':<25} {rms_raw:>12.1f}  {rms_den:>12.1f}  {-pct_change:>14.1f}%")
    print(f"  {'Peak Amplitude':<25} {peak_raw:>12.1f}  {peak_den:>12.1f}  {-att_peak:>14.1f}%")
    print(f"  {'Peak-to-Peak':<25} {pp_raw:>12.1f}  {pp_den:>12.1f}  {-(pp_raw-pp_den)/pp_raw*100:>14.1f}%")
    
    if abs(pct_change) < 1.0:
        print(f"\\n  *** ALERT: <1% RMS change — filter is doing almost nothing! ***")
    elif abs(pct_change) < 5.0:
        print(f"\\n  [!] Small RMS change ({pct_change:.1f}%) — minimal suppression.")
    else:
        print(f"\\n  [OK] Measurable suppression detected ({pct_change:.1f}% RMS reduction).")
    
    return rms_raw, rms_den, pp_raw, pp_den

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 4. Noise character analysis
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def analyse_noise_segment(raw: np.ndarray, sr: int, out_dir: str):
    """
    Find the quietest 0.5s window (likely noise floor), compute its
    power spectrum and statistics.
    """
    print(f"\n{'='*60}")
    print(f"  Noise Character Analysis (Quietest 0.5s Segment)")
    print(f"{'='*60}")
    
    hop = int(sr * 0.1)
    win = int(sr * 0.5)
    rms_vals = []
    for start in range(0, len(raw) - win, hop):
        chunk = raw[start:start+win]
        rms_vals.append((float(np.sqrt(np.mean(chunk**2))), start))
    
    rms_vals.sort(key=lambda x: x[0])
    quietest_rms, quietest_start = rms_vals[0]
    
    noise_seg = raw[quietest_start:quietest_start+win]
    print(f"  Segment: sample {quietest_start}â€“{quietest_start+win} "
          f"(t={quietest_start/sr:.2f}sâ€“{(quietest_start+win)/sr:.2f}s)")
    print(f"  Segment RMS:    {quietest_rms:.4f}")
    print(f"  Segment std:    {np.std(noise_seg):.4f}")
    print(f"  Kurtosis:       {float(np.mean((noise_seg/np.std(noise_seg))**4)):.3f}  (Gaussian=3.0)")
    
    # Power spectrum
    freqs, psd = sp_signal.welch(noise_seg, fs=sr, nperseg=1024)
    
    # Identify top-5 frequency peaks in noise PSD
    peak_idx = np.argsort(psd)[::-1][:10]
    dominant = [(freqs[i], psd[i]) for i in peak_idx if psd[i] > np.median(psd) * 5][:5]
    if dominant:
        print(f"\n  Dominant noise frequency peaks:")
        for f, p in dominant:
            print(f"    {f:>8.1f} Hz  PSD={p:.2e}")
    else:
        print(f"\n  No dominant tonal peaks found â€” noise appears broadband.")
    
    # Flatness (ratio of geometric mean to arithmetic mean of PSD)
    psd_clipped = np.clip(psd, 1e-20, None)
    sfm = np.exp(np.mean(np.log(psd_clipped))) / np.mean(psd_clipped)
    print(f"  Spectral Flatness Measure: {sfm:.4f}  "
          f"({'~white noise (broadband)' if sfm > 0.5 else 'tonal/colored noise'})")
    
    # Check for 50/60 Hz hum
    for hum_hz in [50, 60]:
        idx50 = np.argmin(np.abs(freqs - hum_hz))
        local_median = np.median(psd[max(0, idx50-5):idx50+5])
        if psd[idx50] > local_median * 3:
            print(f"  [!] Strong {hum_hz} Hz hum detected (PSD={psd[idx50]:.2e} vs median={local_median:.2e})")
        else:
            print(f"  No significant {hum_hz} Hz hum (PSD={psd[idx50]:.2e} vs local median={local_median:.2e})")
    
    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    axes[0].plot(np.arange(len(noise_seg)) / sr, noise_seg, linewidth=0.5)
    axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel("Amplitude"); axes[0].set_title("Quietest 0.5s Segment (Noise Floor)")
    axes[0].grid(True, alpha=0.3)
    axes[1].semilogy(freqs, psd)
    axes[1].axvspan(20, 400, alpha=0.1, color='green', label='Heart sound band')
    axes[1].set_xlabel("Frequency (Hz)"); axes[1].set_ylabel("PSD"); axes[1].set_title("Noise PSD (Welch)")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(out_dir, "noise_analysis.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\n  Noise analysis plot saved to: {out_path}")
    
    return noise_seg, freqs, psd

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 5. Visual comparison plot
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def plot_comparison(raw: np.ndarray, denoised: np.ndarray, sr: int,
                    out_dir: str, n_sec: float = 3.0):
    n = int(n_sec * sr)
    raw_slice = raw[-n:]
    den_slice = denoised[-n:]
    t = np.linspace(-n_sec, 0, len(raw_slice))
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    axes[0].plot(t, raw_slice, linewidth=0.5, color='steelblue', label='Raw')
    axes[0].set_title("Raw Signal"); axes[0].set_ylabel("Amplitude"); axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(t, den_slice, linewidth=0.5, color='#3fb950', label='Wavelet Denoised')
    axes[1].set_title("Wavelet Denoised Signal"); axes[1].set_ylabel("Amplitude"); axes[1].grid(True, alpha=0.3)
    
    diff = raw_slice.astype(np.float64) - den_slice.astype(np.float64)
    axes[2].plot(t, diff, linewidth=0.5, color='tomato', label='Residual (Raw âˆ’ Denoised)')
    axes[2].set_title(f"Residual (what was removed) â€” RMS={np.sqrt(np.mean(diff**2)):.4f}"); 
    axes[2].set_xlabel("Time (s)"); axes[2].set_ylabel("Amplitude"); axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, "comparison.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\n  Comparison plot saved to: {out_path}")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 6. Synthetic reference thresholds
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def make_synthetic_signal(sr: int = 16000, duration: float = 4.0) -> np.ndarray:
    """Recreate Phase 3/4 synthetic test signal for threshold comparison."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Heart sound: two bursts per beat at 75 BPM
    sig = np.zeros_like(t)
    beat_interval = sr * 60 / 75
    for beat_start in range(0, len(t), int(beat_interval)):
        for onset, dur_ms in [(beat_start, 80), (beat_start + int(0.3*sr), 50)]:
            dur_samp = int(dur_ms * sr / 1000)
            if onset + dur_samp < len(sig):
                env = np.hanning(dur_samp) * 20000
                sig[onset:onset+dur_samp] += env * np.sin(2*np.pi*80*t[onset:onset+dur_samp])
    # Add noise
    noise = np.random.randn(len(t)) * 3000
    # Add 50Hz hum
    noise += 1500 * np.sin(2 * np.pi * 50 * t)
    return (sig + noise).astype(np.float32)

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# 7. Dashboard wiring verification
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def verify_dashboard_wiring():
    print(f"\n{'='*60}")
    print(f"  Dashboard Wiring Verification (Static Code Analysis)")
    print(f"{'='*60}")
    
    dash_path = os.path.join(os.path.dirname(__file__), "dashboard.py")
    with open(dash_path, 'r', encoding='utf-8') as f:
        src = f.read()
    
    # Critical check 1: DSPWorker result feeds denoised_panel
    check1 = "self.denoised_panel.set_data(x=x_axis, y=core_denoised)" in src
    print(f"  [{'OK' if check1 else 'FAIL'}] denoised_panel.set_data receives 'core_denoised' from DSPWorker")
    
    # Critical check 2: raw_panel uses rolling buffer array, NOT wavelet output
    check2 = "self.raw_panel" in src and "core_denoised" not in src.split("raw_panel")[1].split("set_data")[0]
    print(f"  [{'OK' if check2 else 'FAIL'}] raw_panel.set_data is NOT fed 'core_denoised' (would indicate label mix-up)")
    
    # Critical check 3: DSPWorker runs BPF â†’ WaveletDenoising (not just Wavelet alone)
    import dsp_worker
    import inspect
    worker_src = inspect.getsource(dsp_worker.DSPWorker._process)
    check3 = "self.bandpass.process(" in worker_src
    check3b = "self.denoiser.process(" in worker_src
    check4 = "ButterworthBandpass" in inspect.getsource(dsp_worker)
    check4b = "WaveletDenoising" in inspect.getsource(dsp_worker)
    print(f"  [{'OK' if check3 else 'FAIL'}] DSPWorker._process calls self.bandpass.process() [Stage 1: BPF]")
    print(f"  [{'OK' if check3b else 'FAIL'}] DSPWorker._process calls self.denoiser.process() [Stage 2: Wavelet]")
    print(f"  [{'OK' if check4 else 'FAIL'}] DSPWorker imports ButterworthBandpass (sosfiltfilt, zero-phase)")
    print(f"  [{'OK' if check4b else 'FAIL'}] DSPWorker imports WaveletDenoising")

    # Critical check 4: DSPWorker converts buffer to float32
    check5 = "np.float32" in inspect.getsource(dsp_worker)
    print(f"  [{'OK' if check5 else 'FAIL'}] DSPWorker converts buffer to float32 before processing")

    if all([check1, check3, check3b, check4, check4b]):
        print(f"\n  VERDICT: Wiring confirmed correct. Fix D pipeline is active.")
        print(f"           Stage 1 (BPF sosfiltfilt) â†’ Stage 2 (Wavelet) â†’ downstream.")
    else:
        print(f"\n  *** WARNING: Wiring issue detected! Check FAIL items above. ***")

# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Entry point
# â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def plot_three_stage(raw: np.ndarray, bpf: np.ndarray, final: np.ndarray,
                     sr: int, out_dir: str, n_sec: float = 3.0):
    n = int(n_sec * sr)
    t = np.linspace(-n_sec, 0, n)
    r   = raw[-n:]
    b   = bpf[-n:]
    f   = final[-n:]
    
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    
    # 1. OVERLAY PLOT
    axes[0].plot(t, r, linewidth=0.5, color='gray', alpha=0.5, label='Raw')
    axes[0].plot(t, b, linewidth=0.6, color='steelblue', alpha=0.8, label='BPF Only')
    axes[0].plot(t, f, linewidth=0.8, color='green', label='Final (BPF+Wavelet)')
    axes[0].set_title("Overlay Comparison (All Stages)")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # 2. RAW - FINAL RESIDUAL
    res_total = r.astype(np.float64) - f.astype(np.float64)
    axes[1].plot(t, res_total, linewidth=0.4, color='tomato')
    axes[1].set_title(f"Total Residual (Raw − Final) — RMS={np.sqrt(np.mean(res_total**2)):.1f}")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(True, alpha=0.3)
    
    # 3. WAVELET RESIDUAL (BPF - FINAL)
    res_wvlt = b.astype(np.float64) - f.astype(np.float64)
    axes[2].plot(t, res_wvlt, linewidth=0.4, color='purple')
    axes[2].set_title(f"Wavelet Residual (BPF − Final) — RMS={np.sqrt(np.mean(res_wvlt**2)):.1f}")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Amplitude")
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    out_path = os.path.join(out_dir, "overlay_comparison.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\\n  Diagnostic plots saved to: {out_path}")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, "reports")
    os.makedirs(out_dir, exist_ok=True)
    
    # â”€â”€ Load or capture â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if len(sys.argv) > 1 and sys.argv[1].endswith('.wav'):
        wav_path = sys.argv[1]
        print(f"Loading WAV: {wav_path}")
        raw, sr = load_wav(wav_path)
    else:
        rec_dir = os.path.join(script_dir, "recordings")
        sessions = sorted([
            d for d in os.listdir(rec_dir)
            if os.path.isdir(os.path.join(rec_dir, d)) and d.startswith("SESS_")
        ], reverse=True)
        
        if sessions:
            wav_path = os.path.join(rec_dir, sessions[0], "raw_audio.wav")
            print(f"Loading most recent session: {sessions[0]}")
            raw, sr = load_wav(wav_path)
        else:
            print("No saved sessions found. Capturing from COM11...")
            raw, sr = capture_from_serial()
    
    print(f"\nLoaded {len(raw)} samples ({len(raw)/sr:.1f}s at {sr} Hz)")
    
    # Trim to a clean 4.0s block for diagnostics
    diag_len = int(4.0 * sr)
    if len(raw) > diag_len:
        raw_diag = raw[-diag_len:]  # last 4 seconds
    else:
        raw_diag = raw
    
    # â”€â”€ A. Panel wiring verification â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    verify_dashboard_wiring()

    # â”€â”€ B. Build all three pipeline stages â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print(f"\n{'='*60}")
    print(f"  Building Fix D pipeline: Raw -> BPF -> BPF+Wavelet")
    print(f"{'='*60}")

    bpf    = ButterworthBandpass(lowcut=20.0, highcut=400.0, order=4)
    wvlt   = WaveletDenoising(wavelet='db6', level=8)

    bp_filtered = bpf.process(raw_diag.copy(), sr)
    bpf_wavelet = wvlt.process(bp_filtered.copy(), sr)

    print(f"  Stage 1 (BPF)      OK  -- shape {bp_filtered.shape}  dtype {bp_filtered.dtype}")
    print(f"  Stage 2 (Wavelet)  OK  -- shape {bpf_wavelet.shape}  dtype {bpf_wavelet.dtype}")

    # â”€â”€ C. Three-stage amplitude comparison â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    compare_amplitude(raw_diag,    bp_filtered, "RAW vs BPF ONLY")
    compare_amplitude(bp_filtered, bpf_wavelet, "BPF vs BPF+WAVELET (in-band noise removal)")
    compare_amplitude(raw_diag,    bpf_wavelet, "RAW vs FINAL BPF+WAVELET (end-to-end)")

    # â”€â”€ D. Kurtosis before/after BPF â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print(f"\n{'='*60}")
    print(f"  Problem 3 Check: Kurtosis Before vs. After BPF")
    print(f"{'='*60}")
    hop = int(sr * 0.1); win = int(sr * 0.5)
    rms_vals = [(float(np.sqrt(np.mean(raw_diag[s:s+win]**2))), s)
                for s in range(0, len(raw_diag) - win, hop)]
    quietest_start = min(rms_vals, key=lambda x: x[0])[1]
    noise_raw = raw_diag[quietest_start:quietest_start+win].astype(np.float64)
    noise_bpf = bp_filtered[quietest_start:quietest_start+win].astype(np.float64)

    def safe_kurtosis(x):
        s = np.std(x)
        return float(np.mean(((x - np.mean(x)) / s)**4)) if s > 0 else 0.0

    k_raw = safe_kurtosis(noise_raw)
    k_bpf = safe_kurtosis(noise_bpf)
    rms_raw_seg = float(np.sqrt(np.mean(noise_raw**2)))
    rms_bpf_seg = float(np.sqrt(np.mean(noise_bpf**2)))
    std_raw = float(np.std(noise_raw))
    std_bpf = float(np.std(noise_bpf))

    print(f"  Kurtosis of quietest 0.5s segment:")
    print(f"    Raw (DC present):  {k_raw:>12,.1f}  (Gaussian target = 3.0)")
    print(f"    After BPF:         {k_bpf:>12,.1f}")
    print(f"  Noise segment RMS : Raw={rms_raw_seg:.2f}  After BPF={rms_bpf_seg:.2f}")
    print(f"  Noise segment std : Raw={std_raw:.2f}  After BPF={std_bpf:.2f}")

    if k_bpf < 10:
        print(f"\n  [OK] Kurtosis near-Gaussian after BPF -- MAD-sigma estimator is reliable.")
    elif k_bpf < 100:
        print(f"\n  [!] Moderate kurtosis remains ({k_bpf:.1f}) after BPF.")
        print(f"      MAD-sigma somewhat under-estimates noise. Fix B (noise-floor")
        print(f"      reference) would give marginal further improvement.")
    else:
        print(f"\n  [FAIL] High kurtosis persists ({k_bpf:.1f}) inside 20--400 Hz band.")
        print(f"      Problem 3 not resolved by BPF alone. Fix B strongly advised.")

    # â”€â”€ E. Per-level thresholds: BPF-conditioned vs raw vs synthetic â”€â”€â”€â”€
    inspect_wavelet_thresholds(bp_filtered, "BPF-CONDITIONED SIGNAL (Wavelet input after Fix D)")
    inspect_wavelet_thresholds(raw_diag,    "RAW SIGNAL (previous run -- reference)")
    inspect_wavelet_thresholds(make_synthetic_signal(sr=sr), "SYNTHETIC PHASE-3/4 (reference)")

    # â”€â”€ F. Noise character of BPF-conditioned signal â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    analyse_noise_segment(bp_filtered, sr, out_dir)

    # â”€â”€ G. Four-panel comparison plot â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    plot_three_stage(raw_diag, bp_filtered, bpf_wavelet, sr, out_dir)

    print(f"\n{'='*60}")
    print(f"  Fix D diagnostic complete. Check reports/ for updated plots.")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()


