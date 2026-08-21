import numpy as np
import matplotlib.pyplot as plt
import os
import sys

# Setup paths
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)
out_dir = os.path.join(script_dir, "reports")
os.makedirs(out_dir, exist_ok=True)

from signal_processing.wavelet import WaveletDenoising
from signal_processing.filters import ButterworthBandpass

def generate_synthetic_max9814(sr=16000, duration=4.0):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    
    # 1. Clean heart sounds (simulated as low-freq bursts)
    clean = np.zeros_like(t)
    bpm = 75
    beat_interval = sr * 60 / bpm
    for beat_start in range(0, len(t), int(beat_interval)):
        if beat_start + int(0.1*sr) < len(t):
            # S1
            idx = np.arange(int(0.1*sr))
            clean[beat_start:beat_start+len(idx)] += np.sin(2*np.pi*40*idx/sr) * np.hanning(len(idx)) * 12000
        if beat_start + int(0.35*sr) < len(t):
            # S2
            idx = np.arange(int(0.08*sr))
            clean[beat_start+int(0.25*sr):beat_start+int(0.25*sr)+len(idx)] += np.sin(2*np.pi*60*idx/sr) * np.hanning(len(idx)) * 8000

    # 2. Add DC Offset (~11,000 int16 units)
    dc = 11000.0 * np.ones_like(t)
    
    # 3. Add out-of-band tonal noise (AGC artifact ~ 2.4kHz)
    agc_noise = 2500 * np.sin(2 * np.pi * 2400 * t)
    
    # 4. Add broadband white noise
    white_noise = np.random.normal(0, 1000, len(t))
    
    raw = clean + dc + agc_noise + white_noise
    return raw.astype(np.float32), clean

sr = 16000
raw, clean = generate_synthetic_max9814(sr, 3.0)

# Process pipeline
bpf = ButterworthBandpass(20, 400, order=4)
wvlt = WaveletDenoising(wavelet='db6', level=8)

bpf_out = bpf.process(raw.copy(), sr)
final_out = wvlt.process(bpf_out.copy(), sr)

# Plotting
t = np.linspace(0, 3.0, len(raw))

fig, axes = plt.subplots(3, 1, figsize=(14, 12))

# 1. OVERLAY PLOT
axes[0].plot(t, raw, linewidth=0.5, color='gray', alpha=0.5, label='Raw (DC=11k, + Noise)')
axes[0].plot(t, bpf_out, linewidth=0.6, color='steelblue', alpha=0.8, label='BPF Only (DC & High-Freq Removed)')
axes[0].plot(t, final_out, linewidth=0.8, color='green', label='Final (Wavelet Broadband Cleanup)')
axes[0].set_title("Overlay Comparison (All Stages)")
axes[0].set_ylabel("Amplitude")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 2. RAW - FINAL RESIDUAL
res_total = raw - final_out
axes[1].plot(t, res_total, linewidth=0.4, color='tomato')
axes[1].set_title(f"Total Residual (Raw − Final) — What was removed (RMS={np.sqrt(np.mean(res_total**2)):.1f})")
axes[1].set_ylabel("Amplitude")
axes[1].grid(True, alpha=0.3)

# 3. WAVELET RESIDUAL (BPF - FINAL)
res_wvlt = bpf_out - final_out
axes[2].plot(t, res_wvlt, linewidth=0.4, color='purple')
axes[2].set_title(f"Wavelet Residual (BPF − Final) — In-band noise removed by Wavelet (RMS={np.sqrt(np.mean(res_wvlt**2)):.1f})")
axes[2].set_xlabel("Time (s)")
axes[2].set_ylabel("Amplitude")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
out_path = os.path.join(out_dir, "overlay_comparison.png")
plt.savefig(out_path, dpi=150)
print(f"Saved {out_path}")

# Calculate metrics
rms_raw = np.sqrt(np.mean(raw**2))
rms_final = np.sqrt(np.mean(final_out**2))
peak_raw = np.max(np.abs(raw))
peak_final = np.max(np.abs(final_out))
pp_raw = np.max(raw) - np.min(raw)
pp_final = np.max(final_out) - np.min(final_out)

print("METRICS:")
print(f"RMS: Raw={rms_raw:.1f}, Final={rms_final:.1f}")
print(f"Peak: Raw={peak_raw:.1f}, Final={peak_final:.1f}")
print(f"Peak-to-Peak: Raw={pp_raw:.1f}, Final={pp_final:.1f}")
print(f"Peak Attenuation: {(peak_raw - peak_final)/peak_raw*100:.1f}%")
