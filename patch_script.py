import os
import numpy as np

with open('diagnose_wavelet.py', 'r', encoding='utf-8') as f:
    src = f.read()

import re

# 1. Replace compare_amplitude
pattern_compare = re.compile(r'def compare_amplitude\(.*?\n    return rms_raw, rms_den, pp_raw, pp_den', re.DOTALL)
new_compare = '''def compare_amplitude(raw: np.ndarray, denoised: np.ndarray, label: str = ""):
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
    
    return rms_raw, rms_den, pp_raw, pp_den'''
src = pattern_compare.sub(new_compare, src)

# 2. Replace plot_three_stage
pattern_plot = re.compile(r'def plot_three_stage\(.*?\n    print\(f"\\n  Three-stage comparison plot saved to: \{out_path\}"\)', re.DOTALL)
new_plot = '''def plot_three_stage(raw: np.ndarray, bpf: np.ndarray, final: np.ndarray,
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
    print(f"\\n  Diagnostic plots saved to: {out_path}")'''
src = pattern_plot.sub(new_plot, src)

with open('diagnose_wavelet.py', 'w', encoding='utf-8') as f:
    f.write(src)
print("Diagnostic patched successfully.")
