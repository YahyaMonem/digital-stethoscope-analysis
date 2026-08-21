import numpy as np
import pandas as pd
from tabulate import tabulate

from signal_processing.filters import ButterworthBandpass
from signal_processing.wavelet import WaveletDenoising
from signal_processing.spectral import SpectralSubtraction
from signal_processing.adaptive import AdaptiveLMS
from signal_processing.quality import snr_improvement, measure_periodicity, heart_sound_preservation, measure_processing_time

def generate_custom_noisy_signal(
    sample_rate: int = 16000, 
    duration_sec: float = 3.0, 
    bpm: int = 60,
    noise_level: float = 1500.0,
    hum_level: float = 2000.0
):
    """
    Generates a clean synthetic heart-sound-like signal and a noisy version 
    with configurable noise and hum levels.
    """
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    sig = np.zeros_like(t)
    
    beat_interval = 60.0 / bpm
    
    for beat_idx in range(int(duration_sec / beat_interval) + 1):
        t_s1 = beat_idx * beat_interval
        t_s2 = t_s1 + 0.35
        
        s1_mask = (t >= t_s1) & (t < t_s1 + 0.1)
        if np.any(s1_mask):
            t_local = t[s1_mask] - t_s1
            envelope = np.exp(-t_local * 30)
            sig[s1_mask] += np.sin(2 * np.pi * 50 * t_local) * envelope
            
        s2_mask = (t >= t_s2) & (t < t_s2 + 0.05)
        if np.any(s2_mask):
            t_local = t[s2_mask] - t_s2
            envelope = np.exp(-t_local * 60)
            sig[s2_mask] += 0.8 * np.sin(2 * np.pi * 100 * t_local) * envelope
            
    clean_sig = sig * 10000
    
    noise = np.random.normal(0, noise_level, size=len(t)) if noise_level > 0 else 0
    hum = hum_level * np.sin(2 * np.pi * 50 * t) if hum_level > 0 else 0
    
    noisy_sig = clean_sig + noise + hum
    return clean_sig.astype(np.int16), noisy_sig.astype(np.int16)

def run_comparison():
    sr = 16000
    
    conditions = [
        {"name": "Low Noise + 50Hz Hum", "noise_level": 500.0, "hum_level": 2000.0},
        {"name": "High White Noise Only", "noise_level": 3000.0, "hum_level": 0.0},
        {"name": "High Noise + 50Hz Hum", "noise_level": 3000.0, "hum_level": 2000.0}
    ]
    
    methods = [
        ("Butterworth", ButterworthBandpass(lowcut=20.0, highcut=400.0, order=4)),
        ("Wavelet", WaveletDenoising(wavelet='db6', level=8)),
        ("Spectral Subtraction", SpectralSubtraction(noise_profile_ms=100.0)),
        ("Adaptive LMS", AdaptiveLMS(filter_order=32, step_size=0.05, delay_samples=64))
    ]
    
    results = []
    
    for cond in conditions:
        print(f"Generating signal for condition: {cond['name']}...")
        # Fix random seed for consistent comparison across methods for the same condition
        np.random.seed(42)
        clean_sig, noisy_sig = generate_custom_noisy_signal(
            sample_rate=sr, 
            noise_level=cond["noise_level"], 
            hum_level=cond["hum_level"]
        )
        
        # Measure clean/noisy baselines
        clean_periodicity = measure_periodicity(clean_sig, sr)
        noisy_periodicity = measure_periodicity(noisy_sig, sr)
        
        for method_name, method in methods:
            # Denoise
            denoised_sig = method.process(noisy_sig, sr)
            
            # Metrics
            snr_imp = snr_improvement(clean_sig, noisy_sig, denoised_sig)
            periodicity = measure_periodicity(denoised_sig, sr)
            preservation = heart_sound_preservation(clean_sig, denoised_sig, sr)
            proc_time = measure_processing_time(method, noisy_sig, sr, iterations=3)
            
            results.append({
                "Condition": cond["name"],
                "Method": method_name,
                "SNR Improv (dB)": f"{snr_imp:+.2f}",
                "Periodicity (0-1)": f"{periodicity:.3f}",
                "Env. Preserv (NCC)": f"{preservation:.3f}",
                "Time (ms)": f"{proc_time:.1f}"
            })
            
        # Add baseline context
        results.append({
            "Condition": cond["name"],
            "Method": "-- NOISY BASELINE --",
            "SNR Improv (dB)": "0.00",
            "Periodicity (0-1)": f"{noisy_periodicity:.3f}",
            "Env. Preserv (NCC)": f"{heart_sound_preservation(clean_sig, noisy_sig, sr):.3f}",
            "Time (ms)": "-"
        })
        results.append({
            "Condition": cond["name"],
            "Method": "-- CLEAN TRUTH --",
            "SNR Improv (dB)": "-",
            "Periodicity (0-1)": f"{clean_periodicity:.3f}",
            "Env. Preserv (NCC)": "1.000",
            "Time (ms)": "-"
        })
            
    # Format as table
    df = pd.DataFrame(results)
    
    print("\n\n" + "="*80)
    print("PHASE 4: DENOISING METHODS COMPARISON REPORT")
    print("="*80 + "\n")
    
    for cond in conditions:
        cond_name = cond["name"]
        print(f"### Condition: {cond_name}\n")
        cond_df = df[df["Condition"] == cond_name].drop(columns=["Condition"])
        print(tabulate(cond_df, headers='keys', tablefmt='pipe', showindex=False))
        print("\n")

if __name__ == "__main__":
    run_comparison()
