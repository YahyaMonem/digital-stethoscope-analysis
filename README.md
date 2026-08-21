# IoT Digital Stethoscope: Heart Analysis Dashboard 🫀

This repository contains the Python-based signal processing pipeline and dashboard for an IoT digital stethoscope prototype. It is designed to interface with an ESP32 microcontroller and a microphone sensor to process, analyze, and visualize heart sounds in real-time.

## 🚀 Overview
The system captures live audio data via serial communication and applies advanced digital signal processing (DSP) techniques. It filters out ambient noise, isolates the heartbeat frequencies, and calculates the Beats Per Minute (BPM) to provide a clear, analytical view of cardiac audio signals.

## ✨ Core Features
*   **Real-Time Serial Reading:** Captures live audio loopback streams from the ESP32 hardware.
*   **Digital Signal Processing (DSP):** Implements custom filtering modules to clean raw audio data.
*   **Wavelet Denoising:** Applies advanced mathematical denoising to isolate actual heartbeat sounds from background interference.
*   **BPM Detection:** Analyzes the processed signal to accurately calculate and log the heart rate.
*   **Interactive Dashboard:** Visualizes raw vs. processed signals and heart rate metrics.

## 🛠️ Tech Stack
*   **Hardware:** ESP32, Microphone Sensor (Code for firmware not included here)
*   **Language:** Python
*   **Signal Processing:** SciPy, PyWavelets (or relevant DSP libraries)
*   **Data Visualization:** Matplotlib / Custom UI elements

## ⚙️ Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YahyaMonem/heart-analysis.git
   cd heart-analysis