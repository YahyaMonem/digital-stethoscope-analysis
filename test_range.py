import sys
from PyQt5.QtWidgets import QApplication
import numpy as np
import pyqtgraph as pg
import time

from panels import WaveformPanel

app = QApplication(sys.argv)
panel = WaveformPanel("Test", "#ffffff", 10)

# Simulate what dashboard.py does
raw_y = np.random.randn(100) * 1000 + 11000 # amplitude 1000, offset 11k
y_max = np.max(np.abs(raw_y))
margin = max(100.0, y_max * 1.15)

panel.setYRange(-margin, margin, padding=0)
range_raw = panel.viewRect()

print(f"Raw panel margin applied: {margin}")
print(f"Raw panel actual viewRect: {range_raw}")

# BPF panel
bpf_y = np.random.randn(100) * 1000
bpf_panel = WaveformPanel("Test", "#ffffff", 10)
bpf_max = np.max(np.abs(bpf_y))
bpf_margin = max(100.0, bpf_max * 1.15)
bpf_panel.setYRange(-bpf_margin, bpf_margin, padding=0)
range_bpf = bpf_panel.viewRect()

print(f"BPF panel margin applied: {bpf_margin}")
print(f"BPF panel actual viewRect: {range_bpf}")

# Wait, if pyqtgraph's GUI isn't "shown", viewRect might not be updated?
bpf_panel.show()
QApplication.processEvents()
range_bpf_after = bpf_panel.viewRect()
print(f"BPF panel actual viewRect after show: {range_bpf_after}")
