import sys
import numpy as np
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QTimer
from dashboard import MainWindow

app = QApplication(sys.argv)
dash = MainWindow(port=None)

# Feed 10 seconds of realistic noisy data with heartbeat
t = np.linspace(0, 10.0, 160000, endpoint=False)
clean = np.zeros_like(t)
for beat in range(0, len(t), 16000): # 1 beat per second
    if beat + 1600 < len(t):
        clean[beat:beat+1600] = np.sin(2*np.pi*40*np.arange(1600)/16000) * 12000

dc = 11000
white_noise = np.random.normal(0, 1000, len(t))
raw = (clean + dc + white_noise).astype(np.float32)

def run_test():
    # Push chunks as if from COM
    for i in range(0, len(raw), 512):
        dash._sample_queue.put(raw[i:i+512].tolist())
        dash._update_plot()
        if i % (16000//10) == 0:
            dash._update_dsp()
    
    QTimer.singleShot(2000, app.quit) # wait for DSP thread

QTimer.singleShot(100, run_test)
app.exec_()
