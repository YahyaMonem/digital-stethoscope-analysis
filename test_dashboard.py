"""Simulated end-to-end test for Phase 2 dashboard (no hardware required)."""
import sys, os, math, queue
os.environ['QT_QPA_PLATFORM'] = 'offscreen'

from PyQt5.QtWidgets import QApplication
app = QApplication(sys.argv)

from dashboard import MainWindow
from serial_reader import SessionInfo
import numpy as np

w = MainWindow(port=None)

# 1. Simulate SESSION_INFO
fake_info = SessionInfo(version=1, sample_rate=16000, bit_depth=16, channels=1, device_id=0xDEADBEEF)
w._apply_session_info(fake_info)
assert w._buf_size == 5 * 16000, f"buf_size wrong: {w._buf_size}"
assert w._x_axis.shape == (80000,), f"x_axis shape wrong: {w._x_axis.shape}"
print(f"[OK] SESSION_INFO applied: buf_size={w._buf_size:,}, x_axis={w._x_axis.shape}")

# 2. Inject 50 synthetic PCM packets (60 Hz sine, like a heartbeat harmonic)
N_PACKETS, SPP = 50, 64
for pkt in range(N_PACKETS):
    t0 = pkt * SPP / 16000.0
    samples = [int(30000 * math.sin(2 * math.pi * 60 * (t0 + i / 16000.0))) for i in range(SPP)]
    w._sample_queue.put_nowait(samples)
print(f"[OK] Injected {N_PACKETS} packets ({N_PACKETS*SPP} samples) into queue")

# 3. Drive the plot update — drains queue, fills buffer, calls setData()
w._update_plot()
assert w._sample_queue.empty(), "Queue should be empty after _update_plot()"
print(f"[OK] _update_plot() drained queue; buffer len={len(w._buffer):,}")

# 4. Verify synthetic signal is in the buffer (not all zeros)
buf_arr = np.array(w._buffer)
assert buf_arr.max() > 10000, f"Expected signal, got max={buf_arr.max()}"
print(f"[OK] Buffer contains signal: min={buf_arr.min()}, max={buf_arr.max()}")

# 5. Stats update without reader (must not crash)
w._update_stats()
print("[OK] _update_stats() with reader=None did not crash")

# 6. Button state when not connected
assert not w._start_btn.isEnabled(), "Start btn should be disabled"
assert not w._stop_btn.isEnabled(),  "Stop btn should be disabled"
assert not w._disconnect_btn.isEnabled(), "Disconnect btn should be disabled"
assert w._connect_btn.isEnabled(), "Connect btn should be enabled"
print("[OK] Button states correct when disconnected")

# 7. Status bar has text
status = w._status_lbl.text()
assert len(status) > 0, "Status bar is empty"
print(f"[OK] Status bar: '{status}'")

# 8. closeEvent does not crash (timers stop, reader=None safe)
w.close()
print("[OK] closeEvent() completed without error")

print()
print("=" * 50)
print("  Phase 2 simulation test: ALL CHECKS PASSED")
print("=" * 50)
sys.exit(0)
