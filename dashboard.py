"""
dashboard.py — Real-time Waveform Dashboard
============================================

Phase 2: Live rolling waveform display built on PyQt5 + pyqtgraph.

Designed as the foundation for the Phase 7 multi-panel dashboard.  All plot
slots and metric cards are factored into dedicated methods so Phase 7 can
extend this file without rewriting it.

Data flow
---------
SerialReader (daemon thread)
    └─→ sample_queue  (thread-safe queue.Queue, put_nowait)
          └─→ _plot_timer.timeout  (Qt main thread, 30 fps)
                └─→ _update_plot()  ← drain queue, extend deque buffer
                      └─→ PlotDataItem.setData()  ← single GPU upload per frame

Threading contract
------------------
Only the Qt main thread reads from ``_buffer`` and updates the plot.
Only the reader thread (via queue) writes new data.  No additional locking
is needed because all buffer mutations happen on the main thread.

SerialReader callbacks (_on_session_info, _on_session_end) are called from
the reader thread.  They emit Qt signals which are queued to the main thread
before any state is mutated, preserving thread safety without explicit locks.
"""

from __future__ import annotations

import collections
import logging
import queue
import time
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from serial_reader import (
    CMD_START,
    CMD_STOP,
    SessionInfo,
    SerialReader,
    list_serial_ports,
)

from panels import C, STYLESHEET, MetricCard, PatientInfoPanel, PlaybackControlsPanel, WaveformPanel, FFTPanel, SpectrogramPanel
from dsp_worker import DSPWorker
from audio_player import LiveAudioPlayer
from recorder import SessionRecorder, PlaybackReader

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Display constants
# ---------------------------------------------------------------------------
DISPLAY_SECONDS:   int   = 5            # rolling window duration
DEFAULT_SAMPLE_RATE: int = 16_000       # assumed until SESSION_INFO arrives
PLOT_FPS:          int   = 30           # target render rate
PLOT_INTERVAL_MS:  int   = 1000 // PLOT_FPS
STATS_INTERVAL_MS: int   = 1_000        # stats card refresh rate


# ---------------------------------------------------------------------------
# MainWindow
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):
    """
    Phase 2 real-time waveform dashboard window.

    This class is the Phase 7 extension point.  To add new panels in Phase 7:
    - Add new ``pg.PlotWidget`` instances inside ``_build_plot_area()``.
    - Add new ``_MetricCard`` instances in ``_build_metrics_bar()``.
    - Add new data pipelines that consume from ``_sample_queue``.

    Parameters
    ----------
    port:
        Pre-selected serial port name.  If ``None``, the user must choose
        one from the GUI dropdown.  The reader is NOT started automatically
        on launch; the user clicks "Connect".
    baud_rate:
        Baud rate passed to :class:`SerialReader` (default 921 600).
    display_seconds:
        Width of the rolling waveform window in seconds (default 5).
    """

    # Signals used to marshal reader-thread callbacks to the Qt main thread.
    # Qt guarantees queued signals are dispatched on the receiver's thread.
    _sig_session_info = pyqtSignal(object)   # payload: SessionInfo
    _sig_session_end  = pyqtSignal(int)      # payload: total_samples

    def __init__(
        self,
        port:            Optional[str] = None,
        baud_rate:       int = 921_600,
        display_seconds: int = DISPLAY_SECONDS,
    ) -> None:
        super().__init__()

        self._port            = port
        self._baud_rate       = baud_rate
        self._display_seconds = display_seconds
        self._reader: Optional[SerialReader] = None

        # Thread-safe channel: reader thread → Qt main thread
        self._sample_queue: queue.Queue = queue.Queue(maxsize=8_000)

        # Rolling sample buffer (main thread only — see module docstring)
        self._buf_size = display_seconds * DEFAULT_SAMPLE_RATE
        self._buffer: collections.deque = collections.deque(
            maxlen=self._buf_size
        )
        # Pre-fill with zeros so the plot shows a flat line on open
        self._buffer.extend(np.zeros(self._buf_size, dtype=np.int16))

        # X-axis: evenly spaced over [-display_seconds, 0]
        self._x_axis = np.linspace(-display_seconds, 0.0, self._buf_size,
                                   dtype=np.float32)

        # Throughput measurement
        self._tp_last_ts: float = time.monotonic()
        self._tp_samples:  int  = 0
        self._live_sps:   float = 0.0

        self._bpm_series: list = []
        self._is_playback = False

        # Wire up cross-thread signals
        self._sig_session_info.connect(self._apply_session_info)
        self._sig_session_end.connect(self._apply_session_end)

        self._setup_ui()
        
        # Setup DSP Worker
        self._dsp_worker = DSPWorker(sample_rate=DEFAULT_SAMPLE_RATE)
        self._dsp_worker.result_ready.connect(self._on_dsp_result)
        self._dsp_worker.start()
        
        # Setup Audio Player
        self._audio_player = LiveAudioPlayer(sample_rate=DEFAULT_SAMPLE_RATE)
        
        # Setup Session Recorder
        self._session_recorder = SessionRecorder(sample_rate=DEFAULT_SAMPLE_RATE)

        self._setup_timers()

        # Pre-populate port combo if a port was passed at startup
        if port:
            self._preselectport(port)

        self._set_status('idle', 'No device connected — select a port and click Connect.')

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        self.setWindowTitle('Digital Stethoscope  —  Live Waveform Monitor')
        self.setMinimumSize(1_200, 800)
        self.resize(1_440, 900)
        self.setStyleSheet(STYLESHEET)

        central = QWidget()
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 6)
        root.setSpacing(8)

        root.addLayout(self._build_header())
        root.addWidget(self._build_connection_bar())
        root.addLayout(self._build_metrics_bar())
        
        # Build 2-column layout for panels
        main_h_layout = QHBoxLayout()
        main_h_layout.setSpacing(8)
        
        # Left Sidebar (Patient Info + Controls)
        sidebar = QVBoxLayout()
        self.playback_controls = PlaybackControlsPanel()
        self.patient_info = PatientInfoPanel()
        sidebar.addWidget(self.patient_info)
        sidebar.addStretch()
        sidebar.addWidget(self.playback_controls)
        main_h_layout.addLayout(sidebar, 1) # 1 part width
        
        # Wire playback and recording buttons
        self.playback_controls.listen_btn.toggled.connect(self._on_listen_toggled)
        self.playback_controls.rec_btn.toggled.connect(self._on_record_toggled)
        
        # Right Area (Grid of Plots)
        from PyQt5.QtWidgets import QGridLayout
        grid = QGridLayout()
        grid.setSpacing(8)
        
        self.raw_panel = WaveformPanel('STAGE 0: RAW WAVEFORM', C['waveform'], self._display_seconds)
        self.bpf_panel = WaveformPanel('STAGE 1: BUTTERWORTH ONLY', '#f0a030', self._display_seconds)
        self.denoised_panel = WaveformPanel('STAGE 2: FILTERED WAVEFORM (WAVELET)', '#3fb950', self._display_seconds)
        self.spec_panel = SpectrogramPanel(self._display_seconds)
        self.fft_panel = FFTPanel()
        
        # 3 columns for waveforms on top
        grid.addWidget(self.raw_panel, 0, 0)
        grid.addWidget(self.bpf_panel, 0, 1)
        grid.addWidget(self.denoised_panel, 0, 2)
        grid.addWidget(self.spec_panel, 1, 0, 1, 2) # span 2 cols
        grid.addWidget(self.fft_panel, 1, 2)
        
        main_h_layout.addLayout(grid, 4) # 4 parts width
        
        root.addLayout(main_h_layout, stretch=1)
        root.addLayout(self._build_controls())

        # Status bar
        sb = self.statusBar()
        self._status_lbl = QLabel()
        sb.addWidget(self._status_lbl, 1)

    def _build_header(self) -> QHBoxLayout:
        row = QHBoxLayout()

        dot = QLabel('⬤')
        dot.setStyleSheet(f'color: {C["waveform"]}; font-size: 14px;')
        dot.setFixedWidth(20)

        title = QLabel('Digital Stethoscope')
        title.setObjectName('title')

        sub = QLabel('LIVE WAVEFORM MONITOR  ·  FRAMED CHUNKED PCM V1')
        sub.setObjectName('subtitle')
        sub.setAlignment(Qt.AlignRight | Qt.AlignVCenter)

        row.addWidget(dot)
        row.addWidget(title)
        row.addStretch()
        row.addWidget(sub)
        return row

    def _build_connection_bar(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName('panel')

        row = QHBoxLayout(frame)
        row.setContentsMargins(12, 6, 12, 6)
        row.setSpacing(8)

        row.addWidget(QLabel('Port:'))

        self._port_combo = QComboBox()
        self._port_combo.setEditable(True)
        self._port_combo.setMinimumWidth(110)
        self._port_combo.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self._refresh_ports()
        row.addWidget(self._port_combo)

        refresh_btn = QPushButton('↻')
        refresh_btn.setObjectName('small_btn')
        refresh_btn.setFixedWidth(32)
        refresh_btn.setToolTip('Refresh port list')
        refresh_btn.clicked.connect(self._refresh_ports)
        row.addWidget(refresh_btn)

        row.addSpacing(10)
        row.addWidget(QLabel('Baud:'))

        self._baud_edit = QLineEdit(str(self._baud_rate))
        self._baud_edit.setMaximumWidth(90)
        row.addWidget(self._baud_edit)

        row.addStretch()
        
        self._load_session_btn = QPushButton("📂 Load Session")
        self._load_session_btn.setObjectName('primary_btn')
        self._load_session_btn.setMinimumHeight(28)
        self._load_session_btn.clicked.connect(self._on_load_session)
        row.addWidget(self._load_session_btn)
        
        row.addSpacing(10)

        self._connect_btn = QPushButton('⚡  Connect')
        self._connect_btn.setObjectName('primary_btn')
        self._connect_btn.clicked.connect(self._on_connect)
        row.addWidget(self._connect_btn)

        self._disconnect_btn = QPushButton('✕  Disconnect')
        self._disconnect_btn.setObjectName('stop_btn')
        self._disconnect_btn.clicked.connect(self._on_disconnect)
        self._disconnect_btn.setEnabled(False)
        row.addWidget(self._disconnect_btn)

        return frame

    def _build_metrics_bar(self) -> QHBoxLayout:
        """
        Phase 7 extension point: add more _MetricCard instances here.
        """
        row = QHBoxLayout()
        row.setSpacing(8)

        self._card_bpm   = MetricCard('BPM', '—')
        self._card_bpm.set_color('#ff4d4d') # Distinct red for BPM
        
        self._card_qual  = MetricCard('Signal Quality', '—')
        self._card_noise = MetricCard('Noise Level', '—')

        self._card_sr    = MetricCard('Sample Rate', '—')
        self._card_live  = MetricCard('Live Rate',   '—')
        self._card_pkts  = MetricCard('Packets',     '0')
        self._card_crc   = MetricCard('CRC Errors',  '0')
        self._card_drops = MetricCard('Drops',       '0')
        self._card_buf   = MetricCard('Buffer Fill', '0%')

        for card in (
            self._card_bpm,
            self._card_qual,
            self._card_noise,
            self._card_sr,
            self._card_live,
            self._card_pkts,
            self._card_crc,
            self._card_drops,
            self._card_buf,
        ):
            row.addWidget(card)

        return row

    # ------------------------------------------------------------------
    # Timers
    # ------------------------------------------------------------------

    def _setup_timers(self) -> None:
        self._plot_timer = QTimer(self)
        self._plot_timer.setInterval(PLOT_INTERVAL_MS)
        self._plot_timer.timeout.connect(self._update_plot)
        self._plot_timer.start()

        self._stats_timer = QTimer(self)
        self._stats_timer.setInterval(STATS_INTERVAL_MS)
        self._stats_timer.timeout.connect(self._update_stats)
        self._stats_timer.start()

        self._dsp_timer = QTimer(self)
        self._dsp_timer.setInterval(100) # 10 Hz
        self._dsp_timer.timeout.connect(self._update_dsp)
        self._dsp_timer.start()

    # ------------------------------------------------------------------
    # Plot update — called by QTimer at 30 fps (MAIN THREAD ONLY)
    # ------------------------------------------------------------------

    def _update_plot(self) -> None:
        """
        Drain the sample queue into the rolling deque, then push one numpy
        array to the GPU via pyqtgraph.

        Batching all inter-frame samples into a single ``setData()`` call is
        critical: at 16 kHz and 30 fps each frame has ~533 new samples.
        """
        new_count = 0
        try:
            while True:
                samples: list = self._sample_queue.get_nowait()
                self._buffer.extend(samples)
                self._on_raw_audio_chunk(samples)
                new_count += len(samples)
        except queue.Empty:
            pass

        if new_count > 0:
            self._tp_samples += new_count
            y = np.array(self._buffer, dtype=np.float32)
            self._curve_data = y # Save for panels that might need it
            
            # Independent scaling for Raw Panel
            y_max = np.max(np.abs(y)) if len(y) > 0 else 1.0
            margin = max(100.0, y_max * 1.15)
            # LOG RAW SCALING
            print(f"[DEBUG-SCALE] Raw Panel: max={y_max:.1f}, margin={margin:.1f}")
            self.raw_panel.setYRange(-margin, margin, padding=0)
            
            self.raw_panel.set_data(x=self._x_axis, y=y)

    # ------------------------------------------------------------------
    # DSP update — called by QTimer at 10 Hz (MAIN THREAD ONLY)
    # ------------------------------------------------------------------

    def _update_dsp(self) -> None:
        """
        Pushes a 4.2s window of data to the background DSP thread.
        """
        sr = DEFAULT_SAMPLE_RATE
        if self._reader and self._reader.session_info:
            sr = self._reader.session_info.sample_rate

        if not self._reader or not self._reader.is_running:
            return

        core_sec = 4.0
        margin_sec = 0.1
        total_sec = core_sec + 2 * margin_sec
        req_samples = int(total_sec * sr)

        if req_samples > self._buf_size:
            req_samples = self._buf_size

        if len(self._buffer) < req_samples:
            return

        y_full = np.array(self._buffer, dtype=np.float32)
        raw_window = y_full[-req_samples:]

        # Push to background thread!
        self._dsp_worker.push_data(raw_window, sr)

    def _on_dsp_result(
        self, 
        core_denoised: np.ndarray, 
        bpm: float, 
        peaks: np.ndarray, 
        f_disp: np.ndarray, 
        m_disp: np.ndarray, 
        noise_level: float, 
        quality: str,
        actual_core_sec: float,
        core_bpf: np.ndarray
    ):
        """
        Slot receiving data from DSPWorker. Updates UI components.
        """
        sr = self._dsp_worker.sample_rate
        
        # 1. Denoised Waveform & Peaks
        # Map core_denoised to time axis [-actual_core_sec, 0]
        x_axis = np.linspace(-actual_core_sec, 0.0, len(core_denoised), dtype=np.float32)
        
        # Independent scaling for BPF Panel
        bpf_max = np.max(np.abs(core_bpf)) if len(core_bpf) > 0 else 1.0
        bpf_margin = max(100.0, bpf_max * 1.15)
        # LOG BPF SCALING
        print(f"[DEBUG-SCALE] BPF Panel: max={bpf_max:.1f}, margin={bpf_margin:.1f}")
        self.bpf_panel.setYRange(-bpf_margin, bpf_margin, padding=0)
        self.bpf_panel.set_data(x=x_axis, y=core_bpf)
        
        # Independent scaling for Wavelet Panel
        den_max = np.max(np.abs(core_denoised)) if len(core_denoised) > 0 else 1.0
        den_margin = max(100.0, den_max * 1.15)
        # LOG WAVELET SCALING
        print(f"[DEBUG-SCALE] Wavelet Panel: max={den_max:.1f}, margin={den_margin:.1f}")
        self.denoised_panel.setYRange(-den_margin, den_margin, padding=0)
        self.denoised_panel.set_data(x=x_axis, y=core_denoised)
        
        if len(peaks) > 0:
            peak_times = -actual_core_sec + (peaks / sr)
            peak_amps = core_denoised[peaks]
            self.denoised_panel.set_peaks(x=peak_times, y=peak_amps)
        else:
            self.denoised_panel.set_peaks(x=np.array([]), y=np.array([]))

        # 2. FFT Spectrum
        self.fft_panel.set_data(x=f_disp, y=m_disp)

        # 3. Spectrogram
        # Convert to dB for visualization
        col_db = 20 * np.log10(m_disp + 1e-3)
        self.spec_panel.add_column(col_db)

        # 4. Update Metrics Cache
        self._latest_bpm = bpm
        self._latest_quality = quality
        self._latest_noise = noise_level
        
        # 5. Track BPM series
        if bpm > 0 and self._reader is not None:
            time_sec = self._reader.stats.samples_received / sr
            self._bpm_series.append({"time_sec": time_sec, "bpm": bpm})

    # ------------------------------------------------------------------
    # Stats update — called by QTimer at 1 Hz (MAIN THREAD ONLY)
    # ------------------------------------------------------------------

    def _update_stats(self) -> None:
        """Refresh metric cards and status bar once per second."""
        # Update DSP Metrics
        if hasattr(self, '_latest_bpm'):
            if self._latest_bpm and self._latest_bpm > 0:
                self._card_bpm.set_value(f'{self._latest_bpm:.0f}')
            else:
                self._card_bpm.set_value('—')
                
            self._card_noise.set_value(f'{self._latest_noise:.1f}%')
            
            self._card_qual.set_value(self._latest_quality)
            if self._latest_quality == 'GOOD':
                self._card_qual.set_color(C['status_ok'])
            elif self._latest_quality == 'FAIR':
                self._card_qual.set_color(C['status_warn'])
            else:
                self._card_qual.set_color(C['status_err'])
                
        # Measure live throughput
        now = time.monotonic()
        elapsed = now - self._tp_last_ts
        if elapsed > 0:
            self._live_sps    = self._tp_samples / elapsed
            self._tp_samples  = 0
            self._tp_last_ts  = now

        if self._reader is None:
            return

        stats = self._reader.stats
        info  = self._reader.session_info

        # Sample rate (from SESSION_INFO if received)
        if info:
            self._card_sr.set_value(f'{info.sample_rate:,} Hz')
        else:
            self._card_sr.set_value('—')

        # Live throughput
        self._card_live.set_value(f'{self._live_sps:,.0f} /s')

        # Packet count
        self._card_pkts.set_value(str(stats.packets_received))

        # CRC errors — highlight in amber if any
        self._card_crc.set_value(str(stats.packets_crc_error))
        if stats.packets_crc_error > 0:
            self._card_crc.set_color(C['metric_warn'])
        else:
            self._card_crc.reset_color()

        # Dropped packets — highlight in red if any
        self._card_drops.set_value(str(stats.packets_dropped))
        if stats.packets_dropped > 0:
            self._card_drops.set_color(C['metric_err'])
        else:
            self._card_drops.reset_color()

        # Buffer fill percentage
        fill_pct = int(100 * len(self._buffer) / self._buf_size)
        self._card_buf.set_value(f'{fill_pct}%')

        # Status bar message
        if not self._reader.is_running:
            self._set_status('err', 'Reader thread exited unexpectedly.')
        elif stats.reconnect_count > 0 and stats.packets_received == 0:
            self._set_status(
                'warn',
                f'Reconnecting… (attempt #{stats.reconnect_count})  '
                f'Port: {self._port}',
            )
        elif stats.packets_received > 0:
            self._set_status(
                'ok',
                f'Streaming  ·  {self._live_sps:,.0f} smp/s  ·  '
                f'{stats.packets_received:,} pkts received  ·  '
                f'CRC err: {stats.packets_crc_error}  ·  '
                f'Drops: {stats.packets_dropped}  ·  '
                f'Port: {self._port}',
            )
        else:
            self._set_status('warn', f'Connected to {self._port} — waiting for data…')

    # ------------------------------------------------------------------
    # Button handlers (MAIN THREAD)
    # ------------------------------------------------------------------

    def _on_connect(self) -> None:
        """Validate inputs, create SerialReader, and start it."""
        port = self._port_combo.currentText().strip()
        if not port or port.startswith('('):
            self._set_status('err', 'Please select or type a valid port name.')
            return

        try:
            baud = int(self._baud_edit.text().strip())
        except ValueError:
            self._set_status('err', 'Baud rate must be an integer.')
            return

        self._teardown_reader()   # stop any previous reader cleanly

        self._port      = port
        self._baud_rate = baud

        self._is_playback = False
        self._bpm_series = []

        self._reader = SerialReader(
            port             = port,
            baud_rate        = baud,
            sample_queue     = self._sample_queue,
            sample_callback  = self._on_raw_audio_chunk,       # feed audio/recorder
            session_callback = self._thread_on_session_info,   # reader thread
            end_callback     = self._thread_on_session_end,    # reader thread
            reconnect        = True,
            reconnect_max_delay = 30.0,
        )
        self._reader.start()

        self._connect_btn.setEnabled(False)
        self._disconnect_btn.setEnabled(True)
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(True)
        self._set_status('warn', f'Connecting to {port} @ {baud:,} baud…')
        log.info("SerialReader started on %s.", port)

    def _on_load_session(self) -> None:
        """Open a directory dialogue to load a previous session for playback."""
        from PyQt5.QtWidgets import QFileDialog
        
        base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")
        folder_path = QFileDialog.getExistingDirectory(self, "Select Session Folder", base_dir)
        if not folder_path:
            return
            
        self._teardown_reader()
        
        self._is_playback = True
        self._bpm_series = []
        self._port = os.path.basename(folder_path)
        
        self._reader = PlaybackReader(
            port             = folder_path,
            sample_queue     = self._sample_queue,
            sample_callback  = self._on_raw_audio_chunk,       # feed audio
            session_callback = self._thread_on_session_info,   # reader thread
            end_callback     = self._thread_on_session_end,    # reader thread
        )
        self._reader.start()

        self._connect_btn.setEnabled(False)
        self._load_session_btn.setEnabled(False)
        self._disconnect_btn.setEnabled(True)
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(True)
        self._set_status('ok', f'Loaded session: {self._port}')
        log.info(f"PlaybackReader started for {self._port}")

    def _on_disconnect(self) -> None:
        """Stop the reader and reset the UI to idle state."""
        self._teardown_reader()
        self._connect_btn.setEnabled(True)
        self._load_session_btn.setEnabled(True)
        self._disconnect_btn.setEnabled(False)
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(False)
        # Reset metric cards
        for card in (
            self._card_sr, self._card_live, self._card_pkts,
            self._card_crc, self._card_drops,
        ):
            card.set_value('—')
            card.reset_color()
        # Stop audio if it was running
        self._audio_player.stop()
        self.playback_controls.listen_btn.setChecked(False)

        self._set_status('idle', 'Disconnected.')
        log.info("Reader disconnected by user.")

    def _on_listen_toggled(self, checked: bool) -> None:
        if checked:
            success = self._audio_player.start()
            if not success:
                self.playback_controls.listen_btn.setChecked(False)
                self._set_status('err', 'Failed to start audio playback device.')
        else:
            self._audio_player.stop()

    def _on_raw_audio_chunk(self, samples: list) -> None:
        self._audio_player.put_data(samples)
        self._session_recorder.push_samples(samples)

    def _on_record_toggled(self, checked: bool) -> None:
        if checked:
            if self._is_playback:
                self._set_status('err', 'Cannot record while playing back a session.')
                self.playback_controls.rec_btn.setChecked(False)
                return
                
            session_path = self._session_recorder.start()
            self._bpm_series = [] # Reset for recording session
            self._set_status('ok', f'Recording to {os.path.basename(session_path)}...')
            self.playback_controls.rec_btn.setText("⏹ Stop Recording")
        else:
            self._set_status('warn', 'Processing denoised audio and saving metadata...')
            # Process metadata
            metadata = {
                "patient_info": self.patient_info.get_patient_info(),
                "session_metrics": {
                    "average_bpm": self._card_bpm.val_lbl.text(),
                    "overall_signal_quality": self._card_qual.val_lbl.text()
                },
                "bpm_series": self._bpm_series
            }
            # Run stop synchronously (which generates the denoised WAV)
            self._session_recorder.stop(metadata)
            self._set_status('ok', 'Recording saved.')
            self.playback_controls.rec_btn.setText("⏺ Start Recording")

    def _on_start_streaming(self) -> None:
        """
        Send the 'S' (Start) command to the ESP32.

        Matches the ESP32 protocol command channel: b'S' = Start streaming.
        """
        if self._reader is not None:
            sent = self._reader.send_command(CMD_START)
            if sent:
                self._set_status('warn', 'Start command sent — waiting for stream…')
                log.info("START command sent.")
            else:
                self._set_status('err', 'Failed to send Start command — not connected?')

    def _on_stop_streaming(self) -> None:
        """
        Send the 'X' (Stop) command to the ESP32.

        The SerialReader stays connected and keeps retrying — only the ESP32
        stops sending data.  Click Connect + Start Streaming to resume.
        """
        if self._reader is not None:
            sent = self._reader.send_command(CMD_STOP)
            if sent:
                self._set_status('ok', 'Stop command sent.  Click Start Streaming to resume.')
                log.info("STOP command sent.")
            else:
                self._set_status('err', 'Failed to send Stop command — not connected?')

    def _build_controls(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(14)
        row.setContentsMargins(0, 4, 0, 0)

        self._start_btn = QPushButton('▶   Start Streaming')
        self._start_btn.setObjectName('start_btn')
        self._start_btn.setEnabled(False)
        self._start_btn.clicked.connect(self._on_start_streaming)

        self._stop_btn = QPushButton('■   Stop Streaming')
        self._stop_btn.setObjectName('stop_btn')
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._on_stop_streaming)

        row.addStretch()
        row.addWidget(self._start_btn)
        row.addWidget(self._stop_btn)
        row.addStretch()

        return row

    # ------------------------------------------------------------------
    # Reader-thread callbacks → Qt signal bridge
    # ------------------------------------------------------------------

    def _thread_on_session_info(self, info: SessionInfo) -> None:
        """
        Called from the SerialReader daemon thread.

        Emits a queued signal so ``_apply_session_info`` runs on the main
        thread where it is safe to touch Qt widgets and numpy arrays.
        """
        self._sig_session_info.emit(info)

    def _thread_on_session_end(self, total_samples: int) -> None:
        """Called from the SerialReader daemon thread."""
        self._sig_session_end.emit(total_samples)

    @pyqtSlot(object)
    def _apply_session_info(self, info: SessionInfo) -> None:
        """
        Main-thread handler for SESSION_INFO.
        """
        log.info("SESSION_INFO applied on main thread: %s", info)
        
        # Update audio player sample rate
        self._audio_player.sample_rate = info.sample_rate
        self._audio_player.blocksize = int(info.sample_rate * 30 / 1000.0)
        
        actual_size = self._display_seconds * info.sample_rate

        if actual_size != self._buf_size:
            log.info(
                "Resizing rolling buffer: %d → %d samples (%d s × %d Hz).",
                self._buf_size, actual_size, self._display_seconds, info.sample_rate,
            )
            self._buf_size = actual_size
            old_data = list(self._buffer)
            self._buffer = collections.deque(
                old_data[-actual_size:] if len(old_data) >= actual_size
                else old_data,
                maxlen=actual_size,
            )
            # Pad to full size so setData() always receives the right length
            while len(self._buffer) < self._buf_size:
                self._buffer.appendleft(0)

            self._x_axis = np.linspace(
                -self._display_seconds, 0.0, self._buf_size, dtype=np.float32
            )
            # Extend fixed x/y range on plot
            self._plot_widget.setXRange(-self._display_seconds, 0.0, padding=0.0)

    @pyqtSlot(int)
    def _apply_session_end(self, total_samples: int) -> None:
        log.info("Session END received. ESP32 total: %d", total_samples)
        self._set_status('ok', f'Session ended — ESP32 sent {total_samples:,} samples total.')

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _refresh_ports(self) -> None:
        """Repopulate the port combo with currently available serial ports."""
        current = self._port_combo.currentText()
        self._port_combo.clear()
        ports = list_serial_ports()
        if ports:
            self._port_combo.addItems(ports)
            idx = self._port_combo.findText(current)
            if idx >= 0:
                self._port_combo.setCurrentIndex(idx)
        else:
            self._port_combo.addItem('(no ports found)')
        log.debug("Ports refreshed: %s", ports)

    def _preselectport(self, port: str) -> None:
        """Pre-select a port in the combo, adding it if not listed."""
        idx = self._port_combo.findText(port)
        if idx >= 0:
            self._port_combo.setCurrentIndex(idx)
        else:
            self._port_combo.addItem(port)
            self._port_combo.setCurrentText(port)

    def _teardown_reader(self) -> None:
        """Stop the active SerialReader (if any) and drain the sample queue."""
        if self._reader is not None:
            self._reader.stop()
            self._reader = None
        # Drain any leftover samples from the dead reader
        while not self._sample_queue.empty():
            try:
                self._sample_queue.get_nowait()
            except queue.Empty:
                break

    def _set_status(self, level: str, message: str) -> None:
        """Update status bar text with colour-coded severity indicator."""
        color = {
            'ok':   C['status_ok'],
            'warn': C['status_warn'],
            'err':  C['status_err'],
            'idle': C['status_idle'],
        }.get(level, C['status_idle'])

        self._status_lbl.setText(message)
        self._status_lbl.setStyleSheet(f'color: {color}; font-size: 11px;')

    # ------------------------------------------------------------------
    # Window lifecycle
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:  # noqa: N802
        """Cleanly stop timers and reader before the window closes."""
        log.info("Window close event — shutting down.")
        self._plot_timer.stop()
        self._stats_timer.stop()
        self._teardown_reader()
        self._audio_player.stop()
        self._dsp_worker.stop()
        super().closeEvent(event)
