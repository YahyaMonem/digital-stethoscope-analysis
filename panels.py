import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QFormLayout,
    QDateEdit,
)
import datetime

# ---------------------------------------------------------------------------
# Color palette
# ---------------------------------------------------------------------------
C = {
    'bg':           '#0d1117',
    'panel':        '#161b22',
    'panel_border': '#30363d',
    'plot_bg':      '#05080d',
    'waveform':     '#00e676',       
    'waveform_dim': '#006633',
    'grid':         '#0f1f0f',
    'text':         '#c9d1d9',
    'text_dim':     '#6e7681',
    'accent':       '#238636',
    'btn_connect':  '#1f6feb',
    'btn_stop':     '#b91c1c',
    'btn_start':    '#15803d',
    'btn_hover':    '#388bfd',
    'status_ok':    '#3fb950',
    'status_warn':  '#f0883e',
    'status_err':   '#f85149',
    'status_idle':  '#6e7681',
    'metric_val':   '#00e676',
    'metric_warn':  '#f0883e',
    'metric_err':   '#f85149',
}

STYLESHEET = f"""
QMainWindow, QDialog {{ background-color: {C['bg']}; }}
QWidget {{ background-color: {C['bg']}; color: {C['text']}; font-family: "Segoe UI", "Inter", Arial, sans-serif; font-size: 12px; }}
QFrame#panel {{ background-color: {C['panel']}; border: 1px solid {C['panel_border']}; border-radius: 6px; padding: 2px; }}
QLabel#title {{ color: {C['text']}; font-size: 17px; font-weight: bold; letter-spacing: 0.5px; }}
QLabel#subtitle {{ color: {C['text_dim']}; font-size: 10px; letter-spacing: 0.8px; }}
QLabel#metric_val {{ color: {C['metric_val']}; font-size: 18px; font-weight: bold; font-family: "Consolas", "Courier New", monospace; }}
QLabel#metric_lbl {{ color: {C['text_dim']}; font-size: 9px; letter-spacing: 1px; }}
QPushButton {{ background-color: {C['btn_connect']}; color: #ffffff; border: none; border-radius: 5px; padding: 7px 18px; font-weight: bold; font-size: 12px; }}
QPushButton:hover   {{ background-color: {C['btn_hover']}; }}
QPushButton:pressed {{ background-color: #1158c7; }}
QPushButton:disabled {{ background-color: #21262d; color: {C['text_dim']}; }}
QPushButton#start_btn {{ background-color: {C['btn_start']}; min-height: 36px; min-width: 160px; font-size: 13px; }}
QPushButton#start_btn:hover   {{ background-color: #16a34a; }}
QPushButton#start_btn:pressed {{ background-color: #14532d; }}
QPushButton#stop_btn {{ background-color: {C['btn_stop']}; min-height: 36px; min-width: 160px; font-size: 13px; }}
QPushButton#stop_btn:hover   {{ background-color: #dc2626; }}
QPushButton#stop_btn:pressed {{ background-color: #991b1b; }}
QPushButton#small_btn {{ min-width: 70px; padding: 5px 10px; font-size: 11px; background-color: #21262d; border: 1px solid {C['panel_border']}; }}
QPushButton#small_btn:hover {{ background-color: #30363d; }}
QComboBox, QLineEdit, QDateEdit, QTextEdit {{ background-color: #21262d; border: 1px solid {C['panel_border']}; border-radius: 4px; padding: 5px 8px; color: {C['text']}; selection-background-color: {C['btn_connect']}; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background-color: {C['panel']}; border: 1px solid {C['panel_border']}; selection-background-color: {C['btn_connect']}; color: {C['text']}; outline: none; }}
QStatusBar {{ background-color: {C['panel']}; border-top: 1px solid {C['panel_border']}; color: {C['text_dim']}; font-size: 11px; padding: 2px 6px; }}
"""

class MetricCard(QFrame):
    def __init__(self, label: str, initial: str = '—', parent=None) -> None:
        super().__init__(parent)
        self.setObjectName('panel')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(1)

        self._val = QLabel(initial)
        self._val.setObjectName('metric_val')
        self._val.setAlignment(Qt.AlignCenter)

        self._lbl = QLabel(label.upper())
        self._lbl.setObjectName('metric_lbl')
        self._lbl.setAlignment(Qt.AlignCenter)

        layout.addWidget(self._val)
        layout.addWidget(self._lbl)

    def set_value(self, text: str) -> None:
        self._val.setText(text)

    def set_color(self, color: str) -> None:
        self._val.setStyleSheet(
            f'color: {color}; font-size: 18px; font-weight: bold; font-family: "Consolas", monospace;'
        )

    def reset_color(self) -> None:
        self.set_color(C['metric_val'])

class PatientInfoPanel(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('panel')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("PATIENT / SESSION INFO")
        title.setObjectName('metric_lbl')
        layout.addWidget(title)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g. John Doe")
        form.addRow("Name:", self.name_edit)

        self.id_edit = QLineEdit()
        self.id_edit.setPlaceholderText("e.g. PT-12345")
        form.addRow("Patient ID:", self.id_edit)

        self.notes_edit = QTextEdit()
        self.notes_edit.setPlaceholderText("Clinical notes...")
        form.addRow("Notes:", self.notes_edit)

        layout.addLayout(form)
        
    def get_patient_info(self) -> dict:
        return {
            "name": self.name_edit.text().strip(),
            "patient_id": self.id_edit.text().strip(),
            "notes": self.notes_edit.toPlainText().strip()
        }

class PlaybackControlsPanel(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('panel')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("RECORDING & PLAYBACK")
        title.setObjectName('metric_lbl')
        layout.addWidget(title)

        self.listen_btn = QPushButton("🔊 Listen (Live)")
        self.listen_btn.setCheckable(True)
        self.listen_btn.setStyleSheet(
            "QPushButton:checked { background-color: #3fb950; color: #ffffff; }"
            "QPushButton { background-color: #21262d; color: #c9d1d9; }"
        )
        layout.addWidget(self.listen_btn)

        self.rec_btn = QPushButton("⏺ Start Recording")
        self.rec_btn.setCheckable(True)
        self.rec_btn.setStyleSheet(
            "QPushButton:checked { background-color: #e83e8c; color: #ffffff; }"
            "QPushButton { background-color: #21262d; color: #c9d1d9; }"
        )
        layout.addWidget(self.rec_btn)

        self.play_btn = QPushButton("▶ Load & Play")
        self.play_btn.setEnabled(False)
        self.play_btn.setStyleSheet("background-color: #21262d; color: #6e7681;")
        layout.addWidget(self.play_btn)

class WaveformPanel(pg.PlotWidget):
    def __init__(self, title_text: str, color: str, display_seconds: int, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=False)
        self.setBackground(C['plot_bg'])
        self.setTitle(f'<span style="color:{color}; font-size:12px; font-family:Consolas,monospace;">{title_text}</span>')
        
        label_style = {'color': C['text_dim'], 'font-size': '10px'}
        self.setLabel('left', 'Amplitude', **label_style)
        self.setLabel('bottom', 'Time (s)', **label_style)
        
        self.setYRange(-32768, 32767, padding=0.04)
        self.setXRange(-display_seconds, 0.0, padding=0.0)
        self.enableAutoRange(axis='y', enable=False)
        self.enableAutoRange(axis='x', enable=False)
        self.showGrid(x=True, y=True, alpha=0.15)
        
        for axis_name in ('left', 'bottom'):
            ax = self.getAxis(axis_name)
            ax.setPen(pg.mkPen(color=C['text_dim'], width=1))
            ax.setTextPen(pg.mkPen(color=C['text_dim']))

        self.curve = self.plot(pen=pg.mkPen(color=color, width=1))
        
        # Add scatter plot item for heartbeat peaks (empty by default)
        self.peak_scatter = pg.ScatterPlotItem(
            size=10, 
            pen=pg.mkPen(None), 
            brush=pg.mkBrush(255, 77, 77, 200) # Semi-transparent red
        )
        self.addItem(self.peak_scatter)

    def set_data(self, x: np.ndarray, y: np.ndarray):
        self.curve.setData(x=x, y=y)
        
    def set_peaks(self, x: np.ndarray, y: np.ndarray):
        if len(x) > 0:
            self.peak_scatter.setData(x=x, y=y)
        else:
            self.peak_scatter.setData(x=[], y=[])

class FFTPanel(pg.PlotWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=False)
        self.setBackground(C['plot_bg'])
        self.setTitle('<span style="color:#388bfd; font-size:12px; font-family:Consolas,monospace;">FFT SPECTRUM (DENOISED)</span>')
        
        label_style = {'color': C['text_dim'], 'font-size': '10px'}
        self.setLabel('left', 'Magnitude', **label_style)
        self.setLabel('bottom', 'Frequency (Hz)', **label_style)
        
        self.setXRange(0, 1000, padding=0.0)
        self.enableAutoRange(axis='y', enable=True)
        self.enableAutoRange(axis='x', enable=False)
        self.showGrid(x=True, y=True, alpha=0.15)
        
        for axis_name in ('left', 'bottom'):
            ax = self.getAxis(axis_name)
            ax.setPen(pg.mkPen(color=C['text_dim'], width=1))
            ax.setTextPen(pg.mkPen(color=C['text_dim']))
            
        self.curve = self.plot(pen=pg.mkPen(color='#388bfd', width=1.5))

    def set_data(self, x: np.ndarray, y: np.ndarray):
        self.curve.setData(x=x, y=y)

class SpectrogramPanel(pg.PlotWidget):
    def __init__(self, display_seconds: int, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=False)
        self.setBackground(C['plot_bg'])
        self.setTitle('<span style="color:#f0883e; font-size:12px; font-family:Consolas,monospace;">SPECTROGRAM (DENOISED)</span>')
        
        label_style = {'color': C['text_dim'], 'font-size': '10px'}
        self.setLabel('left', 'Frequency (Hz)', **label_style)
        self.setLabel('bottom', 'Time (s)', **label_style)
        
        self.setXRange(-display_seconds, 0.0, padding=0.0)
        self.setYRange(0, 1000, padding=0.0)
        self.enableAutoRange(axis='y', enable=False)
        self.enableAutoRange(axis='x', enable=False)
        self.showGrid(x=True, y=True, alpha=0.15)
        
        for axis_name in ('left', 'bottom'):
            ax = self.getAxis(axis_name)
            ax.setPen(pg.mkPen(color=C['text_dim'], width=1))
            ax.setTextPen(pg.mkPen(color=C['text_dim']))

        self.image = pg.ImageItem()
        self.addItem(self.image)
        colormap = pg.colormap.get('viridis')
        self.image.setColorMap(colormap)
        
        self.display_seconds = display_seconds
        
        # 10 Hz update rate -> columns
        self.n_cols = int(self.display_seconds * 10)
        self.img_array = None

    def add_column(self, col: np.ndarray):
        n_bins = len(col)
        if self.img_array is None or self.img_array.shape != (self.n_cols, n_bins):
            self.img_array = np.zeros((self.n_cols, n_bins), dtype=np.float32)
            
        self.img_array = np.roll(self.img_array, -1, axis=0)
        self.img_array[-1, :] = col
        
        self.image.setImage(self.img_array, autoLevels=False)
        self.image.setLevels([np.min(self.img_array), np.max(self.img_array) + 1e-3])
        self.image.setRect(pg.QtCore.QRectF(-self.display_seconds, 0, self.display_seconds, 1000))
