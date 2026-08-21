import os
import time
import json
import wave
import queue
import threading
import datetime
import numpy as np
import scipy.io.wavfile as wavfile
from typing import Optional, Callable, List
import logging

from serial_reader import SessionInfo, ReaderStats
from signal_processing.wavelet import WaveletDenoising

log = logging.getLogger(__name__)

class PlaybackReader:
    """
    Emulates SerialReader but sources data from a saved session folder.
    Paces playback to exactly 16kHz to perfectly emulate real-time behavior.
    """
    def __init__(
        self,
        port:                str, # Used as folder_path
        baud_rate:           int = 921_600, # Ignored
        sample_callback:     Optional[Callable[[List[int]], None]] = None,
        session_callback:    Optional[Callable[[SessionInfo], None]] = None,
        end_callback:        Optional[Callable[[int], None]] = None,
        sample_queue:        Optional[queue.Queue] = None,
        reconnect:           bool = True,
        reconnect_max_delay: float = 30.0,
        read_timeout:        float = 1.0
    ):
        self.folder_path = port
        self.sample_callback = sample_callback
        self.session_callback = session_callback
        self.end_callback = end_callback
        self.sample_queue = sample_queue
        
        self.is_running = False
        self._thread = None
        self._stop_event = threading.Event()
        
        self.stats = ReaderStats()
        
        self._session_info = SessionInfo()
        self._session_info.version = 1
        self._session_info.sample_rate = 16000
        self._session_info.bit_depth = 16
        self._session_info.channels = 1
        self._session_info.device_id = 0xFFFF # Mock device

    @property
    def session_info(self) -> Optional[SessionInfo]:
        return self._session_info

    def send_command(self, cmd: bytes) -> bool:
        log.debug(f"PlaybackReader ignoring command: {cmd}")
        return True

    def start(self):
        if self.is_running:
            return
        self.is_running = True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="PlaybackReader")
        self._thread.start()
        log.info(f"PlaybackReader started for {self.folder_path}")

    def stop(self):
        if not self.is_running:
            return
        self.is_running = False
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        log.info("PlaybackReader stopped.")

    def _run(self):
        wav_path = os.path.join(self.folder_path, "raw_audio.wav")
        if not os.path.exists(wav_path):
            log.error(f"Playback file not found: {wav_path}")
            self.is_running = False
            return

        try:
            sr, data = wavfile.read(wav_path)
            self._session_info.sample_rate = sr
            if self.session_callback:
                self.session_callback(self._session_info)
                
            chunk_size = 64
            chunk_duration_sec = chunk_size / float(sr)
            
            total_samples = len(data)
            idx = 0
            
            # Start pacing loop
            next_time = time.perf_counter()
            
            while idx < total_samples and not self._stop_event.is_set():
                end_idx = min(idx + chunk_size, total_samples)
                chunk = data[idx:end_idx].tolist()
                
                # Feed callbacks and queue
                if self.sample_callback:
                    self.sample_callback(chunk)
                if self.sample_queue:
                    try:
                        self.sample_queue.put_nowait(chunk)
                    except queue.Full:
                        pass
                
                self.stats.samples_received += len(chunk)
                self.stats.packets_received += 1
                
                idx = end_idx
                next_time += chunk_duration_sec
                
                sleep_time = next_time - time.perf_counter()
                if sleep_time > 0:
                    time.sleep(sleep_time)
            
            if self.end_callback:
                self.end_callback(self.stats.samples_received)

        except Exception as e:
            log.error(f"PlaybackReader error: {e}")
            
        self.is_running = False


class SessionRecorder:
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.is_recording = False
        self.session_id = ""
        self.folder_path = ""
        self.raw_samples = []
        self.start_time = None

    def start(self) -> str:
        if self.is_recording:
            return self.folder_path
            
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_id = f"SESS_{timestamp}"
        
        # Ensure recordings directory exists
        base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recordings")
        os.makedirs(base_dir, exist_ok=True)
        
        self.folder_path = os.path.join(base_dir, self.session_id)
        os.makedirs(self.folder_path, exist_ok=True)
        print(f"[DEBUG-REC] Created session directory: {self.folder_path}")
        
        self.raw_samples = []
        self.start_time = time.time()
        self.is_recording = True
        log.info(f"Started recording session: {self.session_id}")
        return self.folder_path

    def push_samples(self, samples: List[int]):
        if self.is_recording:
            self.raw_samples.extend(samples)
            print(f"[DEBUG-REC] push_samples received {len(samples)} samples. Total so far: {len(self.raw_samples)}")

    def stop(self, metadata: dict):
        if not self.is_recording:
            return
            
        self.is_recording = False
        duration = time.time() - self.start_time
        
        if not self.raw_samples:
            print("[WARNING] User clicked Stop Recording but no data was captured! Aborting save.")
            log.warning("No samples recorded, cleaning up directory.")
            try:
                os.rmdir(self.folder_path)
            except OSError:
                pass
            return
            
        raw_arr = np.array(self.raw_samples, dtype=np.int16)
        
        # 1. Save Raw Audio
        raw_path = os.path.join(self.folder_path, "raw_audio.wav")
        wavfile.write(raw_path, self.sample_rate, raw_arr)
        
        # 2. Compute and Save Denoised Audio
        log.info("Post-processing denoised audio...")
        try:
            denoiser = WaveletDenoising(wavelet='db6', level=8)
            # Convert to float32 for processing
            float_raw = raw_arr.astype(np.float32)
            denoised = denoiser.process(float_raw, self.sample_rate)
            # Clip and convert back to int16
            denoised_clipped = np.clip(denoised, -32768, 32767).astype(np.int16)
            denoised_path = os.path.join(self.folder_path, "denoised_audio.wav")
            wavfile.write(denoised_path, self.sample_rate, denoised_clipped)
        except Exception as e:
            print(f"[ERROR] Wavelet post-processing failed: {e}")
            import traceback
            traceback.print_exc()
        
        # 3. Save Metadata
        try:
            meta_payload = {
                "session_id": self.session_id,
                "timestamp": datetime.datetime.fromtimestamp(self.start_time).isoformat(),
                "duration_seconds": duration,
                "sample_rate": self.sample_rate,
                "patient_info": metadata.get("patient_info", {}),
                "session_metrics": metadata.get("session_metrics", {}),
                "bpm_series": metadata.get("bpm_series", [])
            }
            
            meta_path = os.path.join(self.folder_path, "metadata.json")
            with open(meta_path, 'w') as f:
                json.dump(meta_payload, f, indent=2)
                
            log.info(f"Session {self.session_id} saved successfully.")
        except Exception as e:
            print(f"[ERROR] Failed to save metadata: {e}")
