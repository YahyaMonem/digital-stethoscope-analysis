import queue
import logging
import numpy as np
import sounddevice as sd
from scipy import signal

log = logging.getLogger(__name__)

class LiveAudioPlayer:
    def __init__(self, sample_rate: int = 16000, buffer_ms: int = 30):
        self.sample_rate = sample_rate
        self.blocksize = int(self.sample_rate * (buffer_ms / 1000.0))
        self.stream = None
        
        # We use an unbounded queue; the reader fills it, we drain it.
        # But we don't want it to grow infinitely if audio is paused, 
        # so we'll clear it on start.
        self.audio_queue = queue.Queue()
        
        # Design Causal Butterworth Band-Pass Filter (20 - 400 Hz)
        nyquist = 0.5 * self.sample_rate
        self.sos = signal.butter(4, [20.0 / nyquist, 400.0 / nyquist], btype='bandpass', output='sos')
        self.zi = None # Filter state
        
        self.is_playing = False
        
    def _audio_callback(self, outdata: np.ndarray, frames: int, time, status: sd.CallbackFlags):
        if status:
            log.warning(f"Audio callback status: {status}")
            
        try:
            # Drain exactly `frames` from the queue
            # Since the serial reader pushes lists of samples, we might have chunks of variable sizes.
            # We need to assemble exactly `frames` samples.
            chunk = np.zeros(frames, dtype=np.float32)
            idx = 0
            
            # Since our internal queue has blocks (lists of int16), we need a leftover buffer 
            # if we don't consume a full block.
            while idx < frames:
                if not hasattr(self, '_leftover') or len(self._leftover) == 0:
                    try:
                        raw_data = self.audio_queue.get_nowait()
                        self._leftover = np.array(raw_data, dtype=np.float32)
                    except queue.Empty:
                        break # Underrun
                        
                take = min(frames - idx, len(self._leftover))
                chunk[idx:idx+take] = self._leftover[:take]
                self._leftover = self._leftover[take:]
                idx += take
                
            # If underrun, fill the rest with zeros (chunk is already initialized with zeros)
            
            # 1. Scale int16 to float32 [-1.0, 1.0]
            # Since int16 range is -32768 to 32767
            chunk = chunk / 32768.0
            
            # 2. Causal filtering with state preservation
            if self.zi is None:
                self.zi = signal.sosfilt_zi(self.sos) * chunk[0]
                
            filtered_chunk, self.zi = signal.sosfilt(self.sos, chunk, zi=self.zi)
            
            # 3. Write to outdata
            # outdata has shape (frames, channels)
            outdata[:, 0] = filtered_chunk
            
        except Exception as e:
            log.error(f"Error in audio callback: {e}")
            outdata.fill(0)
            
    def put_data(self, samples: list):
        if self.is_playing:
            self.audio_queue.put(samples)
            
    def start(self):
        if self.is_playing:
            return True
            
        try:
            # Reset queue and filter state
            self.audio_queue = queue.Queue()
            self._leftover = np.array([], dtype=np.float32)
            self.zi = signal.sosfilt_zi(self.sos) * 0.0 # Initialize to zero state
            
            self.stream = sd.OutputStream(
                samplerate=self.sample_rate,
                blocksize=self.blocksize,
                channels=1,
                dtype='float32',
                callback=self._audio_callback
            )
            self.stream.start()
            self.is_playing = True
            log.info("Live audio playback started.")
            return True
        except Exception as e:
            log.error(f"Failed to start audio playback: {e}")
            self.stream = None
            self.is_playing = False
            return False
            
    def stop(self):
        if not self.is_playing:
            return
            
        self.is_playing = False
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        log.info("Live audio playback stopped.")
