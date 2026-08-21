"""
serial_reader.py — Framed Chunked PCM v1 Serial Reader
=======================================================

Parses the ESP32 audio stream using the Framed Chunked PCM v1 protocol and
delivers decoded samples to the rest of the application without blocking it.

Protocol packet structure (all multi-byte fields are little-endian)::

    ┌──────────────────────────────────────────────────────────────────┐
    │ MAGIC       │ 2 B │ 0xAA 0x55 — sync/framing word               │
    │ PKT_TYPE    │ 1 B │ 0x01=SESSION_INFO  0x02=DATA  0x03=END      │
    │ SEQ_NUM     │ 4 B │ uint32_t, wraps at 2³²                       │
    │ PAYLOAD_LEN │ 2 B │ uint16_t — byte length of the payload field  │
    │ PAYLOAD     │ N B │ type-specific (see packet-type docs below)   │
    │ CRC16       │ 2 B │ CRC-16/CCITT (poly 0x1021, init 0xFFFF)     │
    │             │     │ computed over PAYLOAD bytes only             │
    └──────────────────────────────────────────────────────────────────┘

Packet types
------------
0x01  SESSION_INFO  (sent once per session, immediately after 'S' command)
      payload (16 B):
        [0]   version      uint8   protocol version (currently 1)
        [1-4] sample_rate  uint32  samples per second (e.g. 16 000)
        [5]   bit_depth    uint8   effective bit depth (e.g. 16)
        [6]   channels     uint8   audio channels (1 = mono)
        [7-10] device_id   uint32  ESP32 chip-ID
        [11-15] reserved   5 B    zero-padded, reserved for future use

0x02  DATA
      payload: N × int16_t little-endian PCM samples
      (nominal N = 64; i.e. 4 ms of audio at 16 kHz)

0x03  END
      payload (4 B):
        [0-3] total_samples  uint32  cumulative samples sent this session

PC → ESP32 control commands (1 byte over same Serial port)
-----------------------------------------------------------
  b'S'  Start streaming
  b'X'  Stop streaming
  b'R'  Reset / restart

Threading model
---------------
A single daemon thread owns the serial port.  No other code touches the port.
Samples are delivered via:
  1. ``sample_callback(samples: list[int])`` — called from the reader thread;
     **must not block**.
  2. ``sample_queue: queue.Queue`` — put_nowait(); the consumer can read at its
     own pace.

Reconnect policy
----------------
On any SerialException the thread closes the port and retries with exponential
back-off (initial 0.5 s, doubling up to ``reconnect_max_delay`` seconds).
Every failure is logged with ERROR severity — silent failures are not permitted.
"""

from __future__ import annotations

import logging
import queue
import struct
import threading
import time
from dataclasses import dataclass, field
from enum import IntEnum, auto
from typing import Callable, List, Optional

import serial
import serial.tools.list_ports

# ---------------------------------------------------------------------------
# Module-level logger.  Callers configure handlers/levels externally.
# ---------------------------------------------------------------------------
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Protocol constants
# ---------------------------------------------------------------------------
MAGIC: bytes = b'\xAA\x55'

# Byte lengths
_MAGIC_LEN:   int = 2
_HEADER_TAIL: int = 7   # TYPE(1) + SEQ(4) + LEN(2) — bytes after the magic
_HEADER_LEN:  int = _MAGIC_LEN + _HEADER_TAIL
_CRC_LEN:     int = 2

# Sanity guard: reject any claimed payload larger than this (likely mis-sync)
_MAX_PAYLOAD: int = 4096

# Control commands (PC → ESP32)
CMD_START: bytes = b'S'
CMD_STOP:  bytes = b'X'
CMD_RESET: bytes = b'R'


class PktType(IntEnum):
    """Valid values for the PKT_TYPE header field."""
    SESSION_INFO = 0x01
    DATA         = 0x02
    END          = 0x03


# ---------------------------------------------------------------------------
# CRC-16/CCITT — poly 0x1021, init 0xFFFF
# Pre-computed 256-entry lookup table for performance.
# ---------------------------------------------------------------------------

def _build_crc_table() -> List[int]:
    table: List[int] = []
    for byte in range(256):
        crc = byte << 8
        for _ in range(8):
            crc = (crc << 1) ^ 0x1021 if (crc & 0x8000) else (crc << 1)
        table.append(crc & 0xFFFF)
    return table


_CRC_TABLE: List[int] = _build_crc_table()


def crc16_ccitt(data: bytes) -> int:
    """
    Compute CRC-16/CCITT over *data*.

    Parameters
    ----------
    data:
        Raw bytes to checksum.

    Returns
    -------
    int
        16-bit CRC value in the range [0, 65535].
    """
    crc = 0xFFFF
    for byte in data:
        crc = ((crc << 8) ^ _CRC_TABLE[(crc >> 8) ^ byte]) & 0xFFFF
    return crc


# ---------------------------------------------------------------------------
# Public data containers
# ---------------------------------------------------------------------------

@dataclass
class SessionInfo:
    """Metadata parsed from the SESSION_INFO (0x01) packet."""
    version:     int = 0
    sample_rate: int = 0
    bit_depth:   int = 0
    channels:    int = 0
    device_id:   int = 0

    def __str__(self) -> str:
        return (
            f"SessionInfo(v{self.version}, {self.sample_rate} Hz, "
            f"{self.bit_depth}-bit, {self.channels}ch, "
            f"device=0x{self.device_id:08X})"
        )


@dataclass
class ReaderStats:
    """
    Live counters for monitoring reader health.

    All fields are updated from the reader thread; read from any thread
    (reads of individual ints are atomic in CPython).
    """
    packets_received:  int = 0   # total successfully CRC-validated packets
    packets_crc_error: int = 0   # packets discarded due to CRC failure
    packets_dropped:   int = 0   # inferred from sequence-number gaps
    samples_received:  int = 0   # total int16 PCM samples delivered
    reconnect_count:   int = 0   # number of disconnect/reconnect cycles
    bytes_discarded:   int = 0   # bytes thrown away while in HUNT state

    def __str__(self) -> str:
        return (
            f"pkts_ok={self.packets_received} "
            f"crc_err={self.packets_crc_error} "
            f"dropped={self.packets_dropped} "
            f"samples={self.samples_received} "
            f"reconnects={self.reconnect_count} "
            f"hunt_bytes={self.bytes_discarded}"
        )


# ---------------------------------------------------------------------------
# Framing state-machine states
# ---------------------------------------------------------------------------

class _State(IntEnum):
    """Internal states of the byte-level packet framer."""
    HUNT    = auto()   # Scanning for 0xAA 0x55 magic word
    HEADER  = auto()   # Accumulating remaining 7 header bytes
    PAYLOAD = auto()   # Accumulating payload bytes
    CRC     = auto()   # Accumulating 2 CRC bytes then validating


# ---------------------------------------------------------------------------
# SerialReader
# ---------------------------------------------------------------------------

class SerialReader:
    """
    Background serial reader for the Framed Chunked PCM v1 protocol.

    Opens *port* in a dedicated daemon thread, sends the ``S`` (start)
    command, and delivers decoded PCM samples to the caller via callback
    and/or queue.  Handles disconnects with automatic reconnection and
    exponential back-off.

    Parameters
    ----------
    port:
        Serial port name (e.g. ``'COM3'`` on Windows, ``'/dev/ttyUSB0'``
        on Linux/macOS).
    baud_rate:
        Baud rate.  USB-CDC devices ignore this setting at the OS level, but
        PySerial requires a value; 921 600 matches the ESP32 firmware.
    sample_callback:
        Callable invoked from the reader thread each time a DATA packet
        arrives.  Receives ``list[int]`` of raw PCM int16 values.
        **Must not block** — offload heavy work to another thread or queue.
    session_callback:
        Callable invoked once when the SESSION_INFO packet is received.
        Receives a :class:`SessionInfo` instance.
    end_callback:
        Callable invoked when the END packet is received.
        Receives ``total_samples: int`` as reported by the ESP32.
    sample_queue:
        If provided, DATA samples are also placed here via
        ``put_nowait(list[int])``.  A :class:`queue.Full` exception is
        caught and logged (samples are dropped, not the reader).
    reconnect:
        Whether to attempt reconnection after a serial error (default True).
    reconnect_max_delay:
        Upper bound on the exponential back-off delay in seconds (default 30).
    read_timeout:
        PySerial read timeout in seconds.  Controls how often the loop
        checks the stop event (default 1.0 s).

    Examples
    --------
    >>> def on_samples(samples):
    ...     print(len(samples), "new samples")
    ...
    >>> reader = SerialReader(port="COM3", sample_callback=on_samples)
    >>> reader.start()
    >>> # ... application runs ...
    >>> reader.stop()
    """

    def __init__(
        self,
        port:                str,
        baud_rate:           int = 921_600,
        sample_callback:     Optional[Callable[[List[int]], None]] = None,
        session_callback:    Optional[Callable[[SessionInfo], None]] = None,
        end_callback:        Optional[Callable[[int], None]] = None,
        sample_queue:        Optional[queue.Queue] = None,
        reconnect:           bool = True,
        reconnect_max_delay: float = 30.0,
        read_timeout:        float = 1.0,
        boot_settle_time:    float = 2.5,
    ) -> None:
        self._port                = port
        self._baud_rate           = baud_rate
        self._sample_callback     = sample_callback
        self._session_callback    = session_callback
        self._end_callback        = end_callback
        self._sample_queue        = sample_queue
        self._reconnect           = reconnect
        self._reconnect_max_delay = reconnect_max_delay
        self._read_timeout        = read_timeout
        self._boot_settle_time    = boot_settle_time

        self._serial: Optional[serial.Serial] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event: threading.Event = threading.Event()

        # Populated when SESSION_INFO is received
        self.session_info: Optional[SessionInfo] = None
        # Live health counters
        self.stats: ReaderStats = ReaderStats()

        # Framer state — private, reset on each (re)connect
        self._framer_state:   _State    = _State.HUNT
        self._buf:            bytearray = bytearray()
        self._payload:        bytes     = b''
        self._pkt_type:       int       = 0
        self._pkt_seq:        int       = 0
        self._pkt_len:        int       = 0
        self._expected_seq:   Optional[int] = None  # None until first DATA

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """
        Open the serial port and start the background reader thread.

        Safe to call multiple times; subsequent calls while already running
        are ignored with a warning.
        """
        if self._thread is not None and self._thread.is_alive():
            log.warning(
                "SerialReader.start() called while already running — ignored."
            )
            return

        self._stop_event.clear()
        self._reset_framer()

        self._thread = threading.Thread(
            target=self._run,
            name="SerialReaderThread",
            daemon=True,   # exits automatically when the main thread exits
        )
        self._thread.start()
        log.info(
            "SerialReader started — port=%s baud=%d reconnect=%s",
            self._port, self._baud_rate, self._reconnect,
        )

    def stop(self) -> None:
        """
        Signal the reader thread to stop, send the Stop command, and join.

        Blocks for up to 5 seconds waiting for the thread to exit cleanly.
        """
        log.info("SerialReader stopping…")
        self._stop_event.set()

        # Best-effort stop command; may fail if already disconnected
        self._send_command(CMD_STOP)

        if self._thread is not None:
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                log.warning("Reader thread did not exit within 5 s.")
            self._thread = None

        self._close_port()
        log.info("SerialReader stopped. Final stats: %s", self.stats)

    def send_command(self, cmd: bytes) -> bool:
        """
        Send a 1-byte control command to the ESP32.

        Parameters
        ----------
        cmd:
            One of :data:`CMD_START`, :data:`CMD_STOP`, :data:`CMD_RESET`.

        Returns
        -------
        bool
            ``True`` if the byte was written successfully, ``False`` otherwise.
        """
        return self._send_command(cmd)

    @property
    def is_running(self) -> bool:
        """``True`` if the background reader thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def port(self) -> str:
        """The configured serial port name."""
        return self._port

    # ------------------------------------------------------------------
    # Internal — thread lifecycle
    # ------------------------------------------------------------------

    def _run(self) -> None:
        """
        Top-level thread function.

        Wraps :meth:`_read_loop` with reconnect logic and exponential
        back-off.  All exceptions are caught and logged — the thread never
        dies silently.
        """
        delay: float = 0.5

        while not self._stop_event.is_set():
            try:
                self._open_port()
                delay = 0.5           # reset back-off on successful connect
                self._read_loop()

            except serial.SerialException as exc:
                if self._stop_event.is_set():
                    break
                log.error("Serial error on port %s: %s", self._port, exc)
                self._close_port()

                if not self._reconnect:
                    log.error("Reconnect disabled — reader thread exiting.")
                    break

                self.stats.reconnect_count += 1
                log.info(
                    "Reconnect attempt #%d — waiting %.1f s…",
                    self.stats.reconnect_count, delay,
                )
                self._stop_event.wait(timeout=delay)
                delay = min(delay * 2.0, self._reconnect_max_delay)

            except Exception as exc:  # noqa: BLE001
                log.exception(
                    "Unexpected error in reader thread: %s — will attempt reconnect.",
                    exc,
                )
                self._close_port()
                if self._stop_event.is_set() or not self._reconnect:
                    break
                self._stop_event.wait(timeout=delay)
                delay = min(delay * 2.0, self._reconnect_max_delay)

        log.debug("Reader thread exiting cleanly.")

    def _read_loop(self) -> None:
        """
        Inner read loop.

        Reads bytes from the serial port and feeds them one at a time into
        :meth:`_feed_byte`.  Runs until :attr:`_stop_event` is set or a
        :exc:`serial.SerialException` is raised (propagated to :meth:`_run`).
        """
        assert self._serial is not None, "Port must be open before _read_loop()"

        # Settle period: ESP32 resets when serial port opens (DTR/RTS toggle).
        # Wait for bootloader boot log noise to finish before commanding device.
        if self._boot_settle_time > 0:
            log.info(
                "Waiting %.1f s for ESP32 boot/reset cycle to settle on %s…",
                self._boot_settle_time, self._port,
            )
            if self._stop_event.wait(timeout=self._boot_settle_time):
                log.info("Stop event set during boot settle period.")
                return
            log.info("Boot settle period complete for %s.", self._port)

        # Flush any bootloader noise/garbage from the serial input buffer
        try:
            self._serial.reset_input_buffer()
            log.info("Cleared input buffer after boot settle period.")
        except Exception as exc:  # noqa: BLE001
            log.warning("Failed to reset input buffer: %s", exc)

        # Instruct the ESP32 to begin streaming
        self._send_command(CMD_START)
        log.info("Sent START command — ESP32 should begin streaming.")

        diag_bytes = bytearray()
        diag_logged = False

        while not self._stop_event.is_set():
            # Read as many bytes as are waiting, up to 4 kB.
            # serial.read() blocks for up to _read_timeout if nothing is
            # waiting, which is fine — it keeps CPU usage near zero.
            waiting = self._serial.in_waiting or 1
            chunk: bytes = self._serial.read(min(waiting, 4096))

            if not chunk:
                # Timeout with no data — loop back and check stop event
                continue

            if not diag_logged:
                diag_bytes.extend(chunk)
                if len(diag_bytes) >= 64 or self._stop_event.is_set():
                    raw_dump = bytes(diag_bytes[:64])
                    log.info("RAW DIAGNOSTIC (first %d bytes hex): %s", len(raw_dump), raw_dump.hex(' '))
                    print(f"\n[RAW DIAGNOSTIC] First {len(raw_dump)} bytes received on {self._port} (hex):\n{raw_dump.hex(' ')}\nASCII repr: {raw_dump!r}\n")
                    diag_logged = True

            for byte_val in chunk:
                self._feed_byte(byte_val)

    # ------------------------------------------------------------------
    # Internal — serial port management
    # ------------------------------------------------------------------

    def _open_port(self) -> None:
        """Open (or reopen) the serial port and reset the framer."""
        self._close_port()
        self._serial = serial.Serial(
            port=self._port,
            baudrate=self._baud_rate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=self._read_timeout,   # read timeout
            write_timeout=1.0,
            exclusive=True,   # prevent other processes from stealing the port
        )
        self._reset_framer()
        log.info("Serial port %s opened successfully.", self._port)

    def _close_port(self) -> None:
        """Close the serial port if it is currently open."""
        if self._serial is not None and self._serial.is_open:
            try:
                self._serial.close()
                log.debug("Serial port %s closed.", self._port)
            except Exception as exc:  # noqa: BLE001
                log.warning("Error while closing serial port: %s", exc)
        self._serial = None

    def _send_command(self, cmd: bytes) -> bool:
        """
        Write a 1-byte command to the ESP32.

        Returns ``False`` without raising if the port is closed or the write
        fails — the caller decides whether to treat this as an error.
        """
        if self._serial is not None and self._serial.is_open:
            try:
                self._serial.write(cmd)
                self._serial.flush()
                log.debug("Sent command: %r", cmd)
                return True
            except serial.SerialException as exc:
                log.warning("Failed to send command %r: %s", cmd, exc)
        return False

    # ------------------------------------------------------------------
    # Internal — framing state machine
    # ------------------------------------------------------------------

    def _reset_framer(self) -> None:
        """Reset the framer to HUNT state and clear all intermediate buffers."""
        self._framer_state = _State.HUNT
        self._buf          = bytearray()
        self._payload      = b''
        self._pkt_type     = 0
        self._pkt_seq      = 0
        self._pkt_len      = 0
        # Do NOT reset _expected_seq here — we want gap detection across
        # temporary disconnects if the ESP32 continues counting.

    def _feed_byte(self, byte_val: int) -> None:
        """
        Push one byte into the packet framer.

        The framer is a four-state machine:

        HUNT
            Scan the incoming stream byte-by-byte looking for the two-byte
            magic sequence 0xAA 0x55.  Any bytes that are not part of the
            magic are counted as discarded.  Once the magic is seen, advance
            to HEADER.

        HEADER
            Accumulate the next 7 bytes (TYPE + SEQ + PAYLOAD_LEN).  Validate
            that TYPE is a known value and PAYLOAD_LEN is plausible.  On
            failure, re-enter HUNT starting one byte past the failed header
            position so that valid data immediately following is not lost.

        PAYLOAD
            Accumulate exactly PAYLOAD_LEN bytes.  When complete, save as
            ``_payload`` and advance to CRC.

        CRC
            Accumulate 2 bytes.  Compute CRC-16/CCITT over ``_payload``.
            If the CRC matches, dispatch the packet.  If not, log a warning,
            increment the error counter, and return to HUNT.
        """
        if self._framer_state == _State.HUNT:
            self._buf.append(byte_val)

            # Keep only the last 2 bytes; everything older is definitely
            # not the start of a magic word.
            if len(self._buf) > 2:
                self.stats.bytes_discarded += 1
                del self._buf[0]

            if self._buf == bytearray(MAGIC):
                self._buf = bytearray()
                self._framer_state = _State.HEADER
                log.debug("HUNT → HEADER (magic found)")

        elif self._framer_state == _State.HEADER:
            self._buf.append(byte_val)

            if len(self._buf) == _HEADER_TAIL:   # 7 bytes accumulated
                self._pkt_type = self._buf[0]
                self._pkt_seq  = struct.unpack_from('<I', self._buf, 1)[0]
                self._pkt_len  = struct.unpack_from('<H', self._buf, 5)[0]

                known_types = {PktType.SESSION_INFO, PktType.DATA, PktType.END}

                if self._pkt_type not in known_types:
                    log.warning(
                        "Unknown PKT_TYPE=0x%02X at SEQ=%d — mis-sync, "
                        "returning to HUNT.",
                        self._pkt_type, self._pkt_seq,
                    )
                    self._reparse_from_buf()
                    return

                if self._pkt_len > _MAX_PAYLOAD:
                    log.warning(
                        "Implausible PAYLOAD_LEN=%d at SEQ=%d — mis-sync, "
                        "returning to HUNT.",
                        self._pkt_len, self._pkt_seq,
                    )
                    self._reparse_from_buf()
                    return

                log.debug(
                    "HEADER OK: type=0x%02X seq=%d payload_len=%d",
                    self._pkt_type, self._pkt_seq, self._pkt_len,
                )
                self._buf = bytearray()
                self._framer_state = (
                    _State.CRC if self._pkt_len == 0 else _State.PAYLOAD
                )

        elif self._framer_state == _State.PAYLOAD:
            self._buf.append(byte_val)

            if len(self._buf) == self._pkt_len:
                self._payload      = bytes(self._buf)
                self._buf          = bytearray()
                self._framer_state = _State.CRC

        elif self._framer_state == _State.CRC:
            self._buf.append(byte_val)

            if len(self._buf) == _CRC_LEN:
                received_crc = struct.unpack_from('<H', self._buf)[0]
                computed_crc = crc16_ccitt(self._payload)

                if received_crc != computed_crc:
                    log.warning(
                        "CRC mismatch on SEQ=%d type=0x%02X: "
                        "received=0x%04X computed=0x%04X — discarding packet.",
                        self._pkt_seq, self._pkt_type,
                        received_crc, computed_crc,
                    )
                    self.stats.packets_crc_error += 1
                    self._reset_framer()
                    return

                # Valid packet — dispatch and return to HUNT
                self._dispatch_packet(self._pkt_type, self._pkt_seq, self._payload)
                self._reset_framer()

    def _reparse_from_buf(self) -> None:
        """
        On a bad header, save the current buffer tail and re-enter HUNT.

        We skip the first byte of the bad header (it was already "consumed")
        and re-feed the rest — this prevents discarding bytes that happen to
        contain a valid magic sequence beginning at offset 1.
        """
        leftover = bytes(self._buf[1:])
        self._reset_framer()
        for b in leftover:
            self._feed_byte(b)

    # ------------------------------------------------------------------
    # Internal — packet dispatch & handlers
    # ------------------------------------------------------------------

    def _dispatch_packet(
        self,
        pkt_type: int,
        seq:      int,
        payload:  bytes,
    ) -> None:
        """Route a CRC-validated packet to the appropriate handler."""
        self.stats.packets_received += 1

        if pkt_type == PktType.SESSION_INFO:
            self._handle_session_info(payload)
        elif pkt_type == PktType.DATA:
            self._handle_data(seq, payload)
        elif pkt_type == PktType.END:
            self._handle_end(payload)
        else:
            # Guard — should never reach here due to header validation
            log.error("Dispatched unknown packet type 0x%02X — this is a bug.", pkt_type)

    def _handle_session_info(self, payload: bytes) -> None:
        """
        Parse the SESSION_INFO payload and store it in :attr:`session_info`.

        Payload layout (minimum 11 bytes required)::

            [0]    version      uint8
            [1-4]  sample_rate  uint32 LE
            [5]    bit_depth    uint8
            [6]    channels     uint8
            [7-10] device_id    uint32 LE
        """
        _MIN_LEN = 11
        if len(payload) < _MIN_LEN:
            log.error(
                "SESSION_INFO payload is too short (%d B, need %d) — ignoring.",
                len(payload), _MIN_LEN,
            )
            return

        info = SessionInfo(
            version     = payload[0],
            sample_rate = struct.unpack_from('<I', payload, 1)[0],
            bit_depth   = payload[5],
            channels    = payload[6],
            device_id   = struct.unpack_from('<I', payload, 7)[0],
        )
        self.session_info = info
        log.info("SESSION_INFO received: %s", info)

        if self._session_callback is not None:
            try:
                self._session_callback(info)
            except Exception as exc:  # noqa: BLE001
                log.exception("session_callback raised an exception: %s", exc)

    def _handle_data(self, seq: int, payload: bytes) -> None:
        """
        Decode PCM samples, check sequence continuity, and deliver to consumers.
        """
        # --- Sequence-number gap detection ---
        if self._expected_seq is None:
            # First DATA packet; no previous sequence to compare against
            self._expected_seq = seq
            log.debug("First DATA packet at SEQ=%d.", seq)

        elif seq != self._expected_seq:
            # Gap detected — log how many packets we missed
            gap = (seq - self._expected_seq) & 0xFFFF_FFFF
            est_samples_per_pkt = (
                self.session_info.sample_rate // 250
                if self.session_info else 64
            )
            self.stats.packets_dropped += gap
            log.warning(
                "SEQ gap detected: expected %d, got %d "
                "(~%d missing packet(s) ≈ %d samples lost).",
                self._expected_seq, seq,
                gap, gap * est_samples_per_pkt,
            )

        self._expected_seq = (seq + 1) & 0xFFFF_FFFF

        # --- Decode int16_t samples (little-endian) ---
        n_samples, remainder = divmod(len(payload), 2)
        if remainder != 0:
            log.warning(
                "DATA packet SEQ=%d has odd payload length %d — "
                "last byte discarded.",
                seq, len(payload),
            )
        if n_samples == 0:
            log.warning("DATA packet SEQ=%d has empty payload — skipping.", seq)
            return

        samples: List[int] = list(struct.unpack_from(f'<{n_samples}h', payload))
        self.stats.samples_received += n_samples
        log.debug("DATA SEQ=%d: %d samples decoded.", seq, n_samples)

        # --- Deliver samples ---
        if self._sample_queue is not None:
            try:
                self._sample_queue.put_nowait(samples)
            except queue.Full:
                log.warning(
                    "Sample queue is full — dropping %d samples from SEQ=%d.",
                    n_samples, seq,
                )

        if self._sample_callback is not None:
            try:
                self._sample_callback(samples)
            except Exception as exc:  # noqa: BLE001
                log.exception("sample_callback raised an exception: %s", exc)

    def _handle_end(self, payload: bytes) -> None:
        """
        Handle END packet — log session summary and invoke end_callback.
        """
        total_samples: int = 0
        if len(payload) >= 4:
            total_samples = struct.unpack_from('<I', payload)[0]

        delta = abs(total_samples - self.stats.samples_received)
        log.info(
            "END packet received. "
            "ESP32 reports %d samples sent; we received %d (delta=%d).",
            total_samples, self.stats.samples_received, delta,
        )

        if self._end_callback is not None:
            try:
                self._end_callback(total_samples)
            except Exception as exc:  # noqa: BLE001
                log.exception("end_callback raised an exception: %s", exc)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def list_serial_ports() -> List[str]:
    """
    Return a sorted list of available serial port names on this machine.

    Useful for building port-selection UI or CLI auto-detection.
    """
    return sorted(p.device for p in serial.tools.list_ports.comports())
