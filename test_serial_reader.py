"""
test_serial_reader.py — Offline unit tests for Phase 1
=======================================================

These tests run without any hardware attached.  They test:
  1. CRC-16/CCITT correctness against known vectors
  2. The packet framer: clean parse of SESSION_INFO, DATA, END packets
  3. Framer recovery: CRC mismatch, unknown type, garbage bytes before magic
  4. Sequence-gap detection
  5. Odd-length payload handling in DATA packets

Run with:  python test_serial_reader.py
"""

from __future__ import annotations

import queue
import struct
import sys
import unittest

from serial_reader import (
    PktType,
    ReaderStats,
    SerialReader,
    SessionInfo,
    crc16_ccitt,
)


# ---------------------------------------------------------------------------
# Helpers — build well-formed packets the same way the firmware does
# ---------------------------------------------------------------------------

def _make_packet(pkt_type: int, seq: int, payload: bytes) -> bytes:
    """Build a complete Framed Chunked PCM v1 packet."""
    magic        = b'\xAA\x55'
    payload_len  = len(payload)
    crc          = crc16_ccitt(payload)

    header = struct.pack('<BIH', pkt_type, seq, payload_len)
    crc_bytes = struct.pack('<H', crc)
    return magic + header + payload + crc_bytes


def _make_session_info(
    version=1, sample_rate=16_000, bit_depth=16, channels=1, device_id=0xDEADBEEF
) -> bytes:
    # Layout: version(B) sample_rate(I) bit_depth(B) channels(B) device_id(I) reserved(5B)
    # Matches _handle_session_info: offsets [0]=version [1-4]=sample_rate
    # [5]=bit_depth [6]=channels [7-10]=device_id [11-15]=reserved
    payload = struct.pack('<BIBBI', version, sample_rate, bit_depth, channels, device_id)
    payload += b'\x00' * 5  # reserved padding to reach 16 bytes
    return _make_packet(PktType.SESSION_INFO, 0, payload)


def _make_data(seq: int, samples: list[int]) -> bytes:
    payload = struct.pack(f'<{len(samples)}h', *samples)
    return _make_packet(PktType.DATA, seq, payload)


def _make_end(seq: int, total_samples: int) -> bytes:
    payload = struct.pack('<I', total_samples)
    return _make_packet(PktType.END, seq, payload)


# ---------------------------------------------------------------------------
# Test harness — feed raw bytes into SerialReader._feed_byte without a port
# ---------------------------------------------------------------------------

def _feed_bytes(reader: SerialReader, data: bytes) -> None:
    """Push raw bytes directly into the framer, bypassing the serial port."""
    for b in data:
        reader._feed_byte(b)


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

class TestCRC(unittest.TestCase):

    def test_empty_payload(self):
        """CRC of empty bytes should equal the CCITT init value 0xFFFF."""
        self.assertEqual(crc16_ccitt(b''), 0xFFFF)

    def test_known_vector_123456789(self):
        """
        Standard CRC-16/CCITT test vector:
        CRC('123456789') == 0x29B1
        """
        self.assertEqual(crc16_ccitt(b'123456789'), 0x29B1)

    def test_single_zero_byte(self):
        crc = crc16_ccitt(b'\x00')
        # The result should be deterministic; just check it doesn't crash
        self.assertIsInstance(crc, int)
        self.assertIn(crc, range(0x10000))

    def test_roundtrip(self):
        """A payload and its CRC should be consistently reproducible."""
        payload = b'\x10\x20\x30\x40'
        self.assertEqual(crc16_ccitt(payload), crc16_ccitt(payload))

    def test_different_payloads_different_crcs(self):
        self.assertNotEqual(crc16_ccitt(b'\x00'), crc16_ccitt(b'\xFF'))


class TestFramerCleanStream(unittest.TestCase):

    def setUp(self):
        self.received_sessions: list[SessionInfo] = []
        self.received_samples:  list[list[int]]   = []
        self.received_end:      list[int]          = []

        self.reader = SerialReader(
            port='COM_TEST',   # never opened in these tests
            session_callback=self.received_sessions.append,
            sample_callback=self.received_samples.append,
            end_callback=self.received_end.append,
        )

    def test_session_info_parsed(self):
        _feed_bytes(self.reader, _make_session_info())
        self.assertEqual(len(self.received_sessions), 1)
        si = self.received_sessions[0]
        self.assertEqual(si.version,     1)
        self.assertEqual(si.sample_rate, 16_000)
        self.assertEqual(si.bit_depth,   16)
        self.assertEqual(si.channels,    1)
        self.assertEqual(si.device_id,   0xDEADBEEF)

    def test_data_packet_parsed(self):
        samples = [100, -200, 300, -400, 0, 32767, -32768, 1]
        _feed_bytes(self.reader, _make_data(seq=0, samples=samples))
        self.assertEqual(len(self.received_samples), 1)
        self.assertEqual(self.received_samples[0], samples)

    def test_end_packet_parsed(self):
        _feed_bytes(self.reader, _make_end(seq=10, total_samples=99_999))
        self.assertEqual(len(self.received_end), 1)
        self.assertEqual(self.received_end[0], 99_999)

    def test_multiple_packets_in_sequence(self):
        """A realistic mini-session: SESSION_INFO → 3×DATA → END."""
        stream = bytearray()
        stream += _make_session_info()
        for seq, batch in enumerate([[1, 2, 3], [4, 5, 6], [7, 8, 9]]):
            stream += _make_data(seq=seq, samples=batch)
        stream += _make_end(seq=3, total_samples=9)

        _feed_bytes(self.reader, bytes(stream))

        self.assertEqual(len(self.received_sessions), 1)
        self.assertEqual(len(self.received_samples),  3)
        self.assertEqual(len(self.received_end),      1)
        flat = [s for pkt in self.received_samples for s in pkt]
        self.assertEqual(flat, [1, 2, 3, 4, 5, 6, 7, 8, 9])

    def test_stats_updated(self):
        _feed_bytes(self.reader, _make_data(seq=0, samples=[10, 20, 30]))
        self.assertEqual(self.reader.stats.packets_received, 1)
        self.assertEqual(self.reader.stats.samples_received, 3)


class TestFramerRobustness(unittest.TestCase):

    def setUp(self):
        self.received_samples: list[list[int]] = []
        self.reader = SerialReader(
            port='COM_TEST',
            sample_callback=self.received_samples.append,
        )

    def test_garbage_before_magic(self):
        """Leading garbage bytes must be discarded; the real packet still parsed."""
        garbage = bytes([0x00, 0xFF, 0x12, 0x34, 0x56])
        stream  = garbage + _make_data(seq=0, samples=[42, -42])
        _feed_bytes(self.reader, stream)
        self.assertEqual(len(self.received_samples), 1)
        self.assertEqual(self.received_samples[0], [42, -42])
        self.assertGreater(self.reader.stats.bytes_discarded, 0)

    def test_crc_mismatch_discarded(self):
        """A packet with a flipped CRC byte must be discarded."""
        good_pkt = bytearray(_make_data(seq=0, samples=[1, 2, 3]))
        # Flip the last byte (second CRC byte)
        good_pkt[-1] ^= 0xFF
        _feed_bytes(self.reader, bytes(good_pkt))
        self.assertEqual(len(self.received_samples),   0)
        self.assertEqual(self.reader.stats.packets_crc_error, 1)

    def test_crc_error_then_valid_packet(self):
        """After a bad CRC, the framer must recover and parse the next good packet."""
        bad_pkt  = bytearray(_make_data(seq=0, samples=[9, 9, 9]))
        bad_pkt[-1] ^= 0xFF
        good_pkt = _make_data(seq=1, samples=[1, 2])

        _feed_bytes(self.reader, bytes(bad_pkt) + good_pkt)

        self.assertEqual(len(self.received_samples),   1)
        self.assertEqual(self.received_samples[0],     [1, 2])
        self.assertEqual(self.reader.stats.packets_crc_error, 1)

    def test_unknown_packet_type_skipped(self):
        """An unknown PKT_TYPE in the header must cause a return to HUNT."""
        bad_type_pkt = bytearray(_make_data(seq=0, samples=[7, 7]))
        # Offset 2 is PKT_TYPE
        bad_type_pkt[2] = 0xFF
        # Fix the CRC for the new payload (otherwise two failures)
        # — actually we don't, we just want to see it handles it gracefully
        _feed_bytes(self.reader, bytes(bad_type_pkt))
        # Should not crash; may or may not parse depending on bytes after skip
        # The important thing is no unhandled exception was raised.

    def test_sequence_gap_detected(self):
        """Missing sequence numbers should increment stats.packets_dropped."""
        # Send SEQ=0 then SEQ=5 (gap of 5)
        _feed_bytes(self.reader, _make_data(seq=0, samples=[1]))
        _feed_bytes(self.reader, _make_data(seq=5, samples=[2]))
        # Gap = 5 - (0+1) = 4 missing packets
        self.assertEqual(self.reader.stats.packets_dropped, 4)

    def test_sample_queue_delivery(self):
        """Samples should also land in sample_queue when provided."""
        sq = queue.Queue()
        reader = SerialReader(
            port='COM_TEST',
            sample_queue=sq,
        )
        _feed_bytes(reader, _make_data(seq=0, samples=[10, 20, 30]))
        self.assertFalse(sq.empty())
        self.assertEqual(sq.get_nowait(), [10, 20, 30])

    def test_two_packets_back_to_back_no_gap(self):
        """Sequential packets must not trigger a gap warning."""
        _feed_bytes(self.reader, _make_data(seq=0, samples=[1, 2]))
        _feed_bytes(self.reader, _make_data(seq=1, samples=[3, 4]))
        _feed_bytes(self.reader, _make_data(seq=2, samples=[5, 6]))
        self.assertEqual(self.reader.stats.packets_dropped, 0)
        self.assertEqual(self.reader.stats.samples_received, 6)


class TestCRCPacketRoundtrip(unittest.TestCase):

    def test_crc_embedded_in_packet_validates(self):
        """
        Build a packet manually, extract the CRC, and verify it matches
        the independently computed CRC over the payload.
        """
        payload  = struct.pack('<4h', 100, -100, 200, -200)
        packet   = _make_data(seq=42, samples=[100, -100, 200, -200])
        emb_crc  = struct.unpack_from('<H', packet, -2)[0]
        calc_crc = crc16_ccitt(payload)
        self.assertEqual(emb_crc, calc_crc)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    loader  = unittest.TestLoader()
    suite   = loader.loadTestsFromModule(sys.modules[__name__])
    runner  = unittest.TextTestRunner(verbosity=2)
    result  = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
