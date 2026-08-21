"""
scan_ports.py — Targeted boot diagnostic for ESP32 on a single port.

REVISED: No longer flushes the buffer after settling.
Instead reads the FULL boot window to capture the canary + any data.
Then optionally sends 'S' to verify streaming works.

Usage:
    python scan_ports.py              # defaults to COM11 @ 921600
    python scan_ports.py COM3         # specify a different port
    python scan_ports.py COM11 10     # specify port and read window in seconds
"""
import sys
import time
import serial

CANARY    = b'BOOT_MARKER_FRAMED_V2_TEST'
MAGIC     = b'\xaa\x55'
BAUD      = 921_600

def hexdump(data: bytes, width: int = 16) -> str:
    lines = []
    for i in range(0, len(data), width):
        chunk = data[i:i+width]
        hex_part = ' '.join(f'{b:02x}' for b in chunk)
        asc_part = ''.join(chr(b) if 32 <= b < 127 else '.' for b in chunk)
        lines.append(f"  {i:04x}  {hex_part:<{width*3}}  |{asc_part}|")
    return '\n'.join(lines)

def scan(port: str, read_window: float) -> None:
    print(f"\n{'='*60}")
    print(f"  Port        : {port}")
    print(f"  Baud        : {BAUD:,}")
    print(f"  Read window : {read_window:.1f} s  (no buffer flush -- captures canary)")
    print(f"{'='*60}\n")

    try:
        s = serial.Serial(port=port, baudrate=BAUD,
                          bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
                          stopbits=serial.STOPBITS_ONE, timeout=0.1)
    except serial.SerialException as exc:
        print(f"[ERROR] Could not open {port}: {exc}")
        return

    with s:
        print(f"[OK] Port opened. ESP32 is resetting now.")
        print(f"     Reading everything for {read_window:.1f} s (no flush -- capturing full boot)...\n")

        data = bytearray()
        deadline = time.monotonic() + read_window
        while time.monotonic() < deadline:
            chunk = s.read(512)
            if chunk:
                data.extend(chunk)

        print(f"Total bytes received in {read_window:.1f} s window: {len(data)}\n")

        if not data:
            print("[RESULT] [FAIL] No data at all at 921600 baud.")
            print("         The sketch may be running at a different baud rate.")
            print("         Or the board is not sending anything (crashed before setup()).")
            return

        print("--- HEX + ASCII DUMP (first 512 bytes) ---")
        print(hexdump(bytes(data[:512])))
        print()

        # --- Canary check ---
        if CANARY in data:
            print(f"[RESULT] [PASS] Canary FOUND -- correct firmware IS running.")
            idx = data.find(CANARY)
            print(f"         Canary at byte offset {idx} / {len(data)}")
        else:
            print(f"[RESULT] [FAIL] Canary NOT found.")

        # --- Magic bytes check ---
        if MAGIC in data:
            print(f"[NOTE]   0xAA 0x55 magic bytes found -- framed packets may be present!")
        else:
            print(f"[NOTE]   0xAA 0x55 NOT found.")

        # --- ASCII check ---
        printable = bytes(b for b in data if 32 <= b < 127 or b in (10, 13))
        pct = 100 * len(printable) / max(len(data), 1)
        print(f"[NOTE]   Printable ASCII: {len(printable)}/{len(data)} bytes ({pct:.0f}%)")

        if pct > 70:
            text = printable.decode('ascii', errors='replace')
            print(f"[NOTE]   ASCII content: {text[:300]!r}")
        elif pct < 10:
            print(f"[NOTE]   Data is mostly binary.")
            print(f"         If you see 0xC0/0x00/0x80 patterns: this is ESP32 ROM bootloader")
            print(f"         at 115200 baud being received at 921600 -- baud mismatch or crash loop.")

        # --- Send 'S' and check for framed response ---
        print(f"\n--- Sending 'S' (Start) command and reading response for 3 s ---\n")
        s.reset_input_buffer()
        s.write(b'S')
        s.flush()

        response = bytearray()
        deadline2 = time.monotonic() + 3.0
        while time.monotonic() < deadline2:
            chunk = s.read(512)
            if chunk:
                response.extend(chunk)

        print(f"Response bytes after 'S': {len(response)}")
        if response:
            print(hexdump(bytes(response[:256])))
            if MAGIC in response:
                print(f"\n[RESULT] [PASS] Framed packets received after 'S' -- streaming works!")
            else:
                print(f"\n[RESULT] [FAIL] No framed packets after 'S'.")
                print(f"         Check startStreaming() and the DATA send path in loop().")


if __name__ == "__main__":
    target_port   = sys.argv[1] if len(sys.argv) > 1 else "COM11"
    target_window = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
    scan(target_port, target_window)
