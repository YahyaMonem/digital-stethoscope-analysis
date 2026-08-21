"""
main.py — Digital Stethoscope Application Entry Point
======================================================

Phase 2: Launches the real-time waveform GUI by default.
Phase 1 console-verification mode is preserved via ``--console``.

Usage
-----
Launch GUI (default)::

    python main.py
    python main.py --port COM3

Console verification (Phase 1 mode)::

    python main.py --console --port COM3

Options::

    -p / --port      Serial port (e.g. COM3, /dev/ttyUSB0)
    -b / --baud      Baud rate (default: 921 600)
    --console        Run Phase 1 console mode instead of the GUI
    -n / --max-print Max samples printed per packet in console mode
    -v / --verbose   DEBUG-level logging
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time

# ---------------------------------------------------------------------------
# Logging — configure before importing anything that uses the logger
# ---------------------------------------------------------------------------

def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s  [%(levelname)-8s]  %(name)s: %(message)s',
        datefmt='%H:%M:%S',
        stream=sys.stdout,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog='python main.py',
        description='Digital Stethoscope — Real-time Heart Audio Monitor',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            'Examples:\n'
            '  python main.py                     # open GUI (no port needed)\n'
            '  python main.py --port COM3          # open GUI pre-connected\n'
            '  python main.py --console --port COM3  # Phase 1 console mode\n'
        ),
    )
    parser.add_argument(
        '--port', '-p',
        default=None,
        metavar='PORT',
        help='Serial port name.  Omit to list available ports.',
    )
    parser.add_argument(
        '--baud', '-b',
        type=int,
        default=921_600,
        metavar='BAUD',
        help='Baud rate (default: 921 600).',
    )
    parser.add_argument(
        '--console',
        action='store_true',
        help='Run Phase 1 console-print mode instead of the GUI.',
    )
    parser.add_argument(
        '--max-print', '-n',
        type=int,
        default=8,
        dest='max_print',
        metavar='N',
        help='[Console mode] max samples to print per packet (default: 8).',
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable DEBUG-level logging.',
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# GUI mode (Phase 2 default)
# ---------------------------------------------------------------------------

def run_gui(port: str | None, baud: int, verbose: bool) -> int:
    """Launch the PyQt5 waveform dashboard."""
    # Import here so --console mode doesn't require PyQt5 to be installed
    from PyQt5.QtWidgets import QApplication
    from dashboard import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName('Digital Stethoscope')
    app.setOrganizationName('HeartAnalysis')

    window = MainWindow(port=port, baud_rate=baud)
    window.show()

    return app.exec_()


# ---------------------------------------------------------------------------
# Console mode (Phase 1 verification — preserved for regression testing)
# ---------------------------------------------------------------------------

def run_console(port: str | None, baud: int, max_print: int) -> int:
    """Phase 1 console mode: stream samples to stdout."""
    from serial_reader import ReaderStats, SerialReader, SessionInfo, list_serial_ports

    if port is None:
        ports = list_serial_ports()
        print()
        if ports:
            print('Available serial ports:')
            for p in ports:
                print(f'  {p}')
        else:
            print('No serial ports found.')
        print('\nRe-run with:  python main.py --port <PORT>')
        return 0

    pkt_count    = 0
    sample_count = 0

    def on_session(info: SessionInfo) -> None:
        print()
        print('╔══════════════════════════════════════════╗')
        print('║        SESSION INFO RECEIVED             ║')
        print('╠══════════════════════════════════════════╣')
        print(f'║  Protocol version : {info.version:<22}║')
        print(f'║  Sample rate      : {info.sample_rate:<18} Hz ║')
        print(f'║  Bit depth        : {info.bit_depth:<21}║')
        print(f'║  Channels         : {info.channels:<22}║')
        print(f'║  Device ID        : 0x{info.device_id:08X}{" " * 13}║')
        print('╚══════════════════════════════════════════╝')
        print()

    def on_end(total: int) -> None:
        print(f'\n[END] ESP32 total: {total:,} samples  |  received: {sample_count:,}')

    def on_samples(samples: list) -> None:
        nonlocal pkt_count, sample_count
        pkt_count    += 1
        sample_count += len(samples)
        preview   = samples[:max_print]
        p_str     = ', '.join(f'{v:>6}' for v in preview)
        if len(samples) > max_print:
            p_str += ', …'
        print(
            f'  PKT #{pkt_count:>6}  │  {len(samples):>3} smp  │  '
            f'[{p_str}]  │  total={sample_count:>9}'
        )

    reader = SerialReader(
        port=port,
        baud_rate=baud,
        sample_callback=on_samples,
        session_callback=on_session,
        end_callback=on_end,
        reconnect=True,
    )

    def _sigint(sig, frame):  # noqa: ANN001
        print('\n\nCtrl+C — stopping…')
        reader.stop()
        print(f'\nStats: {reader.stats}')
        sys.exit(0)

    signal.signal(signal.SIGINT, _sigint)

    print(f'Connecting to {port} @ {baud:,} baud…  (Ctrl+C to stop)\n')
    print(f'  {"PKT #":>8}  │  {"SIZE":>5}  │  {"SAMPLE PREVIEW":<50}  │  {"TOTAL":>12}')
    print('  ' + '─' * 90)

    reader.start()
    try:
        while True:
            time.sleep(1.0)
            if not reader.is_running:
                logging.getLogger('main').error('Reader thread exited unexpectedly.')
                break
    except KeyboardInterrupt:
        pass
    finally:
        reader.stop()
        print(f'\nFinal stats: {reader.stats}')

    return 0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    args = _parse_args()
    _configure_logging(args.verbose)

    if args.console:
        return run_console(args.port, args.baud, args.max_print)
    else:
        return run_gui(args.port, args.baud, args.verbose)


if __name__ == '__main__':
    sys.exit(main())
