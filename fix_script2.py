import os
import re

with open('diagnose_wavelet.py', 'r', encoding='utf-8') as f:
    src = f.read()

# Fix the broken multiline f-strings that were created by re.sub
src = src.replace('print(f"\n{\'=\'*60}")', 'print(f"\\\\n{\'=\'*60}")')
src = src.replace('print(f"\n  *** ALERT: <1% RMS change — filter is doing almost nothing! ***")', 'print(f"\\\\n  *** ALERT: <1% RMS change — filter is doing almost nothing! ***")')
src = src.replace('print(f"\n  [!] Small RMS change ({pct_change:.1f}%) — minimal suppression.")', 'print(f"\\\\n  [!] Small RMS change ({pct_change:.1f}%) — minimal suppression.")')
src = src.replace('print(f"\n  [OK] Measurable suppression detected ({pct_change:.1f}% RMS reduction).")', 'print(f"\\\\n  [OK] Measurable suppression detected ({pct_change:.1f}% RMS reduction).")')
src = src.replace('print(f"\n  Diagnostic plots saved to: {out_path}")', 'print(f"\\\\n  Diagnostic plots saved to: {out_path}")')

with open('diagnose_wavelet.py', 'w', encoding='utf-8') as f:
    f.write(src)
