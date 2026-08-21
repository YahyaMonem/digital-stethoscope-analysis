with open('diagnose_wavelet.py', 'r', encoding='utf-8') as f:
    text = f.read()

text = text.replace('print(f"\\n', 'print(f"\\\\n')

# Wait, the broken file actually has literal newlines inside the f-string:
# print(f"
# {'='*60}")
#
# I will just write a function to fix this.
text = text.replace('print(f"\\n', 'print(f"\\\\n') # Just in case
text = text.replace('print(f"\\n\\n', 'print(f"\\\\n\\\\n')

# Fixing the specific broken lines
text = text.replace('print(f"\\n{\'=\'*60}")', 'print(f"\\\\n{\'=\'*60}")')
text = text.replace('print(f"\\n  *** ALERT', 'print(f"\\\\n  *** ALERT')
text = text.replace('print(f"\\n  [!]', 'print(f"\\\\n  [!]")')
text = text.replace('print(f"\\n  [OK]', 'print(f"\\\\n  [OK]")')

# A better way is to just write the file completely from scratch to avoid any issues.
