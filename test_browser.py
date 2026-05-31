# test_browser.py
# Run: python test_browser.py
# Expected: browser opens and navigates correctly for each command

from browser_agent import handle_browser_command
import time

tests = [
    "open gmail",
    "search youtube for Python tutorials",
    "search google for latest AI news",
    "open github",
    "search for machine learning roadmap",
]

for cmd in tests:
    print(f"\nCommand: {cmd!r}")
    result = handle_browser_command(cmd)
    if result:
        print(f"  → {result}")
    else:
        print(f"  → (not a browser command)")
    time.sleep(2)

print("\nAll tests done.")
