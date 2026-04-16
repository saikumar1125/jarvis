"""
JARVIS — main.py
Entry point. Run: python main.py
"""

import sys
from jarvis import Assistant

if __name__ == "__main__":
    jarvis = Assistant()
    try:
        jarvis.start()
    except KeyboardInterrupt:
        print("\nShutting down JARVIS. Goodbye!")
        sys.exit(0)
