#!/usr/bin/env python3
"""
Standalone configuration script for easy access.
"""

import os
import sys

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from face_recognition.configure import main

if __name__ == "__main__":
    main()
