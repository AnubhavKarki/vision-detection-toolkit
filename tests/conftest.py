"""Pytest configuration: add project root to Python path."""

import sys
from pathlib import Path

# Add project root so bbox, postprocessing, visualization, vision_detection_utils are importable
_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
